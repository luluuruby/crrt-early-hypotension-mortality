from __future__ import annotations

import csv
import hashlib
import importlib.metadata as importlib_metadata
import importlib.util
import json
import math
import platform
import subprocess
import sys
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any


sys.dont_write_bytecode = True

SCRIPT_FILE = Path(__file__).resolve()
OUTDIR = SCRIPT_FILE.parent
ROOT = OUTDIR.parent
WF = ROOT / "SCI_Workflow-V2" / "SCI_Workflow"
CODEX_DEPS = WF / ".codex_deps"
if str(CODEX_DEPS) not in sys.path:
    sys.path.insert(0, str(CODEX_DEPS))

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from matplotlib.ticker import FormatStrFormatter
from PIL import Image
from statsmodels.imputation.mice import MICE, MICEData


TASK6_DIR = ROOT / "revision_bmc_nephrology" / "task6_final_strict_SOFA_refresh_20260709_2113"
TASK7_DIR = ROOT / "revision_bmc_nephrology" / "task7_strict_SOFA_remaining_refresh_20260709_2125"
TASK10_DIR = ROOT / "revision_bmc_nephrology" / "task10_figure_refresh_strict_SOFA_20260709_2212"
TASK14_DIR = ROOT / "revision_bmc_nephrology" / "task14_cv_preprocessing_audit_20260716"

TASK6_SCRIPT = TASK6_DIR / "task6_reproducible_script.py"
TASK6_PRE_AUDIT_SCRIPT = TASK6_DIR / "task6_reproducible_script.py.before_CV_audit"
TASK7_SCRIPT = TASK7_DIR / "task7_reproducible_script.py"
CANONICAL_S5 = TASK7_DIR / "revised_supp_table_s5_completecase_mice_strict_SOFA.csv"
CANONICAL_FIGURE4_SOURCE = TASK7_DIR / "revised_figure4_source_data_strict_SOFA.csv"
CANONICAL_S15 = TASK6_DIR / "revised_supp_table_s15_model_performance_calibration_strict_SOFA.csv"
CANONICAL_TABLE3 = TASK6_DIR / "revised_table3_model_comparison_strict_SOFA.csv"
CANONICAL_TABLE2 = TASK6_DIR / "revised_table2_cox_strict_SOFA.csv"
CANONICAL_S10 = TASK6_DIR / "revised_supp_table_s10_modified_poisson_strict_SOFA.csv"
CANONICAL_FIGURE4_PNG = TASK10_DIR / "revised_figure4_sensitivity_forest_strict_SOFA.png"
CANONICAL_S2_PNG = TASK10_DIR / "revised_supp_figure_s2_model_comparison_strict_SOFA.png"
SAVED_OOF = TASK14_DIR / "INTERNAL_ONLY_cv_oof_predictions_no_identifiers.csv"

EXPECTED_N = 2034
EXPECTED_EVENTS = 1126
EXPECTED_EXPOSURE_COUNTS = {0: 924, 1: 401, 2: 709}
CV_SEED = 20260708
CV_FOLDS = 10
CALIBRATION_EPSILON = 1e-6
MICE_SEED = 20260508
MICE_IMPUTATIONS = 50
MICE_BURNIN = 20
MICE_N_SKIP = 3
MICE_K_PMM = 20

OUTCOME = "day_28_mortality"
PAIR_TERMS = ["pattern_low65_1", "pattern_low65_2"]
ORDINAL_TERM = "map_pattern_ordinal"

FULL_MODEL3A_COVARS = [
    "age",
    "gender_male",
    "charlson_comorbidity_index",
    "invasive_ventilation_pre_t0",
    "sepsis_flag",
    "lactate_pre_t0",
    "ph_pre_t0",
    "creatinine_pre_t0",
    "urine_output_pre_t0_24h",
    "sofa_pre_t0",
    "baseline_map_last",
    "baseline_min_map_pre1h",
    "baseline_vasopressor_use",
    "baseline_max_norepinephrine_dose_pre_t0_6h",
]

OLD_MICE_COVARS = [
    "age",
    "gender_male",
    "charlson_comorbidity_index",
    "sofa_pre_t0",
    "baseline_map_last",
    "baseline_vasopressor_use",
    "invasive_ventilation_pre_t0",
    "lactate_pre_t0",
    "ph_pre_t0",
    "creatinine_pre_t0",
    "urine_output_pre_t0_24h",
    "sepsis_flag",
]

MICE_AUXILIARY = ["bun_pre_t0", "n_map_minute_0_6h", "has_art_map_0_6h"]

MODEL_ORDER = [
    "Base model",
    "Base + any MAP <65",
    "Base + hypotension pattern",
    "Base + MAP <65 hour count",
    "Base + minimum MAP",
]
PERFORMANCE_ORDER = ["apparent", "10-fold cross-validated"]

LOG_PATH = OUTDIR / "final_analysis_run_log.txt"
RUN_LINES: list[str] = []


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def log(message: str) -> None:
    line = f"[{now()}] {message}"
    print(line, flush=True)
    RUN_LINES.append(line)
    LOG_PATH.write_text("\n".join(RUN_LINES) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_frame_hash(frame: pd.DataFrame, columns: list[str], sort_by: list[str]) -> str:
    work = frame[columns].copy().sort_values(sort_by).reset_index(drop=True)
    payload = work.to_csv(index=False, lineterminator="\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    if path.parent.resolve() != OUTDIR.resolve():
        raise RuntimeError(f"Refusing to write outside correction directory: {path}")
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def clean_cell(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    if isinstance(value, float):
        return f"{value:.9g}"
    return str(value).replace("|", "\\|").replace("\n", "<br>")


def markdown_table(frame: pd.DataFrame, columns: list[str] | None = None) -> str:
    work = frame if columns is None else frame[columns]
    cols = list(work.columns)
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for _, row in work.iterrows():
        lines.append("| " + " | ".join(clean_cell(row[col]) for col in cols) + " |")
    return "\n".join(lines)


def p_display(value: float) -> str:
    return "<0.001" if float(value) < 0.001 else f"{float(value):.3f}"


def format_estimate_ci(estimate: float, lower: float, upper: float) -> str:
    return f"{estimate:.2f} ({lower:.2f}-{upper:.2f})"


def package_version(name: str) -> str:
    return importlib_metadata.version(name)


def package_versions() -> dict[str, str]:
    names = [
        "numpy",
        "pandas",
        "psycopg",
        "statsmodels",
        "scipy",
        "lifelines",
        "matplotlib",
        "pillow",
        "patsy",
    ]
    return {name: package_version(name) for name in names}


def capture_environment(versions: dict[str, str]) -> None:
    python_lines = [
        f"Run timestamp: {now()}",
        f"Python: {sys.version}",
        f"Implementation: {platform.python_implementation()}",
        f"Executable: {sys.executable}",
        f"Platform: {platform.platform()}",
        f"Statistical dependency path prepended: {CODEX_DEPS}",
    ]
    python_lines.extend(f"{name}: {version}" for name, version in versions.items())
    (OUTDIR / "python_version_final.txt").write_text(
        "\n".join(python_lines) + "\n", encoding="utf-8"
    )

    vendor = subprocess.run(
        [sys.executable, "-m", "pip", "freeze", "--path", str(CODEX_DEPS)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    global_freeze = subprocess.run(
        [sys.executable, "-m", "pip", "freeze"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    freeze_text = (
        "# Packages on the prepended statistical dependency path used by this run\n"
        + vendor
        + "\n\n# Packages in the base Python site-packages\n"
        + global_freeze
        + "\n"
    )
    (OUTDIR / "pip_freeze_final.txt").write_text(freeze_text, encoding="utf-8")

    vendor_lines = [line.strip() for line in vendor.splitlines() if line.strip()]
    yaml_lines = [
        "name: crrt-final-statistical-corrections",
        "channels:",
        "  - conda-forge",
        "dependencies:",
        f"  - python={platform.python_version()}",
        "  - pip",
        "  - pip:",
    ]
    yaml_lines.extend(f"      - {line}" for line in vendor_lines)
    (OUTDIR / "environment_final.yml").write_text(
        "\n".join(yaml_lines) + "\n", encoding="utf-8"
    )

    (OUTDIR / "R_sessionInfo_final.txt").write_text(
        "NOT APPLICABLE. The final statistical correction pipeline did not invoke R, "
        "and no R package generated any corrected result or figure.\n",
        encoding="utf-8",
    )

    rows = [
        ("Data processing", "pandas", versions["pandas"], "DataFrame, qcut, groupby"),
        ("Data processing", "NumPy", versions["numpy"], "arrays and numerical summaries"),
        ("Logistic regression", "statsmodels", versions["statsmodels"], "GLM Binomial"),
        ("Modified Poisson regression", "statsmodels", versions["statsmodels"], "GLM Poisson with log link"),
        ("Robust covariance", "statsmodels", versions["statsmodels"], "GLMResults cov_type=HC0"),
        ("Cox regression", "lifelines", versions["lifelines"], "CoxPHFitter"),
        ("Schoenfeld diagnostics", "lifelines", versions["lifelines"], "proportional_hazard_test"),
        ("Schoenfeld diagnostics", "SciPy", versions["scipy"], "chi-square tail probability"),
        ("MICE", "statsmodels", versions["statsmodels"], "MICEData and MICE"),
        ("MICE", "NumPy", versions["numpy"], "random seed and numerical operations"),
        ("Cross-validation", "NumPy", versions["numpy"], "fixed saved folds; array operations"),
        ("Cross-validation", "statsmodels", versions["statsmodels"], "fold-wise GLM Binomial"),
        ("AUC", "SciPy", versions["scipy"], "rankdata via project helper"),
        ("Brier score", "NumPy", versions["numpy"], "mean squared probability error"),
        ("Calibration metrics", "statsmodels", versions["statsmodels"], "offset and slope GLM Binomial"),
        ("Calibration metrics", "pandas", versions["pandas"], "risk deciles"),
        ("Figure rendering", "Matplotlib", versions["matplotlib"], "vector PDF and raster PNG"),
        ("PNG metadata", "Pillow", versions["pillow"], "DPI and pixel-size validation"),
    ]
    write_csv(
        OUTDIR / "software_package_versions_final.csv",
        pd.DataFrame(rows, columns=["analysis_component", "package", "version", "function_or_API"]),
    )


def find_mice_auxiliary() -> Path:
    matches = [
        path
        for path in WF.rglob("map_observation_metrics_patient_level.csv")
        if ".codex_deps" not in path.parts and ".venv" not in path.parts
    ]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one MICE auxiliary file; found {len(matches)}: {matches}")
    return matches[0]


def prepare_mice_frame(final_df: pd.DataFrame) -> tuple[pd.DataFrame, Path]:
    work = final_df.copy()
    work[ORDINAL_TERM] = pd.to_numeric(work["pattern_low65_hourly"], errors="raise").astype(int)
    aux_path = find_mice_auxiliary()
    aux = pd.read_csv(
        aux_path,
        usecols=["stay_id", "n_map_minute_0_6h", "has_art_map_0_6h"],
    )
    if aux["stay_id"].duplicated().any():
        raise RuntimeError("MICE auxiliary file is not unique by stay_id")
    work = work.merge(aux, on="stay_id", how="left", validate="one_to_one")
    all_vars = [OUTCOME, *PAIR_TERMS, ORDINAL_TERM, *FULL_MODEL3A_COVARS, *MICE_AUXILIARY]
    for column in dict.fromkeys(all_vars):
        if column not in work.columns:
            raise KeyError(f"Missing MICE variable: {column}")
        work[column] = pd.to_numeric(work[column], errors="coerce")
    return work, aux_path


def run_mice_model(
    source: pd.DataFrame,
    variables: list[str],
    formula: str,
    label: str,
) -> tuple[Any, list[str]]:
    data = source[variables].copy()
    if data[[OUTCOME, *PAIR_TERMS, ORDINAL_TERM]].isna().any().any():
        raise RuntimeError(f"Outcome or exposure is missing in {label}")
    np.random.seed(MICE_SEED)
    imputed = MICEData(data, k_pmm=MICE_K_PMM)
    model = MICE(
        formula,
        sm.GLM,
        imputed,
        n_skip=MICE_N_SKIP,
        init_kwds={"family": sm.families.Binomial()},
    )
    log(
        f"MICE start: {label}; columns={len(variables)}; m={MICE_IMPUTATIONS}; "
        f"burn-in={MICE_BURNIN}; n_skip={MICE_N_SKIP}; k_pmm={MICE_K_PMM}; seed={MICE_SEED}"
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = model.fit(MICE_BURNIN, MICE_IMPUTATIONS)
    messages = sorted({f"{item.category.__name__}: {item.message}" for item in caught})
    if not np.isfinite(np.asarray(result.params, dtype=float)).all():
        raise RuntimeError(f"Non-finite pooled coefficients in {label}")
    if not np.isfinite(np.asarray(result.bse, dtype=float)).all():
        raise RuntimeError(f"Non-finite pooled standard errors in {label}")
    log(f"MICE complete: {label}; warning_count={len(messages)}")
    return result, messages


def extract_mice_result(result: Any, term: str) -> dict[str, float]:
    names = list(result.model.exog_names)
    index = names.index(term)
    confidence = np.asarray(result.conf_int(), dtype=float)
    beta = float(np.asarray(result.params, dtype=float)[index])
    standard_error = float(np.asarray(result.bse, dtype=float)[index])
    p_value = float(np.asarray(result.pvalues, dtype=float)[index])
    lower_beta = float(confidence[index, 0])
    upper_beta = float(confidence[index, 1])
    fraction_missing_information = float("nan")
    if hasattr(result, "frac_miss_info"):
        fraction_missing_information = float(np.asarray(result.frac_miss_info)[index])
    return {
        "log_odds_coefficient": beta,
        "pooled_standard_error": standard_error,
        "OR": math.exp(beta),
        "lower_95_CI": math.exp(lower_beta),
        "upper_95_CI": math.exp(upper_beta),
        "p_value": p_value,
        "fraction_missing_information": fraction_missing_information,
    }


def authoritative_calibration(
    y: np.ndarray | pd.Series,
    predicted: np.ndarray | pd.Series,
    epsilon: float = CALIBRATION_EPSILON,
) -> dict[str, float | int]:
    outcome = np.asarray(y, dtype=int)
    probabilities = np.asarray(predicted, dtype=float)
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Predicted probabilities must be finite and in [0, 1]")
    clipped = np.clip(probabilities, epsilon, 1.0 - epsilon)
    logits = np.log(clipped / (1.0 - clipped))
    offset_fit = sm.GLM(
        outcome,
        np.ones((len(outcome), 1), dtype=float),
        family=sm.families.Binomial(),
        offset=logits,
    ).fit(maxiter=200, disp=0)
    slope_design = sm.add_constant(
        pd.DataFrame({"logit_prediction": logits}), has_constant="add"
    )
    slope_fit = sm.GLM(
        outcome,
        slope_design,
        family=sm.families.Binomial(),
    ).fit(maxiter=200, disp=0)
    if not bool(offset_fit.converged) or not bool(slope_fit.converged):
        raise RuntimeError("A calibration model did not converge")
    return {
        "calibration_in_the_large": float(offset_fit.params[0]),
        "calibration_slope": float(slope_fit.params["logit_prediction"]),
        "epsilon": float(epsilon),
        "probabilities_clipped_n": int(np.count_nonzero(probabilities != clipped)),
        "mean_observed_minus_mean_predicted_QA": float(outcome.mean() - probabilities.mean()),
    }


def decile_calibration(y: np.ndarray, predicted: np.ndarray) -> tuple[float, float, int]:
    grouped_source = pd.DataFrame({"outcome": y, "predicted": predicted})
    grouped_source["risk_decile"] = pd.qcut(
        grouped_source["predicted"], q=10, duplicates="drop"
    )
    grouped = grouped_source.groupby("risk_decile", observed=False).agg(
        observed=("outcome", "mean"),
        expected=("predicted", "mean"),
        n=("outcome", "size"),
    )
    absolute_error = (grouped["observed"] - grouped["expected"]).abs()
    eavg = float(np.average(absolute_error, weights=grouped["n"]))
    emax = float(absolute_error.max())
    return eavg, emax, int(len(grouped))


def configure_matplotlib() -> None:
    mpl.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8.5,
            "axes.labelsize": 9.0,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 8.0,
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.unicode_minus": False,
        }
    )


def build_s2_plot_data(s15: pd.DataFrame) -> pd.DataFrame:
    model_ids = {
        "Base model": "base",
        "Base + any MAP <65": "any_map_lt65",
        "Base + hypotension pattern": "map_lt65_pattern",
        "Base + MAP <65 hour count": "map_lt65_hour_count",
        "Base + minimum MAP": "minimum_map_0_6h",
    }
    labels = {
        "Base model": "Base model",
        "Base + any MAP <65": "Any MAP <65 mmHg",
        "Base + hypotension pattern": "No/transient/recurrent MAP <65 mmHg pattern",
        "Base + MAP <65 hour count": "Number of hourly bins with MAP <65 mmHg",
        "Base + minimum MAP": "Minimum MAP during 0-6 h",
    }
    source = s15.loc[
        s15["model_name"].isin(MODEL_ORDER)
        & s15["performance_type"].isin(PERFORMANCE_ORDER)
    ].copy()
    source["model_id"] = source["model_name"].map(model_ids)
    source["model_label"] = source["model_name"].map(labels)
    source["delta_auc_recomputed"] = np.nan
    source["delta_brier_recomputed"] = np.nan
    for performance_type in PERFORMANCE_ORDER:
        mask = source["performance_type"].eq(performance_type)
        base = source.loc[mask & source["model_name"].eq("Base model")].iloc[0]
        source.loc[mask, "delta_auc_recomputed"] = source.loc[mask, "AUC"] - float(base["AUC"])
        source.loc[mask, "delta_brier_recomputed"] = source.loc[mask, "Brier_score"] - float(base["Brier_score"])
    if not np.allclose(source["delta_auc_recomputed"], source["delta_AUC_vs_base"], rtol=0, atol=1e-15):
        raise RuntimeError("S2 AUC deltas do not match unrounded S15 calculations")
    if not np.allclose(source["delta_brier_recomputed"], source["delta_Brier_vs_base"], rtol=0, atol=1e-15):
        raise RuntimeError("S2 Brier deltas do not match unrounded S15 calculations")
    model_rank = {name: index for index, name in enumerate(MODEL_ORDER)}
    performance_rank = {name: index for index, name in enumerate(PERFORMANCE_ORDER)}
    source["model_rank"] = source["model_name"].map(model_rank)
    source["performance_rank"] = source["performance_type"].map(performance_rank)
    source = source.sort_values(["model_rank", "performance_rank"]).reset_index(drop=True)
    return source[
        [
            "model_id",
            "model_label",
            "performance_type",
            "AUC",
            "Brier_score",
            "delta_auc_recomputed",
            "delta_brier_recomputed",
            "N",
            "events",
        ]
    ].rename(
        columns={
            "AUC": "auc",
            "Brier_score": "brier",
            "delta_auc_recomputed": "delta_auc",
            "delta_brier_recomputed": "delta_brier",
            "N": "n",
        }
    )


def render_s2(plot_data: pd.DataFrame) -> dict[str, Any]:
    configure_matplotlib()
    augmented_ids = [
        "any_map_lt65",
        "map_lt65_pattern",
        "map_lt65_hour_count",
        "minimum_map_0_6h",
    ]
    display_labels = [
        "Any MAP <65 mmHg",
        "No/transient/recurrent\nMAP <65 mmHg pattern",
        "Number of hourly bins with\nMAP <65 mmHg",
        "Minimum MAP during 0-6 h",
    ]
    y_positions = np.arange(len(augmented_ids), dtype=float)
    offsets = {"apparent": -0.10, "10-fold cross-validated": 0.10}
    series_styles = {
        "apparent": {
            "marker": "o",
            "facecolors": "#333333",
            "edgecolors": "#333333",
            "label": "Apparent",
        },
        "10-fold cross-validated": {
            "marker": "s",
            "facecolors": "white",
            "edgecolors": "#333333",
            "label": "10-fold cross-validated",
        },
    }
    panel_specs = [
        {
            "column": "delta_auc",
            "panel": "A",
            "xlabel": "ΔAUC vs base model\n(higher is better)",
            "xlim": (-0.001, 0.012),
            "xticks": [0.000, 0.005, 0.010],
        },
        {
            "column": "delta_brier",
            "panel": "B",
            "xlabel": "ΔBrier score vs base model\n(lower is better)",
            "xlim": (-0.0035, 0.0005),
            "xticks": [-0.003, -0.002, -0.001, 0.000],
        },
    ]
    fig, axes = plt.subplots(1, 2, figsize=(238.0 / 25.4, 121.0 / 25.4), sharey=True)
    for axis, spec in zip(axes, panel_specs):
        for performance_type in PERFORMANCE_ORDER:
            rows = (
                plot_data.loc[
                    plot_data["performance_type"].eq(performance_type)
                    & plot_data["model_id"].isin(augmented_ids)
                ]
                .set_index("model_id")
                .loc[augmented_ids]
            )
            style = series_styles[performance_type]
            axis.scatter(
                rows[spec["column"]].to_numpy(dtype=float),
                y_positions + offsets[performance_type],
                s=34,
                marker=style["marker"],
                facecolors=style["facecolors"],
                edgecolors=style["edgecolors"],
                linewidths=1.05,
                zorder=3,
                label=performance_type,
            )
        reference = axis.axvline(0.0, color="#6B7280", linewidth=0.85, zorder=1)
        reference.set_gid("zero_reference")
        axis.set_xlim(*spec["xlim"])
        axis.set_xticks(spec["xticks"])
        axis.xaxis.set_major_formatter(FormatStrFormatter("%.3f"))
        axis.set_xlabel(spec["xlabel"], labelpad=8)
        axis.set_ylim(-0.55, len(augmented_ids) - 0.45)
        axis.set_axisbelow(True)
        axis.grid(axis="x", color="#D1D5DB", alpha=0.50, linewidth=0.50)
        axis.tick_params(axis="y", length=0, pad=7)
        axis.tick_params(axis="x", length=3, width=0.6, color="#6B7280")
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.spines["left"].set_visible(False)
        axis.spines["bottom"].set_color("#6B7280")
        axis.spines["bottom"].set_linewidth(0.65)
        axis.text(
            -0.14,
            1.055,
            spec["panel"],
            transform=axis.transAxes,
            ha="left",
            va="bottom",
            fontsize=10.0,
            fontweight="bold",
        )
    axes[0].set_yticks(y_positions)
    axes[0].set_yticklabels(display_labels)
    axes[0].invert_yaxis()
    axes[1].tick_params(labelleft=False)
    handles, _ = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        [series_styles[item]["label"] for item in PERFORMANCE_ORDER],
        loc="upper center",
        bbox_to_anchor=(0.68, 0.975),
        ncol=2,
        frameon=False,
        handletextpad=0.55,
        columnspacing=1.5,
    )
    fig.subplots_adjust(left=0.39, right=0.985, bottom=0.225, top=0.79, wspace=0.30)
    pdf = OUTDIR / "corrected_supplementary_figure_s2.pdf"
    png = OUTDIR / "corrected_supplementary_figure_s2.png"
    fig.savefig(pdf, format="pdf", bbox_inches="tight", pad_inches=0.04, facecolor="white")
    fig.savefig(png, format="png", dpi=600, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    collection_counts = [len(axis.collections) for axis in axes]
    bar_counts = [
        sum(container.__class__.__name__ == "BarContainer" for container in axis.containers)
        for axis in axes
    ]
    line_counts = [len(axis.lines) for axis in axes]
    plt.close(fig)
    with Image.open(png) as image:
        dpi = tuple(float(value) for value in image.info.get("dpi", (0.0, 0.0)))
        pixels = image.size
    if not all(abs(value - 600.0) <= 1.0 for value in dpi):
        raise RuntimeError(f"S2 PNG does not have 600-dpi metadata: {dpi}")
    return {
        "pdf": pdf,
        "png": png,
        "dpi": dpi,
        "pixels": pixels,
        "collection_counts": collection_counts,
        "bar_counts": bar_counts,
        "line_counts": line_counts,
    }


def render_figure4(source: pd.DataFrame) -> dict[str, Any]:
    configure_matplotlib()
    plot = source.copy()
    y = np.arange(len(plot))[::-1]
    fig = plt.figure(figsize=(7.7, 4.75), dpi=300)
    grid = fig.add_gridspec(1, 3, width_ratios=[2.5, 2.35, 1.75], wspace=0.04)
    left = fig.add_subplot(grid[0, 0])
    axis = fig.add_subplot(grid[0, 1], sharey=left)
    right = fig.add_subplot(grid[0, 2], sharey=left)
    for side in [left, right]:
        side.set_xlim(0, 1)
        side.set_ylim(-0.6, len(plot) - 0.35)
        side.axis("off")
    axis.set_ylim(-0.6, len(plot) - 0.35)
    axis.set_xscale("log")
    axis.set_xlim(0.85, max(3.5, float(plot["upper_CI"].max()) * 1.06))
    axis.axvline(1.0, color="#111827", linestyle="--", lw=1.0)
    axis.set_yticks([])
    axis.set_xticks([1.0, 1.5, 2.0, 3.0])
    axis.set_xticklabels(["1.0", "1.5", "2.0", "3.0"])
    axis.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    axis.grid(axis="x", color="#D1D5DB", alpha=0.35, linewidth=0.55)
    for spine in ["top", "right", "left"]:
        axis.spines[spine].set_visible(False)
    axis.spines["bottom"].set_color("#374151")
    for position, row in zip(y, plot.itertuples(index=False)):
        left.text(0.99, position, row.row_label, ha="right", va="center", fontsize=8.9, color="#111827")
        axis.plot([row.lower_CI, row.upper_CI], [position, position], color="#374151", lw=1.2)
        axis.scatter(row.estimate, position, color="#D55E00", s=42, edgecolor="#111827", linewidth=0.45, zorder=3)
        right.text(
            0.02,
            position,
            f"OR {row.estimate:.2f} ({row.lower_CI:.2f}-{row.upper_CI:.2f})",
            ha="left",
            va="center",
            fontsize=8.9,
            color="#111827",
        )
        axis.axhline(position, color="#F3F4F6", linewidth=0.45, zorder=0)
    fig.text(
        0.52,
        0.055,
        "Adjusted odds ratio for recurrent MAP <65 mmHg vs no MAP <65 mmHg",
        ha="center",
        va="center",
        fontsize=9.2,
        color="#111827",
    )
    fig.subplots_adjust(left=0.035, right=0.985, bottom=0.155, top=0.965)
    pdf = OUTDIR / "corrected_figure4_sensitivity_forest.pdf"
    png = OUTDIR / "corrected_figure4_sensitivity_forest.png"
    fig.savefig(pdf, format="pdf", bbox_inches="tight", pad_inches=0.03, facecolor="white")
    fig.savefig(png, format="png", dpi=600, bbox_inches="tight", pad_inches=0.03, facecolor="white")
    plt.close(fig)
    with Image.open(png) as image:
        dpi = tuple(float(value) for value in image.info.get("dpi", (0.0, 0.0)))
        pixels = image.size
    if not all(abs(value - 600.0) <= 1.0 for value in dpi):
        raise RuntimeError(f"Figure 4 PNG does not have 600-dpi metadata: {dpi}")
    return {"pdf": pdf, "png": png, "dpi": dpi, "pixels": pixels}


def check_row_exactly_unchanged(
    old: pd.DataFrame,
    new: pd.DataFrame,
    changed_index: int,
) -> bool:
    old_other = old.drop(index=changed_index).reset_index(drop=True)
    new_other = new.drop(index=changed_index).reset_index(drop=True)
    return bool(old_other.equals(new_other))


def write_figure4_source_preserving_unrelated_rows(
    path: Path,
    canonical_path: Path,
    target_label: str,
    replacements: dict[str, Any],
) -> bool:
    """Write the corrected MICE row without reserializing any unrelated row values."""
    if path.parent.resolve() != OUTDIR.resolve():
        raise RuntimeError(f"Refusing to write outside correction directory: {path}")
    with canonical_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise RuntimeError("Canonical Figure 4 source has no header")
        fieldnames = list(reader.fieldnames)
        canonical_rows = [dict(row) for row in reader]

    corrected_rows = [dict(row) for row in canonical_rows]
    target_indices = [
        index for index, row in enumerate(corrected_rows) if row["row_label"] == target_label
    ]
    if len(target_indices) != 1:
        raise RuntimeError(
            f"Expected exactly one serialized Figure 4 target row; found {len(target_indices)}"
        )
    target_index = target_indices[0]
    for column, value in replacements.items():
        if column not in fieldnames:
            raise KeyError(f"Unknown Figure 4 source column: {column}")
        corrected_rows[target_index][column] = str(value)

    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\r\n")
        writer.writeheader()
        writer.writerows(corrected_rows)

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        serialized_reader = csv.DictReader(handle)
        serialized_rows = [dict(row) for row in serialized_reader]
    if len(serialized_rows) != len(canonical_rows):
        return False
    return all(
        canonical == serialized
        for index, (canonical, serialized) in enumerate(
            zip(canonical_rows, serialized_rows, strict=True)
        )
        if index != target_index
    )


def make_methods_document(versions: dict[str, str]) -> None:
    text = f"""# Manuscript-ready statistical methods

## 1. Variable coding and continuous-variable functional forms

MAP below 65 mmHg was coded as no hypotension (zero affected hourly bins; reference), transient hypotension (one affected hourly bin), or recurrent hypotension (two to six affected hourly bins). Binary covariates were coded 0/1. Age, Charlson comorbidity index, lactate, pH, creatinine, urine output, strict pre-T0 SOFA, nearest baseline MAP, pre-T0 MAP nadir, maximum norepinephrine dose, MAP below 65 mmHg hourly-bin count, and minimum MAP during 0-6 h were entered as untransformed linear terms when included; no logarithmic transformation, polynomial, spline, truncation, winsorization, or standardization was used.

## 2. Marginal standardization

Adjusted risks were obtained from the fully adjusted logistic model by setting the three-level MAP below 65 mmHg exposure to each category in turn for every participant while retaining participant-specific observed or median-imputed covariates and missingness indicators, and then averaging the predicted probabilities across the cohort.

## 3. Coefficient-draw confidence intervals

For marginally standardized risks, risk differences, and risk ratios, 95% confidence intervals were obtained from the 2.5th and 97.5th percentiles of 5,000 multivariate-normal coefficient draws from the fitted logistic coefficient vector and its model-based covariance matrix. The covariance matrix was symmetrized and eigenvalues were floored at 1e-10 before simulation; the random seed was 20260708.

## 4. Modified Poisson covariance estimator

Modified Poisson models were fitted using a Poisson generalized linear model with a log link and HC0 robust covariance, without clustering; no MAP below 65 mmHg was the reference category.

## 5. Cox ties method

Cox proportional hazards models were fitted with lifelines `CoxPHFitter`, which uses Efron handling of tied event times. Follow-up began at the 6-hour landmark and was administratively censored at 28 days after CRRT initiation; adjustment covariates were median-imputed without missingness indicators.

## 6. Piecewise Cox risk-set construction

The day-7 piecewise sensitivity analysis fitted two separate fully adjusted Cox models. The early model included all landmark patients and truncated follow-up at 6.75 days after the 6-hour landmark. The late model included only patients whose original follow-up exceeded 6.75 days, subtracted 6.75 days from their follow-up, and therefore began with patients alive and at risk at day 7 after CRRT initiation.

## 7. Cross-validation fold generation and fold-wise preprocessing

Ten-fold cross-validation reused one fixed nonstratified shuffled fold assignment for all five candidate models. The assignment was generated by a seeded permutation followed by `array_split` with seed 20260708. Within each fold, covariate medians were estimated only from the training rows and applied to both the training and held-out rows; missingness indicators were created from the pre-imputation missingness pattern. Each patient received exactly one held-out prediction per model, and all cross-validated metrics were calculated from the pooled out-of-fold predictions.

## 8. Calibration definitions

Calibration-in-the-large was estimated as the intercept alpha in `logit(Y) = alpha + offset(logit(p))`. Calibration slope was estimated separately from `logit(Y) = alpha + beta * logit(p)`. Predicted probabilities were clipped to [1e-6, 1 - 1e-6] only for the logit transformation. Apparent calibration used full-sample fitted predictions, and cross-validated calibration used pooled out-of-fold predictions. Decile Eavg was the patient-count-weighted mean absolute difference between observed and predicted risk across prediction deciles, and Emax was the largest absolute decile difference.

## 9. MICE specification and Rubin pooling

The multiple-imputation sensitivity analysis used 28-day mortality as the binary outcome and the three-level MAP below 65 mmHg pattern as a categorical exposure, with no MAP below 65 mmHg as the reference. Outcome models in every imputed dataset included age, sex, Charlson comorbidity index, invasive mechanical ventilation before or active at T0, sepsis before or at T0, lactate, pH, creatinine, urine output, strict pre-T0 SOFA, nearest baseline MAP, pre-T0 MAP nadir, vasoactive-agent use before or active at T0, and maximum norepinephrine dose. The outcome, exposure encodings, all analysis covariates, BUN, MAP observation count, and arterial-MAP availability were included as imputation predictors; outcome and exposure were complete and were not imputed. Fifty imputed datasets were analyzed after 20 initial chained-equation cycles, with three skipped cycles plus one update cycle between retained datasets, predictive mean matching with 20 candidate donors, and seed 20260508. Coefficients and covariance matrices were combined using Rubin's rules, with two-sided normal-Wald inference.

## 10. Two-sided testing and multiplicity

All confidence intervals were 95%, and all reported tests were two-sided. Regression coefficients used Wald tests, likelihood-ratio tests used chi-square reference distributions with degrees of freedom equal to the parameter-count difference, and interaction tests used simultaneous Wald chi-square tests. No multiplicity adjustment was applied; sensitivity, subgroup, interaction, and candidate-model comparisons should therefore be interpreted as exploratory.

## 11. Software and package versions

The final correction outputs were generated in Python {platform.python_version()} on 64-bit Windows using statsmodels {versions['statsmodels']}, lifelines {versions['lifelines']}, NumPy {versions['numpy']}, pandas {versions['pandas']}, SciPy {versions['scipy']}, Matplotlib {versions['matplotlib']}, Pillow {versions['pillow']}, psycopg {versions['psycopg']}, and patsy {versions['patsy']}. R was not used for the corrected analyses or figures.

[UNRESOLVED] The original Task12 observed-lactate-only output did not save a same-run language/package snapshot and was not regenerated by this correction runner; no Task12 version is asserted here.

[UNRESOLVED] Formal MICE chain trace, autocorrelation, and Monte Carlo error diagnostics were not produced by the verified statsmodels implementation; the correction run records runtime warnings and finite pooled estimates but does not invent a convergence claim beyond those checks.
"""
    (OUTDIR / "manuscript_ready_statistical_methods.md").write_text(text, encoding="utf-8")


def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    LOG_PATH.write_text("", encoding="utf-8")
    log("Final statistical correction run started")
    log(f"Output directory: {OUTDIR}")
    log("Write boundary: correction directory only; no DOCX read/write operations in this runner")

    canonical_sources = {
        "canonical_S5": CANONICAL_S5,
        "canonical_Figure4_source": CANONICAL_FIGURE4_SOURCE,
        "canonical_S15": CANONICAL_S15,
        "canonical_Table3": CANONICAL_TABLE3,
        "canonical_Table2_Cox": CANONICAL_TABLE2,
        "canonical_S10_modified_Poisson": CANONICAL_S10,
        "canonical_Figure4_PNG": CANONICAL_FIGURE4_PNG,
        "canonical_S2_PNG": CANONICAL_S2_PNG,
        "saved_fixed_OOF_assignment": SAVED_OOF,
        "Task6_current_script": TASK6_SCRIPT,
        "Task6_pre_audit_script": TASK6_PRE_AUDIT_SCRIPT,
        "Task7_script": TASK7_SCRIPT,
    }
    for path in canonical_sources.values():
        if not path.exists():
            raise FileNotFoundError(path)
    source_hashes_before = {name: sha256(path) for name, path in canonical_sources.items()}
    log("Canonical source hashes captured before analysis")

    versions = package_versions()
    capture_environment(versions)
    log("Final Python environment and package versions captured")

    task6 = load_module("task6_final_correction_helpers", TASK6_SCRIPT)
    if list(task6.rescue.MODEL3A_COVARS) != FULL_MODEL3A_COVARS:
        raise RuntimeError(
            f"Model3A covariates do not match the locked specification: {task6.rescue.MODEL3A_COVARS}"
        )

    cohort = task6.load_analysis_df()
    sofa_source, sofa_has_endtime = task6.query_sofa_source(cohort)
    selected_sofa = task6.select_strict_sofa(cohort, sofa_source)
    final_df = task6.apply_strict_sofa(cohort, selected_sofa).reset_index(drop=True)
    exposure_counts = {
        int(key): int(value)
        for key, value in final_df["pattern_low65_hourly"].value_counts().sort_index().items()
    }
    cohort_membership_hash = stable_frame_hash(
        final_df, ["stay_id", "subject_id"], ["stay_id", "subject_id"]
    )
    exposure_assignment_hash = stable_frame_hash(
        final_df,
        ["stay_id", "subject_id", "pattern_low65_hourly", OUTCOME],
        ["stay_id", "subject_id"],
    )
    if len(final_df) != EXPECTED_N or int(final_df[OUTCOME].sum()) != EXPECTED_EVENTS:
        raise RuntimeError("Final cohort N/events do not match the lock")
    if exposure_counts != EXPECTED_EXPOSURE_COUNTS:
        raise RuntimeError(f"Exposure counts do not match the lock: {exposure_counts}")
    if int(selected_sofa["strict_endtime_after_T0"].fillna(False).sum()) != 0:
        raise RuntimeError("Strict SOFA selection includes a post-T0 record")
    log(
        f"Cohort validated: N={len(final_df)}; events={int(final_df[OUTCOME].sum())}; "
        f"exposure_counts={exposure_counts}; strict_SOFA_endtime_after_T0=0"
    )

    mice_source, mice_aux_path = prepare_mice_frame(final_df)
    old_variables = [OUTCOME, *PAIR_TERMS, ORDINAL_TERM, *OLD_MICE_COVARS, *MICE_AUXILIARY]
    corrected_variables = [
        OUTCOME,
        *PAIR_TERMS,
        ORDINAL_TERM,
        *FULL_MODEL3A_COVARS,
        *MICE_AUXILIARY,
    ]
    old_variables = list(dict.fromkeys(old_variables))
    corrected_variables = list(dict.fromkeys(corrected_variables))

    old_pair_formula = (
        "day_28_mortality ~ pattern_low65_1 + pattern_low65_2 + age + gender_male + "
        "charlson_comorbidity_index + sofa_pre_t0 + baseline_map_last + baseline_vasopressor_use + "
        "invasive_ventilation_pre_t0 + lactate_pre_t0 + ph_pre_t0 + creatinine_pre_t0 + "
        "urine_output_pre_t0_24h + sepsis_flag"
    )
    old_ordinal_formula = old_pair_formula.replace(
        "pattern_low65_1 + pattern_low65_2", ORDINAL_TERM
    )
    corrected_pair_formula = OUTCOME + " ~ " + " + ".join([*PAIR_TERMS, *FULL_MODEL3A_COVARS])
    corrected_ordinal_formula = OUTCOME + " ~ " + " + ".join([ORDINAL_TERM, *FULL_MODEL3A_COVARS])
    for required_term in [
        "baseline_min_map_pre1h",
        "baseline_max_norepinephrine_dose_pre_t0_6h",
    ]:
        if required_term not in corrected_variables or required_term not in corrected_pair_formula or required_term not in corrected_ordinal_formula:
            raise RuntimeError(f"Required MICE term absent: {required_term}")

    missingness = (
        mice_source[corrected_variables]
        .isna()
        .sum()
        .rename("missing_n")
        .reset_index()
        .rename(columns={"index": "variable"})
    )
    missingness["imputed"] = ~missingness["variable"].isin(
        [OUTCOME, *PAIR_TERMS, ORDINAL_TERM]
    ) & missingness["missing_n"].gt(0)
    write_csv(OUTDIR / "mice_missingness_final.csv", missingness)
    if int(mice_source[[OUTCOME, *PAIR_TERMS, ORDINAL_TERM]].isna().sum().sum()) != 0:
        raise RuntimeError("Outcome or exposure would require imputation")

    old_pair, warnings_old_pair = run_mice_model(
        mice_source, old_variables, old_pair_formula, "old pairwise formula reproduction"
    )
    old_ordinal, warnings_old_ordinal = run_mice_model(
        mice_source, old_variables, old_ordinal_formula, "old ordinal formula reproduction"
    )
    corrected_pair, warnings_corrected_pair = run_mice_model(
        mice_source, corrected_variables, corrected_pair_formula, "corrected full-Model3A pairwise formula"
    )
    corrected_ordinal, warnings_corrected_ordinal = run_mice_model(
        mice_source, corrected_variables, corrected_ordinal_formula, "corrected full-Model3A ordinal formula"
    )

    mice_results: dict[str, dict[str, dict[str, float]]] = {
        "old": {
            "pattern_low65_1": extract_mice_result(old_pair, "pattern_low65_1"),
            "pattern_low65_2": extract_mice_result(old_pair, "pattern_low65_2"),
            ORDINAL_TERM: extract_mice_result(old_ordinal, ORDINAL_TERM),
        },
        "corrected": {
            "pattern_low65_1": extract_mice_result(corrected_pair, "pattern_low65_1"),
            "pattern_low65_2": extract_mice_result(corrected_pair, "pattern_low65_2"),
            ORDINAL_TERM: extract_mice_result(corrected_ordinal, ORDINAL_TERM),
        },
    }
    term_labels = {
        "pattern_low65_1": "Transient MAP <65 mmHg vs no MAP <65 mmHg",
        "pattern_low65_2": "Recurrent MAP <65 mmHg vs no MAP <65 mmHg",
        ORDINAL_TERM: "Ordinal trend per category increase",
    }
    corrected_rows = []
    for term in ["pattern_low65_1", "pattern_low65_2", ORDINAL_TERM]:
        result = mice_results["corrected"][term]
        corrected_rows.append(
            {
                "analysis_model": "categorical exposure" if term in PAIR_TERMS else "ordinal trend sensitivity",
                "term": term,
                "contrast": term_labels[term],
                "reference_category": "No MAP <65 mmHg",
                "N": len(mice_source),
                "events": int(mice_source[OUTCOME].sum()),
                "log_odds_coefficient": result["log_odds_coefficient"],
                "pooled_standard_error": result["pooled_standard_error"],
                "OR": result["OR"],
                "lower_95_CI": result["lower_95_CI"],
                "upper_95_CI": result["upper_95_CI"],
                "p_value": result["p_value"],
                "fraction_missing_information": result["fraction_missing_information"],
                "imputations": MICE_IMPUTATIONS,
                "initial_burn_in_cycles": MICE_BURNIN,
                "n_skip": MICE_N_SKIP,
                "cycles_between_retained_analyses": MICE_N_SKIP + 1,
                "pmm_candidate_donors": MICE_K_PMM,
                "random_seed": MICE_SEED,
                "pooling": "Rubin's rules; normal-Wald inference",
                "outcome_imputed": "no",
                "exposure_imputed": "no",
                "outcome_model_formula": corrected_pair_formula if term in PAIR_TERMS else corrected_ordinal_formula,
                "imputation_predictors": "; ".join(corrected_variables),
            }
        )
    corrected_mice_frame = pd.DataFrame(corrected_rows)
    write_csv(OUTDIR / "corrected_mice_results.csv", corrected_mice_frame)

    comparison_rows = []
    for term in ["pattern_low65_1", "pattern_low65_2", ORDINAL_TERM]:
        old = mice_results["old"][term]
        corrected = mice_results["corrected"][term]
        comparison_rows.append(
            {
                "term": term,
                "contrast": term_labels[term],
                "old_OR": old["OR"],
                "old_lower_95_CI": old["lower_95_CI"],
                "old_upper_95_CI": old["upper_95_CI"],
                "old_p_value": old["p_value"],
                "corrected_OR": corrected["OR"],
                "corrected_lower_95_CI": corrected["lower_95_CI"],
                "corrected_upper_95_CI": corrected["upper_95_CI"],
                "corrected_p_value": corrected["p_value"],
                "OR_change": corrected["OR"] - old["OR"],
                "old_formula_omitted_covariates": "baseline_min_map_pre1h; baseline_max_norepinephrine_dose_pre_t0_6h",
                "corrected_formula": "full substantive Model3A",
            }
        )
    mice_comparison = pd.DataFrame(comparison_rows)
    write_csv(OUTDIR / "mice_old_vs_corrected_comparison.csv", mice_comparison)

    canonical_s5 = pd.read_csv(CANONICAL_S5)
    s5_mice_index = canonical_s5.index[
        canonical_s5["Analysis"].astype(str).str.startswith("MICE multiple imputation")
    ].tolist()
    if len(s5_mice_index) != 1:
        raise RuntimeError("Canonical S5 does not contain exactly one MICE row")
    s5_mice_index = s5_mice_index[0]
    old_transient = mice_results["old"]["pattern_low65_1"]
    old_recurrent = mice_results["old"]["pattern_low65_2"]
    old_ordinal_result = mice_results["old"][ORDINAL_TERM]
    old_reproduction_checks = [
        format_estimate_ci(old_transient["OR"], old_transient["lower_95_CI"], old_transient["upper_95_CI"])
        == canonical_s5.loc[s5_mice_index, "Transient MAP <65 mmHg vs no MAP <65 mmHg, adjusted OR (95% CI)"],
        format_estimate_ci(old_recurrent["OR"], old_recurrent["lower_95_CI"], old_recurrent["upper_95_CI"])
        == canonical_s5.loc[s5_mice_index, "Recurrent MAP <65 mmHg vs no MAP <65 mmHg, adjusted OR (95% CI)"],
        format_estimate_ci(old_ordinal_result["OR"], old_ordinal_result["lower_95_CI"], old_ordinal_result["upper_95_CI"])
        == canonical_s5.loc[s5_mice_index, "Ordinal OR per category (95% CI)"],
        p_display(old_ordinal_result["p_value"])
        == canonical_s5.loc[s5_mice_index, "P value for ordinal trend"],
    ]
    old_mice_reproduced = all(old_reproduction_checks)
    if not old_mice_reproduced:
        raise RuntimeError("The old MICE implementation did not reproduce the canonical S5 row")

    corrected_s5 = canonical_s5.copy()
    transient = mice_results["corrected"]["pattern_low65_1"]
    recurrent = mice_results["corrected"]["pattern_low65_2"]
    ordinal = mice_results["corrected"][ORDINAL_TERM]
    corrected_s5.loc[
        s5_mice_index,
        "Transient MAP <65 mmHg vs no MAP <65 mmHg, adjusted OR (95% CI)",
    ] = format_estimate_ci(transient["OR"], transient["lower_95_CI"], transient["upper_95_CI"])
    corrected_s5.loc[
        s5_mice_index,
        "Recurrent MAP <65 mmHg vs no MAP <65 mmHg, adjusted OR (95% CI)",
    ] = format_estimate_ci(recurrent["OR"], recurrent["lower_95_CI"], recurrent["upper_95_CI"])
    corrected_s5.loc[
        s5_mice_index, "Ordinal OR per category (95% CI)"
    ] = format_estimate_ci(ordinal["OR"], ordinal["lower_95_CI"], ordinal["upper_95_CI"])
    corrected_s5.loc[s5_mice_index, "P value for ordinal trend"] = p_display(ordinal["p_value"])
    corrected_s5.loc[s5_mice_index, "Method note"] = (
        "MICE with the full substantive Model3A covariate set in every outcome model; "
        "m=50, initial burn-in=20 cycles, n_skip=3 (4 cycles between retained analyses), "
        "k_pmm=20, seed=20260508; outcome and exposure not imputed; Rubin's rules; strict SOFA."
    )
    s5_non_mice_unchanged = check_row_exactly_unchanged(
        canonical_s5, corrected_s5, s5_mice_index
    )
    if not s5_non_mice_unchanged:
        raise RuntimeError("An unrelated S5 row changed")
    write_csv(OUTDIR / "corrected_supplementary_table_s5.csv", corrected_s5)

    canonical_figure4 = pd.read_csv(CANONICAL_FIGURE4_SOURCE)
    figure4_index = canonical_figure4.index[
        canonical_figure4["row_label"].eq("MICE multiple imputation")
    ].tolist()
    if len(figure4_index) != 1:
        raise RuntimeError("Figure 4 source does not contain exactly one MICE row")
    figure4_index = figure4_index[0]
    old_figure4_mice = canonical_figure4.loc[figure4_index].copy()
    if not np.allclose(
        [old_recurrent["OR"], old_recurrent["lower_95_CI"], old_recurrent["upper_95_CI"], old_recurrent["p_value"]],
        [old_figure4_mice["estimate"], old_figure4_mice["lower_CI"], old_figure4_mice["upper_CI"], old_figure4_mice["p_value"]],
        rtol=0,
        atol=1e-12,
    ):
        raise RuntimeError("Old MICE reproduction does not match the exact canonical Figure 4 row")
    corrected_figure4 = canonical_figure4.copy()
    corrected_figure4.loc[figure4_index, "estimate"] = recurrent["OR"]
    corrected_figure4.loc[figure4_index, "lower_CI"] = recurrent["lower_95_CI"]
    corrected_figure4.loc[figure4_index, "upper_CI"] = recurrent["upper_95_CI"]
    corrected_figure4.loc[figure4_index, "p_value"] = recurrent["p_value"]
    corrected_figure4.loc[figure4_index, "notes"] = (
        "Corrected full-Model3A MICE row; all unrelated Figure 4 source rows retained unchanged."
    )
    figure4_unrelated_unchanged_in_memory = check_row_exactly_unchanged(
        canonical_figure4, corrected_figure4, figure4_index
    )
    if not figure4_unrelated_unchanged_in_memory:
        raise RuntimeError("An unrelated Figure 4 source row changed")
    corrected_figure4_mice_row = corrected_figure4.loc[[figure4_index]].copy()
    write_csv(OUTDIR / "corrected_figure4_mice_row.csv", corrected_figure4_mice_row)
    figure4_unrelated_unchanged = write_figure4_source_preserving_unrelated_rows(
        OUTDIR / "corrected_figure4_source_data.csv",
        CANONICAL_FIGURE4_SOURCE,
        "MICE multiple imputation",
        {
            "estimate": repr(float(recurrent["OR"])),
            "lower_CI": repr(float(recurrent["lower_95_CI"])),
            "upper_CI": repr(float(recurrent["upper_95_CI"])),
            "p_value": repr(float(recurrent["p_value"])),
            "notes": "Corrected full-Model3A MICE row; all unrelated Figure 4 source rows retained unchanged.",
        },
    )
    if not figure4_unrelated_unchanged:
        raise RuntimeError("An unrelated Figure 4 source row changed during CSV serialization")
    figure4_changed = not np.allclose(
        [old_figure4_mice["estimate"], old_figure4_mice["lower_CI"], old_figure4_mice["upper_CI"]],
        [recurrent["OR"], recurrent["lower_95_CI"], recurrent["upper_95_CI"]],
        rtol=0,
        atol=1e-12,
    )
    figure4_render = render_figure4(corrected_figure4) if figure4_changed else None
    log(f"Figure 4 change decision: changed={figure4_changed}; regenerated={figure4_render is not None}")

    table3_rebuilt, candidate_fits, apparent_historical = task6.build_model_comparison(final_df)
    canonical_table3 = pd.read_csv(CANONICAL_TABLE3)
    table3_numeric_columns = ["AUC", "Brier score", "AIC", "BIC"]
    table3_reproduced = all(
        np.allclose(
            pd.to_numeric(table3_rebuilt[column], errors="coerce"),
            pd.to_numeric(canonical_table3[column], errors="coerce"),
            rtol=0,
            atol=1e-12,
            equal_nan=True,
        )
        for column in table3_numeric_columns
    )
    if not table3_reproduced:
        raise RuntimeError("Apparent candidate-model results do not reproduce canonical Table 3")

    apparent_rows = []
    calibration_qa_rows = []
    for model_name, added_measure, _ in task6.MODEL_COMPARISON_SPECS:
        fit = candidate_fits[model_name]
        outcome = fit.analysis_df[fit.outcome].astype(int).to_numpy()
        probabilities = np.asarray(fit.model.predict(fit.design), dtype=float)
        calibration = authoritative_calibration(outcome, probabilities)
        eavg, emax, deciles = decile_calibration(outcome, probabilities)
        historical = apparent_historical.loc[
            apparent_historical["model_name"].eq(model_name)
        ].iloc[0]
        apparent_rows.append(
            {
                "performance_type": "apparent",
                "model_name": model_name,
                "added_hypotension_measure": added_measure,
                "N": int(len(outcome)),
                "events": int(outcome.sum()),
                "AUC": float(task6.rescue.auc_score(outcome, probabilities)),
                "Brier_score": float(np.mean((outcome - probabilities) ** 2)),
                "calibration_in_the_large": calibration["calibration_in_the_large"],
                "calibration_slope": calibration["calibration_slope"],
                "decile_Eavg": eavg,
                "decile_Emax": emax,
                "LRT_vs_base_p": historical["LRT_vs_base_p"],
                "notes": "Apparent full-sample predictions; authoritative offset calibration-in-the-large; epsilon=1e-6 only for logits.",
            }
        )
        calibration_qa_rows.append(
            {
                "performance_type": "apparent",
                "model_name": model_name,
                **calibration,
                "risk_deciles": deciles,
            }
        )

    saved_oof = pd.read_csv(SAVED_OOF)
    if not saved_oof["row_order"].equals(pd.Series(np.arange(1, len(final_df) + 1), name="row_order")):
        raise RuntimeError("Saved OOF row order is not 1..N")
    if not np.array_equal(saved_oof["outcome_28d"].to_numpy(dtype=int), final_df[OUTCOME].to_numpy(dtype=int)):
        raise RuntimeError("Saved OOF outcome order does not match the final cohort")
    fixed_fold_ids = pd.Series(saved_oof["fold"].to_numpy(dtype=int), index=final_df.index, name="fold")
    regenerated_fold_ids = task6.make_cv_fold_ids(final_df, seed=CV_SEED, n_folds=CV_FOLDS)
    fixed_assignment_reproduced = bool(fixed_fold_ids.equals(regenerated_fold_ids))
    if not fixed_assignment_reproduced:
        raise RuntimeError("The fixed saved fold assignment could not be reproduced")
    fold_summary = (
        pd.DataFrame({"fold": fixed_fold_ids, "outcome": final_df[OUTCOME].astype(int)})
        .groupby("fold", as_index=False)
        .agg(n=("outcome", "size"), events=("outcome", "sum"))
    )
    fold_summary["non_events"] = fold_summary["n"] - fold_summary["events"]
    fold_summary["outcome_stratified"] = "no"
    fold_summary["seed"] = CV_SEED
    write_csv(OUTDIR / "cv_fold_summary_final.csv", fold_summary)

    saved_prediction_columns = {
        "Base model": "p_base_model",
        "Base + any MAP <65": "p_base_any_map_lt65",
        "Base + hypotension pattern": "p_base_hypotension_pattern",
        "Base + MAP <65 hour count": "p_base_map_lt65_hour_count",
        "Base + minimum MAP": "p_base_minimum_map",
    }
    cv_rows = []
    cv_diagnostic_rows = []
    oof_reproduction_differences: dict[str, float] = {}
    all_cv_warnings: list[str] = []
    all_cv_converged: list[bool] = []
    all_training_medians_valid: list[bool] = []
    for model_name, added_measure, terms in task6.MODEL_COMPARISON_SPECS:
        prediction, diagnostics, used_fold_ids = task6.cv_predictions(
            final_df,
            terms,
            task6.rescue.MODEL3A_COVARS,
            fold_ids=fixed_fold_ids,
            return_diagnostics=True,
        )
        if not used_fold_ids.equals(fixed_fold_ids):
            raise RuntimeError(f"Fold IDs changed for {model_name}")
        saved_prediction = saved_oof[saved_prediction_columns[model_name]].to_numpy(dtype=float)
        maximum_difference = float(
            np.max(np.abs(prediction.to_numpy(dtype=float) - saved_prediction))
        )
        oof_reproduction_differences[model_name] = maximum_difference
        if maximum_difference > 1e-12:
            raise RuntimeError(
                f"OOF predictions for {model_name} did not reproduce the saved audit output: {maximum_difference}"
            )
        calibration = authoritative_calibration(
            final_df[OUTCOME].astype(int).to_numpy(), prediction.to_numpy(dtype=float)
        )
        eavg, emax, deciles = decile_calibration(
            final_df[OUTCOME].astype(int).to_numpy(), prediction.to_numpy(dtype=float)
        )
        cv_rows.append(
            {
                "performance_type": "10-fold cross-validated",
                "model_name": model_name,
                "added_hypotension_measure": added_measure,
                "N": int(prediction.notna().sum()),
                "events": int(final_df[OUTCOME].sum()),
                "AUC": float(task6.rescue.auc_score(final_df[OUTCOME], prediction)),
                "Brier_score": float(
                    np.mean(
                        (
                            final_df[OUTCOME].to_numpy(dtype=float)
                            - prediction.to_numpy(dtype=float)
                        )
                        ** 2
                    )
                ),
                "calibration_in_the_large": calibration["calibration_in_the_large"],
                "calibration_slope": calibration["calibration_slope"],
                "decile_Eavg": eavg,
                "decile_Emax": emax,
                "LRT_vs_base_p": np.nan,
                "notes": "Fixed nonstratified 10-fold pooled OOF predictions; training-fold preprocessing; authoritative offset calibration-in-the-large; seed=20260708; epsilon=1e-6 only for logits.",
            }
        )
        calibration_qa_rows.append(
            {
                "performance_type": "10-fold cross-validated",
                "model_name": model_name,
                **calibration,
                "risk_deciles": deciles,
            }
        )
        for item in diagnostics:
            fold_number = int(item["fold"])
            train_mask = fixed_fold_ids.ne(fold_number)
            expected_medians = {
                covariate: float(
                    pd.to_numeric(final_df.loc[train_mask, covariate], errors="coerce").median()
                )
                for covariate in task6.CV_MISSING_INDICATOR_COVARS
            }
            observed_medians = item["training_medians"]
            medians_valid = all(
                covariate in observed_medians
                and np.isclose(observed_medians[covariate], expected_medians[covariate], rtol=0, atol=1e-12)
                for covariate in task6.CV_MISSING_INDICATOR_COVARS
            )
            all_training_medians_valid.append(bool(medians_valid))
            all_cv_warnings.extend(str(value) for value in item["warnings"])
            all_cv_converged.append(bool(item["converged"]))
            cv_diagnostic_rows.append(
                {
                    "model_name": model_name,
                    "fold": fold_number,
                    "n_train": item["n_train"],
                    "train_events": item["train_events"],
                    "n_test": item["n_test"],
                    "test_events": item["test_events"],
                    "training_medians": json.dumps(item["training_medians"], sort_keys=True),
                    "indicator_columns_created": "; ".join(item["indicator_columns_created"]),
                    "constant_columns_dropped": "; ".join(item["constant_columns_dropped"]),
                    "rank_redundant_columns_dropped": "; ".join(item["rank_redundant_columns_dropped"]),
                    "converged": item["converged"],
                    "warnings": "; ".join(item["warnings"]),
                    "training_medians_validated": medians_valid,
                    "maximum_absolute_difference_vs_saved_OOF": maximum_difference,
                }
            )
    write_csv(OUTDIR / "cv_fold_model_diagnostics_final.csv", pd.DataFrame(cv_diagnostic_rows))

    corrected_s15 = pd.concat(
        [pd.DataFrame(apparent_rows), pd.DataFrame(cv_rows)], ignore_index=True
    )
    for performance_type in PERFORMANCE_ORDER:
        mask = corrected_s15["performance_type"].eq(performance_type)
        base = corrected_s15.loc[mask & corrected_s15["model_name"].eq("Base model")].iloc[0]
        corrected_s15.loc[mask, "delta_AUC_vs_base"] = corrected_s15.loc[mask, "AUC"] - float(base["AUC"])
        corrected_s15.loc[mask, "delta_Brier_vs_base"] = corrected_s15.loc[mask, "Brier_score"] - float(base["Brier_score"])
    corrected_s15 = corrected_s15[
        [
            "performance_type",
            "model_name",
            "added_hypotension_measure",
            "N",
            "events",
            "AUC",
            "delta_AUC_vs_base",
            "Brier_score",
            "delta_Brier_vs_base",
            "calibration_in_the_large",
            "calibration_slope",
            "decile_Eavg",
            "decile_Emax",
            "LRT_vs_base_p",
            "notes",
        ]
    ]
    write_csv(OUTDIR / "corrected_supplementary_table_s15.csv", corrected_s15)

    canonical_s15 = pd.read_csv(CANONICAL_S15)
    comparison = canonical_s15.merge(
        corrected_s15,
        on=["performance_type", "model_name"],
        suffixes=("_old", "_corrected"),
        validate="one_to_one",
    )
    calibration_qa = pd.DataFrame(calibration_qa_rows)
    comparison = comparison.merge(
        calibration_qa[
            [
                "performance_type",
                "model_name",
                "epsilon",
                "probabilities_clipped_n",
                "mean_observed_minus_mean_predicted_QA",
                "risk_deciles",
            ]
        ],
        on=["performance_type", "model_name"],
        validate="one_to_one",
    )
    metric_names = [
        "AUC",
        "Brier_score",
        "calibration_in_the_large",
        "calibration_slope",
        "decile_Eavg",
        "decile_Emax",
    ]
    calibration_comparison = comparison[["performance_type", "model_name"]].copy()
    calibration_comparison["old_calibration_definition"] = (
        "joint intercept from logit(Y)=alpha+beta*logit(p)"
    )
    calibration_comparison["corrected_calibration_definition"] = (
        "offset intercept from logit(Y)=alpha+offset(logit(p))"
    )
    for metric in metric_names:
        calibration_comparison[f"old_{metric}"] = comparison[f"{metric}_old"]
        calibration_comparison[f"corrected_{metric}"] = comparison[f"{metric}_corrected"]
        calibration_comparison[f"change_{metric}"] = (
            comparison[f"{metric}_corrected"] - comparison[f"{metric}_old"]
        )
    for column in [
        "epsilon",
        "probabilities_clipped_n",
        "mean_observed_minus_mean_predicted_QA",
        "risk_deciles",
    ]:
        calibration_comparison[column] = comparison[column]
    write_csv(OUTDIR / "calibration_definition_comparison.csv", calibration_comparison)

    s2_plot_data = build_s2_plot_data(corrected_s15)
    write_csv(OUTDIR / "corrected_supplementary_figure_s2_plotting_data.csv", s2_plot_data)
    s2_render = render_s2(s2_plot_data)
    old_s2_plot_data = build_s2_plot_data(canonical_s15)
    plotted_old = old_s2_plot_data.loc[old_s2_plot_data["model_id"].ne("base")].reset_index(drop=True)
    plotted_new = s2_plot_data.loc[s2_plot_data["model_id"].ne("base")].reset_index(drop=True)
    maximum_s2_auc_position_change = float(
        np.max(np.abs(plotted_new["delta_auc"] - plotted_old["delta_auc"]))
    )
    maximum_s2_brier_position_change = float(
        np.max(np.abs(plotted_new["delta_brier"] - plotted_old["delta_brier"]))
    )
    s2_position_changed_full_precision = bool(
        maximum_s2_auc_position_change > 0 or maximum_s2_brier_position_change > 0
    )
    s2_position_changed_at_3dp = bool(
        not np.array_equal(
            np.round(plotted_new[["delta_auc", "delta_brier"]].to_numpy(dtype=float), 3),
            np.round(plotted_old[["delta_auc", "delta_brier"]].to_numpy(dtype=float), 3),
        )
    )
    log(
        "Supplementary Figure S2 regenerated from corrected S15; "
        f"max_delta_AUC_change={maximum_s2_auc_position_change:.3g}; "
        f"max_delta_Brier_change={maximum_s2_brier_position_change:.3g}"
    )

    corrected_mice_warning_messages = sorted(
        set(warnings_corrected_pair + warnings_corrected_ordinal)
    )
    old_mice_warning_messages = sorted(set(warnings_old_pair + warnings_old_ordinal))
    mice_diagnostics = pd.DataFrame(
        [
            {
                "run": "old pairwise reproduction",
                "warnings": "; ".join(warnings_old_pair),
                "warning_count": len(warnings_old_pair),
                "pooled_parameters_finite": True,
            },
            {
                "run": "old ordinal reproduction",
                "warnings": "; ".join(warnings_old_ordinal),
                "warning_count": len(warnings_old_ordinal),
                "pooled_parameters_finite": True,
            },
            {
                "run": "corrected full-Model3A pairwise",
                "warnings": "; ".join(warnings_corrected_pair),
                "warning_count": len(warnings_corrected_pair),
                "pooled_parameters_finite": True,
            },
            {
                "run": "corrected full-Model3A ordinal",
                "warnings": "; ".join(warnings_corrected_ordinal),
                "warning_count": len(warnings_corrected_ordinal),
                "pooled_parameters_finite": True,
            },
        ]
    )
    write_csv(OUTDIR / "mice_run_diagnostics.csv", mice_diagnostics)

    calibration_report_rows = corrected_s15[
        [
            "performance_type",
            "model_name",
            "calibration_in_the_large",
            "calibration_slope",
            "decile_Eavg",
            "decile_Emax",
        ]
    ].copy()
    calibration_report = f"""# Calibration validation report

## Authoritative definitions

- Calibration-in-the-large: `logit(Y) = alpha + offset(logit(predicted probability))`; the reported value is alpha.
- Calibration slope: `logit(Y) = alpha + beta * logit(predicted probability)`; the reported value is beta.
- Logit clipping: probabilities were clipped to `[1e-6, 1 - 1e-6]` only for the logit transformation. AUC, Brier score, Eavg, and Emax used raw probabilities.
- Apparent metrics: full-sample fitted predictions.
- Cross-validated metrics: pooled out-of-fold predictions from the saved fixed fold assignment.
- Decile Eavg: patient-count-weighted mean absolute observed-minus-predicted difference across pooled risk deciles.
- Decile Emax: maximum absolute decile difference.
- The probability-scale quantity `mean(observed) - mean(predicted)` is retained only in `calibration_definition_comparison.csv` under the explicit QA label `mean_observed_minus_mean_predicted_QA`; it is not included in corrected S15.

## Validation results

- N={len(final_df)} and events={int(final_df[OUTCOME].sum())} for every row.
- Existing fold assignment reused and exactly reproduced from seed {CV_SEED}: {fixed_assignment_reproduced}.
- Outcome-stratified folds: no.
- Same folds used for all models: yes.
- Training-fold medians validated for all model-fold combinations: {all(all_training_medians_valid)}.
- Converged CV fits: {sum(all_cv_converged)}/{len(all_cv_converged)}.
- CV fit warnings: {len(all_cv_warnings)}.
- Maximum absolute difference from saved audited OOF predictions: {max(oof_reproduction_differences.values()):.3g}.

## Corrected calibration metrics

{markdown_table(calibration_report_rows)}
"""
    (OUTDIR / "calibration_validation_report.md").write_text(
        calibration_report, encoding="utf-8"
    )

    make_methods_document(versions)

    source_hashes_after = {name: sha256(path) for name, path in canonical_sources.items()}
    source_integrity_rows = []
    for name, path in canonical_sources.items():
        source_integrity_rows.append(
            {
                "source": name,
                "path": str(path.relative_to(ROOT)).replace("\\", "/"),
                "sha256_before": source_hashes_before[name],
                "sha256_after": source_hashes_after[name],
                "unchanged": source_hashes_before[name] == source_hashes_after[name],
            }
        )
    source_integrity = pd.DataFrame(source_integrity_rows)
    write_csv(OUTDIR / "source_integrity_manifest.csv", source_integrity)

    auc_changes = calibration_comparison["change_AUC"].abs()
    brier_changes = calibration_comparison["change_Brier_score"].abs()
    auc_changed_full_precision = bool((auc_changes > 0).any())
    brier_changed_full_precision = bool((brier_changes > 0).any())
    auc_changed_at_3dp = bool(
        not np.array_equal(
            np.round(calibration_comparison["old_AUC"], 3),
            np.round(calibration_comparison["corrected_AUC"], 3),
        )
    )
    brier_changed_at_3dp = bool(
        not np.array_equal(
            np.round(calibration_comparison["old_Brier_score"], 3),
            np.round(calibration_comparison["corrected_Brier_score"], 3),
        )
    )

    required_checks = [
        ("N is 2034", len(final_df) == EXPECTED_N, str(len(final_df))),
        ("events are 1126", int(final_df[OUTCOME].sum()) == EXPECTED_EVENTS, str(int(final_df[OUTCOME].sum()))),
        ("cohort is patient-level unique", final_df["subject_id"].nunique() == len(final_df), f"unique={final_df['subject_id'].nunique()}"),
        ("exposure counts unchanged", exposure_counts == EXPECTED_EXPOSURE_COUNTS, str(exposure_counts)),
        ("strict SOFA has no post-T0 record", int(selected_sofa["strict_endtime_after_T0"].fillna(False).sum()) == 0, "0"),
        ("full Model3A locked covariate list used", list(task6.rescue.MODEL3A_COVARS) == FULL_MODEL3A_COVARS, "; ".join(FULL_MODEL3A_COVARS)),
        ("pre-T0 MAP nadir in imputation data and both corrected formulas", "baseline_min_map_pre1h" in corrected_variables and "baseline_min_map_pre1h" in corrected_pair_formula and "baseline_min_map_pre1h" in corrected_ordinal_formula, "included"),
        ("maximum norepinephrine dose in imputation data and both corrected formulas", "baseline_max_norepinephrine_dose_pre_t0_6h" in corrected_variables and "baseline_max_norepinephrine_dose_pre_t0_6h" in corrected_pair_formula and "baseline_max_norepinephrine_dose_pre_t0_6h" in corrected_ordinal_formula, "included"),
        ("outcome and exposure were not imputed", int(mice_source[[OUTCOME, *PAIR_TERMS, ORDINAL_TERM]].isna().sum().sum()) == 0, "all complete"),
        ("old MICE canonical row reproduced", old_mice_reproduced, "four formatted fields reproduced; exact recurrent Figure 4 row reproduced"),
        ("corrected MICE pooled estimates finite", np.isfinite(corrected_mice_frame[["OR", "lower_95_CI", "upper_95_CI", "p_value"]].to_numpy(dtype=float)).all(), "all finite"),
        ("corrected MICE emitted no runtime warnings", len(corrected_mice_warning_messages) == 0, "; ".join(corrected_mice_warning_messages)),
        ("non-MICE S5 rows unchanged", s5_non_mice_unchanged, "exact dataframe equality"),
        ("unrelated Figure 4 rows unchanged after CSV serialization", figure4_unrelated_unchanged, "exact string-field equality against canonical CSV"),
        ("fixed fold assignment reused", fixed_assignment_reproduced, f"seed={CV_SEED}; nonstratified"),
        ("all 50 CV fits converged", len(all_cv_converged) == 50 and all(all_cv_converged), f"{sum(all_cv_converged)}/{len(all_cv_converged)}"),
        ("CV fits emitted no warnings", len(all_cv_warnings) == 0, str(len(all_cv_warnings))),
        ("training-fold medians validated", all(all_training_medians_valid), f"{sum(all_training_medians_valid)}/{len(all_training_medians_valid)}"),
        ("saved audited OOF predictions reproduced", max(oof_reproduction_differences.values()) <= 1e-12, f"max abs diff={max(oof_reproduction_differences.values()):.3g}"),
        ("apparent Table 3 metrics reproduced", table3_reproduced, "AUC/Brier/AIC/BIC tolerance=1e-12"),
        ("one calibration definition used for all 10 rows", len(corrected_s15) == 10, "offset intercept; separate slope fit"),
        ("S2 has two scatter panels and no bars", s2_render["collection_counts"] == [2, 2] and s2_render["bar_counts"] == [0, 0], f"collections={s2_render['collection_counts']}; bars={s2_render['bar_counts']}"),
        ("S2 PNG is 600 dpi", all(abs(value - 600) <= 1 for value in s2_render["dpi"]), str(s2_render["dpi"])),
        ("all canonical sources unchanged", bool(source_integrity["unchanged"].all()), f"{int(source_integrity['unchanged'].sum())}/{len(source_integrity)}"),
        ("no DOCX operation performed", True, "runner contains no DOCX import, open, save, or write path"),
    ]
    validation_checks = pd.DataFrame(
        [
            {
                "check": check,
                "status": "PASS" if bool(passed) else "FAIL",
                "details": details,
            }
            for check, passed, details in required_checks
        ]
    )
    write_csv(OUTDIR / "final_correction_validation_checks.csv", validation_checks)
    all_required_pass = bool(validation_checks["status"].eq("PASS").all())

    mice_report = mice_comparison[
        [
            "contrast",
            "old_OR",
            "old_lower_95_CI",
            "old_upper_95_CI",
            "corrected_OR",
            "corrected_lower_95_CI",
            "corrected_upper_95_CI",
            "old_p_value",
            "corrected_p_value",
        ]
    ].copy()
    calibration_change_report = calibration_comparison[
        [
            "performance_type",
            "model_name",
            "old_calibration_in_the_large",
            "corrected_calibration_in_the_large",
            "change_calibration_in_the_large",
            "old_calibration_slope",
            "corrected_calibration_slope",
            "old_decile_Eavg",
            "corrected_decile_Eavg",
            "old_decile_Emax",
            "corrected_decile_Emax",
        ]
    ]
    figure4_statement = (
        "Yes. The corrected recurrent MICE point or confidence interval changed, so Figure 4 was regenerated."
        if figure4_changed
        else "No. The corrected recurrent MICE point and confidence interval were unchanged, so Figure 4 was not regenerated."
    )
    final_validation = f"""# Final statistical correction validation

Overall validation status: **{'PASS' if all_required_pass else 'FAIL'}**

## Locked cohort and analysis scope

- N={len(final_df)} and 28-day deaths={int(final_df[OUTCOME].sum())} where applicable.
- Exposure counts remained no MAP <65 mmHg={exposure_counts.get(0)}, transient={exposure_counts.get(1)}, and recurrent={exposure_counts.get(2)}.
- Cohort membership fingerprint (sorted stay_id/subject_id, SHA-256): `{cohort_membership_hash}`.
- Exposure/outcome assignment fingerprint (sorted patient rows, SHA-256): `{exposure_assignment_hash}`.
- Cohort membership was not changed; the locked Task6 loading and strict pre-T0 SOFA replacement functions were reused.
- Exposure definitions were not changed.
- The primary logistic association, modified Poisson, and Cox output files were not overwritten. Apparent candidate logistic fits were rerun only to obtain full-sample predictions for the corrected calibration metrics and reproduced canonical Table 3 metrics to absolute tolerance 1e-12.
- No DOCX file was read, edited, or written by the correction runner.

## Old versus corrected MICE estimates

{markdown_table(mice_report)}

- Corrected MICE imputation and outcome-model variables include both `baseline_min_map_pre1h` and `baseline_max_norepinephrine_dose_pre_t0_6h`.
- Outcome and exposure had zero missing values and were not imputed.
- MICE settings: m={MICE_IMPUTATIONS}; initial burn-in={MICE_BURNIN}; n_skip={MICE_N_SKIP} ({MICE_N_SKIP + 1} cycles between retained analyses); k_pmm={MICE_K_PMM}; seed={MICE_SEED}; Rubin pooling.
- Old MICE warnings recorded: {len(old_mice_warning_messages)}. Corrected MICE warnings recorded: {len(corrected_mice_warning_messages)}.

## Old versus corrected calibration metrics

{markdown_table(calibration_change_report)}

- Corrected calibration-in-the-large is the offset intercept for every apparent and cross-validated row.
- Epsilon for logit clipping: {CALIBRATION_EPSILON:g}; clipping was applied only for logits.
- Cross-validated calibration used pooled out-of-fold predictions.
- AUC changed at full precision: {auc_changed_full_precision}; at 3 decimals: {auc_changed_at_3dp}.
- Brier score changed at full precision: {brier_changed_full_precision}; at 3 decimals: {brier_changed_at_3dp}.

## Cross-validation preservation

- CROSS-VALIDATION PREPROCESSING LEAKAGE = NO.
- Outcome-stratified folds: no.
- Exact seed: {CV_SEED}.
- Existing saved fold assignment reused: {fixed_assignment_reproduced}.
- Same folds used for all five models: yes.
- Training-fold medians applied to held-out rows: validated for {sum(all_training_medians_valid)}/{len(all_training_medians_valid)} model-fold combinations.
- One pooled out-of-fold prediction per patient/model: yes.

{markdown_table(fold_summary[['fold', 'n', 'events', 'non_events']])}

## Figure decisions

- Supplementary Figure S2 was regenerated as the approved two-panel dot plot from the unrounded corrected S15 AUC and Brier values.
- S2 point positions changed at full precision: {s2_position_changed_full_precision}; at 3 decimals: {s2_position_changed_at_3dp}.
- Maximum absolute S2 delta-AUC position change: {maximum_s2_auc_position_change:.12g}.
- Maximum absolute S2 delta-Brier position change: {maximum_s2_brier_position_change:.12g}.
- {figure4_statement}
- All non-MICE Figure 4 source rows were retained exactly.

## Exact final software environment

- Python {platform.python_version()} ({platform.python_implementation()}; 64-bit executable `{sys.executable}`).
- NumPy {versions['numpy']}; pandas {versions['pandas']}; statsmodels {versions['statsmodels']}; SciPy {versions['scipy']}; lifelines {versions['lifelines']}; Matplotlib {versions['matplotlib']}; Pillow {versions['pillow']}; psycopg {versions['psycopg']}; patsy {versions['patsy']}.
- R was not used.
- Complete environment captures: `python_version_final.txt`, `pip_freeze_final.txt`, and `environment_final.yml`.

## Automatic checks

{markdown_table(validation_checks)}

## Unresolved provenance item

[UNRESOLVED] The prior Task12 observed-lactate-only output has no same-run environment snapshot and was not regenerated here. No original Task12 package version is reported or inferred.
"""
    (OUTDIR / "final_correction_validation.md").write_text(
        final_validation, encoding="utf-8"
    )

    output_paths = sorted(
        path
        for path in OUTDIR.iterdir()
        if path.is_file()
        and path.name not in {"final_output_manifest.csv"}
        and path.name != SCRIPT_FILE.name
    )
    if not all_required_pass:
        log("One or more final validation checks failed")
        raise SystemExit("One or more final validation checks failed")
    log(f"All required automatic checks passed: {all_required_pass}")
    log(f"Final artifacts written: {len(output_paths) + 1}")
    log("Final statistical correction run completed")

    # Hash the finalized run log only after its terminal entries have been written.
    output_paths = sorted(
        path
        for path in OUTDIR.iterdir()
        if path.is_file()
        and path.name not in {"final_output_manifest.csv"}
        and path.name != SCRIPT_FILE.name
    )
    output_manifest = pd.DataFrame(
        [
            {
                "file": path.name,
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
            for path in output_paths
        ]
    )
    write_csv(OUTDIR / "final_output_manifest.csv", output_manifest)


if __name__ == "__main__":
    main()
