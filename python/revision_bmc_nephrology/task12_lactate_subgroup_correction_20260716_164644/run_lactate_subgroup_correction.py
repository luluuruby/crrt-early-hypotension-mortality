from __future__ import annotations

import hashlib
import importlib.util
import inspect
import math
import sys
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any


sys.dont_write_bytecode = True

SCRIPT_FILE = Path(__file__).resolve()
OUTDIR = SCRIPT_FILE.parent
ROOT = SCRIPT_FILE.parents[2]
TASK7_DIR = (
    ROOT
    / "revision_bmc_nephrology"
    / "task7_strict_SOFA_remaining_refresh_20260709_2125"
)
TASK7_SCRIPT = TASK7_DIR / "task7_reproducible_script.py"
EXTRACTION_SCRIPT = (
    ROOT
    / "SCI_Workflow-V2"
    / "SCI_Workflow"
    / "studies"
    / "crrt_early_hypotension_28d_mortality"
    / "01_extraction"
    / "versions"
    / "v1_1"
    / "run_ehi_audit_build.py"
)
OLD_S6_CSV = TASK7_DIR / "revised_supp_table_s6_subgroup_restriction_strict_SOFA.csv"

EXPECTED_FINAL_N = 2034
EXPECTED_FINAL_EVENTS = 1126
EXPECTED_RAW_LACTATE_MISSING = 267
EXPECTED_RAW_LACTATE_OBSERVED = 1767
EXPECTED_EXPOSURE_COUNTS = {0: 924, 1: 401, 2: 709}

OUTCOME = "day_28_mortality"
EXPOSURE = "pattern_low65_hourly"
EXPOSURE_TERMS = ["pattern_low65_1", "pattern_low65_2"]
MODIFIER = "lactate_ge2_observed"
INTERACTION_TERMS = [
    "pattern_low65_1_x_lactate_ge2",
    "pattern_low65_2_x_lactate_ge2",
]
MODEL_TERMS = [*EXPOSURE_TERMS, MODIFIER, *INTERACTION_TERMS]

EXPECTED_MODEL3A_WITHOUT_LACTATE = [
    "age",
    "gender_male",
    "charlson_comorbidity_index",
    "invasive_ventilation_pre_t0",
    "sepsis_flag",
    "ph_pre_t0",
    "creatinine_pre_t0",
    "urine_output_pre_t0_24h",
    "sofa_pre_t0",
    "baseline_map_last",
    "baseline_min_map_pre1h",
    "baseline_vasopressor_use",
    "baseline_max_norepinephrine_dose_pre_t0_6h",
]


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


task7 = load_module("task7_helpers_for_lactate_correction", TASK7_SCRIPT)
rescue = task7.rescue

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.tools.sm_exceptions import ConvergenceWarning, PerfectSeparationWarning


def p_display(value: float) -> str:
    if not np.isfinite(value):
        return "NOT_ESTIMABLE"
    return "<0.001" if value < 0.001 else f"{value:.3f}"


def markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "(none)"
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for _, row in df.iterrows():
        cells = []
        for col in cols:
            value = row[col]
            if value is None or (isinstance(value, float) and math.isnan(value)):
                text = ""
            else:
                text = str(value)
            cells.append(text.replace("\n", "<br>").replace("|", "\\|"))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_final_dataframe() -> tuple[pd.DataFrame, int, bool]:
    df, _, strict_after_t0 = task7.load_final_strict_df()
    # The strict definition requires a real source endtime. Task 6 has a historical
    # fallback that synthesizes endtime from starttime; this correction does not allow
    # that fallback to pass silently.
    _, has_real_sofa_endtime = task7.t6.query_sofa_source(
        df[["stay_id", "t0"]].drop_duplicates("stay_id")
    )
    df = df.copy()
    df["lactate_preT0_raw"] = pd.to_numeric(df["lactate_pre_t0"], errors="coerce")
    df["lactate_status"] = "missing"
    observed = df["lactate_preT0_raw"].notna()
    df.loc[observed & (df["lactate_preT0_raw"] < 2.0), "lactate_status"] = "lt2"
    df.loc[observed & (df["lactate_preT0_raw"] >= 2.0), "lactate_status"] = "ge2"
    df[MODIFIER] = np.nan
    df.loc[df["lactate_status"] == "lt2", MODIFIER] = 0.0
    df.loc[df["lactate_status"] == "ge2", MODIFIER] = 1.0
    return df, strict_after_t0, bool(has_real_sofa_endtime)


def hard_gate(
    df: pd.DataFrame, strict_after_t0: int, has_real_sofa_endtime: bool
) -> pd.DataFrame:
    checks = [
        ("final cohort N == 2034", len(df) == EXPECTED_FINAL_N, len(df)),
        (
            "28-day deaths == 1126",
            int(df[OUTCOME].sum()) == EXPECTED_FINAL_EVENTS,
            int(df[OUTCOME].sum()),
        ),
        (
            "raw pre-T0 lactate missing == 267",
            int(df["lactate_preT0_raw"].isna().sum()) == EXPECTED_RAW_LACTATE_MISSING,
            int(df["lactate_preT0_raw"].isna().sum()),
        ),
        (
            "raw pre-T0 lactate observed == 1767",
            int(df["lactate_preT0_raw"].notna().sum()) == EXPECTED_RAW_LACTATE_OBSERVED,
            int(df["lactate_preT0_raw"].notna().sum()),
        ),
        (
            "patient-level subject_id unique",
            int(df["subject_id"].nunique()) == len(df),
            f"unique={df['subject_id'].nunique()}, rows={len(df)}",
        ),
        (
            "stay_id unique",
            int(df["stay_id"].nunique()) == len(df),
            f"unique={df['stay_id'].nunique()}, rows={len(df)}",
        ),
        (
            "strict pre-T0 SOFA selected endtime after T0 == 0",
            strict_after_t0 == 0,
            strict_after_t0,
        ),
        (
            "mimiciv_derived.sofa has real endtime (no synthesized fallback)",
            has_real_sofa_endtime,
            has_real_sofa_endtime,
        ),
    ]
    return pd.DataFrame(
        [
            {"assertion": label, "status": "PASS" if passed else "FAIL", "observed": observed}
            for label, passed, observed in checks
        ]
    )


def write_failed_audit(gates: pd.DataFrame) -> None:
    text = "\n".join(
        [
            "# Audit of the pre-T0 lactate subgroup analysis",
            "",
            "## Status",
            "",
            "STOPPED BEFORE MODEL FITTING. At least one required hard assertion failed.",
            "",
            markdown_table(gates),
            "",
            "No odds ratio, confidence interval, or P value was generated.",
        ]
    )
    (OUTDIR / "audit_lactate_subgroup.md").write_text(text + "\n", encoding="utf-8")


def qc_counts(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    labels = {
        "lt2": "Observed pre-T0 lactate <2 mmol/L",
        "ge2": "Observed pre-T0 lactate >=2 mmol/L",
        "missing": "Pre-T0 lactate missing (internal QC only)",
    }
    for status in ["lt2", "ge2", "missing"]:
        sub = df.loc[df["lactate_status"] == status]
        row: dict[str, Any] = {
            "lactate_status": labels[status],
            "N": int(len(sub)),
            "events": int(sub[OUTCOME].sum()),
        }
        for level, prefix in [(0, "no"), (1, "transient"), (2, "recurrent")]:
            cell = sub.loc[sub[EXPOSURE] == level]
            row[f"{prefix}_N"] = int(len(cell))
            row[f"{prefix}_events"] = int(cell[OUTCOME].sum())
        rows.append(row)
    return pd.DataFrame(rows)


def verify_qc(df: pd.DataFrame, qc: pd.DataFrame) -> pd.DataFrame:
    observed_n = int((df["lactate_status"] != "missing").sum())
    assigned_missing = int(
        (
            df["lactate_preT0_raw"].isna()
            & df["lactate_status"].isin(["lt2", "ge2"])
        ).sum()
    )
    exposure_counts = {
        int(k): int(v) for k, v in df[EXPOSURE].value_counts().sort_index().items()
    }
    exactly_two = df["lactate_preT0_raw"].eq(2.0)
    exactly_two_misassigned = int(
        (exactly_two & df["lactate_status"].ne("ge2")).sum()
    )
    status_exposure_totals = {
        0: int(qc["no_N"].sum()),
        1: int(qc["transient_N"].sum()),
        2: int(qc["recurrent_N"].sum()),
    }
    checks = [
        (
            "N(<2) + N(>=2) == 1767",
            observed_n == EXPECTED_RAW_LACTATE_OBSERVED,
            observed_n,
        ),
        (
            "N(<2) + N(>=2) + N(missing) == 2034",
            int(qc["N"].sum()) == EXPECTED_FINAL_N,
            int(qc["N"].sum()),
        ),
        (
            "events across lactate states == 1126",
            int(qc["events"].sum()) == EXPECTED_FINAL_EVENTS,
            int(qc["events"].sum()),
        ),
        (
            "exposure totals restored to 924/401/709",
            status_exposure_totals == EXPECTED_EXPOSURE_COUNTS,
            status_exposure_totals,
        ),
        (
            "raw-lactate missing patients assigned to clinical subgroup == 0",
            assigned_missing == 0,
            assigned_missing,
        ),
        (
            "raw lactate exactly 2.0 mmol/L assigned to >=2 group",
            exactly_two_misassigned == 0,
            (
                f"N={int(exactly_two.sum())}, events="
                f"{int(df.loc[exactly_two, OUTCOME].sum())}, "
                f"misassigned={exactly_two_misassigned}"
            ),
        ),
        (
            "direct exposure counts equal 924/401/709",
            exposure_counts == EXPECTED_EXPOSURE_COUNTS,
            exposure_counts,
        ),
    ]
    return pd.DataFrame(
        [
            {"assertion": label, "status": "PASS" if passed else "FAIL", "observed": observed}
            for label, passed, observed in checks
        ]
    )


def reproduce_legacy_counts(df: pd.DataFrame) -> dict[str, int]:
    # This exactly mirrors the old Task 7 expression. In pandas, NaN >= 2 is False.
    legacy_ge2 = (df["lactate_preT0_raw"] >= 2.0).astype(float)
    return {
        "group0_N": int((legacy_ge2 == 0).sum()),
        "group0_events": int(df.loc[legacy_ge2 == 0, OUTCOME].sum()),
        "group1_N": int((legacy_ge2 == 1).sum()),
        "group1_events": int(df.loc[legacy_ge2 == 1, OUTCOME].sum()),
        "missing_assigned_group0_N": int(
            (df["lactate_preT0_raw"].isna() & (legacy_ge2 == 0)).sum()
        ),
    }


def prepare_design(
    df: pd.DataFrame,
) -> tuple[
    pd.DataFrame,
    pd.Series,
    pd.DataFrame,
    pd.DataFrame,
    list[str],
    list[str],
]:
    model3a_without_lactate = [
        col for col in rescue.MODEL3A_COVARS if col != "lactate_pre_t0"
    ]
    if model3a_without_lactate != EXPECTED_MODEL3A_WITHOUT_LACTATE:
        raise RuntimeError(
            "Model 3A covariate mismatch after removing lactate: "
            f"{model3a_without_lactate}"
        )

    main_numeric = pd.DataFrame(index=df.index)
    for col in model3a_without_lactate:
        main_numeric[col] = pd.to_numeric(df[col], errors="coerce")

    observed = df.loc[df["lactate_preT0_raw"].notna()].copy()
    observed["pattern_low65_1"] = (observed[EXPOSURE] == 1).astype(float)
    observed["pattern_low65_2"] = (observed[EXPOSURE] == 2).astype(float)
    observed[MODIFIER] = (observed["lactate_preT0_raw"] >= 2.0).astype(float)
    observed[INTERACTION_TERMS[0]] = observed["pattern_low65_1"] * observed[MODIFIER]
    observed[INTERACTION_TERMS[1]] = observed["pattern_low65_2"] * observed[MODIFIER]

    design = observed[MODEL_TERMS].apply(pd.to_numeric, errors="coerce")
    covariate_rows: list[dict[str, Any]] = []
    zero_variance_dropped: list[str] = []
    redundant_missing_indicators_collapsed: list[str] = []
    for col in model3a_without_lactate:
        full_values = main_numeric[col]
        median = float(full_values.median())
        if not np.isfinite(median):
            raise RuntimeError(f"No finite primary-cohort median for {col}")
        sample_values = pd.to_numeric(observed[col], errors="coerce")
        design[col] = sample_values.fillna(median)
        indicator = f"{col}_missing"
        full_missing_n = int(full_values.isna().sum())
        sample_missing_n = int(sample_values.isna().sum())
        indicator_status = "not required"
        if full_missing_n > 0:
            design[indicator] = sample_values.isna().astype(float)
            if design[indicator].nunique(dropna=False) <= 1:
                design = design.drop(columns=[indicator])
                zero_variance_dropped.append(indicator)
                indicator_status = "dropped: zero variance in observed-lactate sample"
            else:
                indicator_status = "included"
        covariate_rows.append(
            {
                "covariate": col,
                "primary_cohort_missing_n": full_missing_n,
                "observed_lactate_sample_missing_n": sample_missing_n,
                "primary_cohort_median_used": median,
                "missing_indicator": indicator_status,
            }
        )

    y = pd.to_numeric(observed[OUTCOME], errors="coerce")
    if y.isna().any() or design[MODEL_TERMS].isna().any().any():
        raise RuntimeError("Outcome or protected model terms contain missing values")
    if design.isna().any().any():
        missing_cols = design.columns[design.isna().any()].tolist()
        raise RuntimeError(f"Missing values remain after fixed-median processing: {missing_cols}")

    protected_zero_variance = [
        col for col in MODEL_TERMS if design[col].nunique(dropna=False) <= 1
    ]
    if protected_zero_variance:
        raise RuntimeError(f"Protected term has zero variance: {protected_zero_variance}")

    # Two covariate-specific indicators can be exactly identical (the two pre-T0 MAP
    # variables are absent in the same patients). Keeping both creates a rank-deficient
    # parameterization even though the fitted linear-predictor space is unchanged.
    # Collapse only exact duplicate missingness indicators, never protected terms or
    # substantive covariates, and report the reparameterization explicitly.
    indicator_columns = [col for col in design.columns if col.endswith("_missing")]
    for left_index, left in enumerate(indicator_columns):
        if left not in design.columns:
            continue
        for right in indicator_columns[left_index + 1 :]:
            if right not in design.columns:
                continue
            if np.array_equal(design[left].to_numpy(), design[right].to_numpy()):
                design = design.drop(columns=[right])
                redundant_missing_indicators_collapsed.append(f"{right} -> {left}")
                covariate = right[: -len("_missing")]
                for row in covariate_rows:
                    if row["covariate"] == covariate:
                        row["missing_indicator"] = (
                            f"collapsed with {left}: exact duplicate pattern"
                        )

    design = sm.add_constant(design, has_constant="add")
    rank = int(np.linalg.matrix_rank(design.to_numpy(dtype=float)))
    if rank != design.shape[1]:
        duplicate_pairs: list[str] = []
        for left_index, left in enumerate(design.columns):
            for right in design.columns[left_index + 1 :]:
                if np.array_equal(
                    design[left].to_numpy(), design[right].to_numpy()
                ):
                    duplicate_pairs.append(f"{left} == {right}")
        raise np.linalg.LinAlgError(
            f"Rank-deficient design: rank={rank}, columns={design.shape[1]}, "
            f"exact_duplicate_columns={duplicate_pairs}"
        )
    return (
        observed,
        y.astype(int),
        design,
        pd.DataFrame(covariate_rows),
        zero_variance_dropped,
        redundant_missing_indicators_collapsed,
    )


def fit_interaction_model(
    y: pd.Series, design: pd.DataFrame
) -> tuple[Any, list[str], dict[str, Any]]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        warnings.simplefilter("always", PerfectSeparationWarning)
        warnings.simplefilter("always", RuntimeWarning)
        model = sm.GLM(y, design, family=sm.families.Binomial()).fit(
            maxiter=200, disp=0
        )
    warning_messages = sorted({str(item.message) for item in caught})
    if warning_messages:
        raise RuntimeError("Model warnings: " + "; ".join(warning_messages))
    if not bool(getattr(model, "converged", False)):
        raise RuntimeError("Binomial GLM did not converge")
    if not (
        np.isfinite(model.params.to_numpy(dtype=float)).all()
        and np.isfinite(model.bse.to_numpy(dtype=float)).all()
        and np.isfinite(model.cov_params().to_numpy(dtype=float)).all()
    ):
        raise RuntimeError("Non-finite coefficient, standard error, or covariance detected")

    # Independent likelihood/optimizer cross-check. This does not replace the GLM
    # estimates used for S6; it verifies that an equivalent Logit fit reaches the same
    # coefficient solution on the final full-rank design.
    with warnings.catch_warnings(record=True) as check_caught:
        warnings.simplefilter("always", ConvergenceWarning)
        warnings.simplefilter("always", PerfectSeparationWarning)
        warnings.simplefilter("always", RuntimeWarning)
        logit_check = sm.Logit(y, design).fit(maxiter=200, disp=0)
    check_warnings = sorted({str(item.message) for item in check_caught})
    if check_warnings or not bool(logit_check.mle_retvals.get("converged", False)):
        raise RuntimeError(
            "Independent Logit verification failed: "
            + ("; ".join(check_warnings) if check_warnings else "not converged")
        )
    max_check_difference = float((model.params - logit_check.params).abs().max())

    diagnostics = {
        "converged": bool(model.converged),
        "iterations": int(model.fit_history.get("iteration", -1)),
        "N": int(model.nobs),
        "events": int(y.sum()),
        "design_columns": int(design.shape[1]),
        "design_rank": int(np.linalg.matrix_rank(design.to_numpy(dtype=float))),
        "residual_df": float(model.df_resid),
        "covariance_type": str(model.cov_type),
        "max_absolute_coefficient": float(model.params.abs().max()),
        "max_standard_error": float(model.bse.max()),
        "raw_design_condition_number": float(
            np.linalg.cond(design.to_numpy(dtype=float))
        ),
        "independent_Logit_converged": bool(
            logit_check.mle_retvals.get("converged", False)
        ),
        "GLM_vs_Logit_max_abs_coefficient_difference": max_check_difference,
        "deviance": float(model.deviance),
        "null_deviance": float(model.null_deviance),
        "warnings": "none",
    }
    return model, warning_messages, diagnostics


def contrast_result(
    model: Any,
    design_columns: list[str],
    coefficients: dict[str, float],
) -> dict[str, float]:
    vector = pd.Series(0.0, index=design_columns)
    for term, weight in coefficients.items():
        vector.loc[term] = weight
    beta = float(vector.to_numpy() @ model.params.reindex(design_columns).to_numpy())
    covariance = model.cov_params().reindex(index=design_columns, columns=design_columns)
    variance = float(vector.to_numpy() @ covariance.to_numpy() @ vector.to_numpy())
    if not np.isfinite(variance) or variance <= 0:
        raise RuntimeError(f"Invalid contrast variance: {variance}")
    standard_error = math.sqrt(variance)
    z_value = beta / standard_error
    p_value = float(2.0 * stats.norm.sf(abs(z_value)))
    critical = float(stats.norm.ppf(0.975))
    return {
        "adjusted_OR": float(math.exp(beta)),
        "CI_lower": float(math.exp(beta - critical * standard_error)),
        "CI_upper": float(math.exp(beta + critical * standard_error)),
        "p_value": p_value,
        "log_OR": beta,
        "standard_error": standard_error,
    }


def global_interaction_test(model: Any, design_columns: list[str]) -> dict[str, float]:
    restriction = np.zeros((2, len(design_columns)), dtype=float)
    for row, term in enumerate(INTERACTION_TERMS):
        restriction[row, design_columns.index(term)] = 1.0
    params = model.params.reindex(design_columns).to_numpy(dtype=float)
    covariance = model.cov_params().reindex(
        index=design_columns, columns=design_columns
    ).to_numpy(dtype=float)
    estimate = restriction @ params
    restriction_covariance = restriction @ covariance @ restriction.T
    if np.linalg.matrix_rank(restriction_covariance) != 2:
        raise np.linalg.LinAlgError("Interaction restriction covariance is singular")
    statistic = float(
        estimate.T @ np.linalg.solve(restriction_covariance, estimate)
    )
    return {
        "wald_chi_square": statistic,
        "df": 2.0,
        "p_value": float(stats.chi2.sf(statistic, df=2)),
    }


def corrected_results(
    observed: pd.DataFrame, model: Any, global_test: dict[str, float]
) -> pd.DataFrame:
    specs = [
        (
            "Observed pre-T0 lactate <2 mmol/L",
            "lt2",
            "Transient MAP <65 mmHg vs No MAP <65 mmHg",
            {"pattern_low65_1": 1.0},
        ),
        (
            "Observed pre-T0 lactate <2 mmol/L",
            "lt2",
            "Recurrent MAP <65 mmHg vs No MAP <65 mmHg",
            {"pattern_low65_2": 1.0},
        ),
        (
            "Observed pre-T0 lactate >=2 mmol/L",
            "ge2",
            "Transient MAP <65 mmHg vs No MAP <65 mmHg",
            {"pattern_low65_1": 1.0, INTERACTION_TERMS[0]: 1.0},
        ),
        (
            "Observed pre-T0 lactate >=2 mmol/L",
            "ge2",
            "Recurrent MAP <65 mmHg vs No MAP <65 mmHg",
            {"pattern_low65_2": 1.0, INTERACTION_TERMS[1]: 1.0},
        ),
    ]
    rows = []
    columns = list(model.params.index)
    for subgroup, status, contrast, coefficients in specs:
        sub = observed.loc[observed["lactate_status"] == status]
        estimate = contrast_result(model, columns, coefficients)
        rows.append(
            {
                "subgroup": subgroup.replace(">=", "≥"),
                "contrast": contrast,
                "N": int(len(sub)),
                "events": int(sub[OUTCOME].sum()),
                "adjusted_OR": estimate["adjusted_OR"],
                "CI_lower": estimate["CI_lower"],
                "CI_upper": estimate["CI_upper"],
                "p_value": estimate["p_value"],
                "global_interaction_p": global_test["p_value"],
            }
        )
    return pd.DataFrame(rows)


def format_results_for_audit(results: pd.DataFrame) -> pd.DataFrame:
    out = results.copy()
    out["adjusted OR (95% CI)"] = out.apply(
        lambda r: f"{r['adjusted_OR']:.2f} ({r['CI_lower']:.2f}-{r['CI_upper']:.2f})",
        axis=1,
    )
    out["P value"] = out["p_value"].map(p_display)
    out["global P for interaction"] = out["global_interaction_p"].map(p_display)
    return out[
        [
            "subgroup",
            "contrast",
            "N",
            "events",
            "adjusted OR (95% CI)",
            "P value",
            "global P for interaction",
        ]
    ]


def legacy_result_inventory() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    strict = pd.read_csv(OLD_S6_CSV)
    strict = strict.loc[
        strict["analysis"].astype(str).str.startswith("Baseline lactate >=2 mmol/L")
    ]
    for _, row in strict.iterrows():
        rows.append(
            {
                "generation": "strict-SOFA Task 7",
                "source": str(OLD_S6_CSV.relative_to(ROOT)),
                "legacy_label": row["analysis"],
                "contrast": row["contrast"],
                "N": int(row["N"]),
                "events": int(row["events"]),
                "OR_95CI": f"{float(row['adjusted_OR']):.2f} ({row['95% CI']})",
                "P_value": row["p_value"],
            }
        )

    rescue_file = (
        ROOT
        / "SCI_Workflow-V2"
        / "SCI_Workflow"
        / "results"
        / "rescue_subgroup_analyses.csv"
    )
    original = pd.read_csv(rescue_file)
    original = original.loc[
        original["subgroup"].astype(str).eq("Baseline lactate >=2 mmol/L")
    ]
    for _, row in original.iterrows():
        rows.append(
            {
                "generation": "earlier rescue analysis",
                "source": str(rescue_file.relative_to(ROOT)),
                "legacy_label": f"{row['subgroup']}: {int(row['level'])}",
                "contrast": row["contrast"],
                "N": int(row["n"]),
                "events": int(row["events"]),
                "OR_95CI": (
                    f"{float(row['estimate']):.2f} "
                    f"({float(row['ci_lower']):.2f}-{float(row['ci_upper']):.2f})"
                ),
                "P_value": row["p_value_display"],
            }
        )
    return pd.DataFrame(rows)


def impact_inventory() -> pd.DataFrame:
    items = [
        (
            "active code",
            "revision_bmc_nephrology/task7_strict_SOFA_remaining_refresh_20260709_2125/task7_reproducible_script.py",
            "lines 595-642 contain the faulty split and separate models",
        ),
        (
            "active machine-readable S6",
            "revision_bmc_nephrology/task7_strict_SOFA_remaining_refresh_20260709_2125/revised_supp_table_s6_subgroup_restriction_strict_SOFA.csv",
            "lactate rows 12-15 require replacement in the formal S6 lineage",
        ),
        (
            "active rendered-text source",
            "revision_bmc_nephrology/task7_strict_SOFA_remaining_refresh_20260709_2125/revised_supp_table_s6_subgroup_restriction_strict_SOFA.md",
            "lactate rows 15-18 repeat the old strict-SOFA results",
        ),
        (
            "active key-results source",
            "revision_bmc_nephrology/task7_strict_SOFA_remaining_refresh_20260709_2125/task7_key_results_summary.csv",
            "rows 34-37 repeat the old strict-SOFA results",
        ),
        (
            "canonical-source control",
            "revision_bmc_nephrology/task11_final_lockfile_correction_and_revision_baseline_20260715_193919/canonical_revision_source_manifest.csv",
            "line 12 pins the old S6 CSV hash; retain history and register Task 12 as a new source",
        ),
        (
            "canonical-source code",
            "revision_bmc_nephrology/task11_final_lockfile_correction_and_revision_baseline_20260715_193919/task11_reproducible_script.py",
            "lines 415-438 designate Task 7 S6 as canonical",
        ),
        (
            "historical manifest",
            "revision_bmc_nephrology/task8_final_results_lockfile_20260709_2143/final_results_file_manifest.csv",
            "line 7 points to the old S6 source",
        ),
        (
            "historical manifest/crosswalk",
            "revision_bmc_nephrology/task9_audit_existing_S1_S3_20260709_2155/final_results_file_manifest_with_S1_S3.csv",
            "line 7 points to the old S6 source; do not rewrite historical hashes",
        ),
        (
            "historical crosswalk",
            "revision_bmc_nephrology/task9_audit_existing_S1_S3_20260709_2155/table_numbering_crosswalk_with_S1_S3.csv",
            "S6 entry points to the old source; preserve as historical metadata",
        ),
        (
            "historical code",
            "SCI_Workflow-V2/SCI_Workflow/scripts/run_rescue_go_no_go_analysis.py",
            "lines 880-908 contain the same NaN-to-0 split",
        ),
        (
            "historical machine-readable results",
            "SCI_Workflow-V2/SCI_Workflow/results/rescue_subgroup_analyses.csv",
            "rows 6-9 contain the earlier old-label estimates",
        ),
        (
            "supplement builder",
            "outputs/build_bmc_supplement.py",
            "lines 395-428 filter/map the exact old label; future rebuild logic must accept the new observed-lactate labels",
        ),
        (
            "table builder",
            "submission_bmc_nephrology/02_tables_figures/build_bmc_tables.mjs",
            "lines 543-569 filter the exact old label; future rebuild logic must accept the new observed-lactate labels",
        ),
        (
            "spreadsheet copy",
            "04_BMC_Nephrology/03_supplementary_tables/supplementary_tables.xlsx",
            "S6 rows 14-17 contain the earlier old results",
        ),
        (
            "spreadsheet copy",
            "submission_bmc_nephrology/04_supplement/supplementary_tables.xlsx",
            "S6 rows 14-17 contain the earlier old results",
        ),
        (
            "current-revision DOCX copy",
            "2026.7.15.BMC大修/02-supplementary-information_revised.docx",
            "Table 6 rows 12-15 require manual synchronization if retained",
        ),
        (
            "current-revision DOCX copy",
            "2026.7.16.BMC大修/02-supplementary-information_revised2026.07.16.docx",
            "Table 6 rows 12-15 require manual synchronization; file was read-only inspected while open in Word",
        ),
        (
            "historical DOCX copy",
            "04_BMC_Nephrology/03_supplementary_information/02-supplementary-information.docx",
            "Table 6 rows 12-15 contain old results; preserve as history unless intentionally repackaged",
        ),
        (
            "historical DOCX copy",
            "04_BMC_Nephrology/03_supplementary_information/02-supplementary-information_BMC_draft_for_author_check.docx",
            "Table 6 rows 12-15 contain old results; preserve as history unless intentionally repackaged",
        ),
        (
            "historical DOCX copy",
            "04_BMC_Nephrology/03_supplementary_information/02-supplementary-information_BMC_final.docx",
            "Table 6 rows 12-15 contain old results; preserve as history unless intentionally repackaged",
        ),
        (
            "historical DOCX copy",
            "04_BMC_Nephrology/2026.06.17-BMC投稿包/03-supplementary.docx",
            "Table 6 rows 12-15 contain old results; preserve as history unless intentionally repackaged",
        ),
        (
            "historical DOCX copy",
            "04_BMC_Nephrology/2026.06.17-BMC投稿包/03-supplementary.methods_patch.docx",
            "Table 6 rows 12-15 contain old results; preserve as history unless intentionally repackaged",
        ),
        (
            "historical DOCX copy",
            "04_BMC_Nephrology/2026.06.18-BMC投稿包/03-supplementary.docx",
            "Table 6 rows 12-15 contain old results; preserve as history unless intentionally repackaged",
        ),
        (
            "Figure 4 checked source",
            "revision_bmc_nephrology/task7_strict_SOFA_remaining_refresh_20260709_2125/revised_figure4_source_data_strict_SOFA.csv",
            "no lactate subgroup row; no change",
        ),
        (
            "Figure 4 locked source",
            "revision_bmc_nephrology/task10_figure_refresh_strict_SOFA_20260709_2212/revised_figure4_source_data_locked.csv",
            "no lactate subgroup row; no change",
        ),
    ]
    return pd.DataFrame(items, columns=["category", "path", "finding_or_action"])


def write_corrected_csv(results: pd.DataFrame) -> None:
    results.to_csv(
        OUTDIR / "table_s6_lactate_corrected.csv",
        index=False,
        encoding="utf-8",
        float_format="%.12g",
    )


def write_replacement_text(results: pd.DataFrame) -> None:
    lines = []
    for _, row in results.iterrows():
        lines.append(
            "\t".join(
                [
                    str(row["subgroup"]),
                    str(row["contrast"]),
                    f"N={int(row['N'])}",
                    f"events={int(row['events'])}",
                    (
                        f"adjusted OR {row['adjusted_OR']:.2f} "
                        f"(95% CI {row['CI_lower']:.2f}-{row['CI_upper']:.2f})"
                    ),
                    f"P={p_display(float(row['p_value']))}",
                ]
            )
        )
    lines.extend(
        [
            "",
            (
                "Global 2-df Wald P for interaction="
                f"{p_display(float(results['global_interaction_p'].iloc[0]))}"
            ),
        ]
    )
    (OUTDIR / "table_s6_lactate_replacement.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def write_footnote(observed_n: int, missing_n: int) -> None:
    footnote = (
        f"Pre-T0 lactate subgroup analyses were restricted to {observed_n:,} patients "
        "with an observed lactate value, defined as the last non-missing measurement "
        "during [T0−24 h, T0); "
        f"{missing_n:,} patients with missing lactate were not assigned to a lactate "
        "subgroup. Subgroup-specific odds ratios and 95% confidence intervals were "
        "derived from a pooled multivariable logistic model containing the three-level "
        "hypotension pattern, lactate subgroup, their interaction, and all Model 3A "
        "covariates except lactate and its missingness indicator. Other incomplete "
        "covariates were handled using the primary-cohort median-imputation plus "
        "covariate-specific missingness-indicator strategy. The interaction P value was "
        "obtained from a global 2-degree-of-freedom Wald test. These analyses were "
        "exploratory, and no adjustment for multiple comparisons was applied."
    )
    (OUTDIR / "table_s6_lactate_footnote.txt").write_text(
        footnote + "\n", encoding="utf-8"
    )


def write_audit(
    run_time: str,
    df: pd.DataFrame,
    gates: pd.DataFrame,
    qc: pd.DataFrame,
    qc_checks: pd.DataFrame,
    legacy: dict[str, int],
    covariates: pd.DataFrame,
    zero_variance_dropped: list[str],
    redundant_missing_indicators_collapsed: list[str],
    model: Any,
    diagnostics: dict[str, Any],
    global_test: dict[str, float],
    results: pd.DataFrame,
) -> None:
    interaction_internal = pd.DataFrame(
        [
            {
                "interaction_coefficient": term,
                "log_OR": float(model.params[term]),
                "SE": float(model.bse[term]),
                "1-df_P_value_internal_QC": float(model.pvalues[term]),
            }
            for term in INTERACTION_TERMS
        ]
    )
    diag_table = pd.DataFrame(
        [{"diagnostic": key, "value": value} for key, value in diagnostics.items()]
    )
    old_results = legacy_result_inventory()
    affected_files = impact_inventory()
    figure4_source = inspect.getsource(task7.build_figure4_source)
    figure4_affected = "lactate" in figure4_source.lower()
    old_below2_n = int((df["lactate_status"] == "lt2").sum())
    old_below2_events = int(
        df.loc[df["lactate_status"] == "lt2", OUTCOME].sum()
    )
    missing_n = int((df["lactate_status"] == "missing").sum())
    missing_events = int(
        df.loc[df["lactate_status"] == "missing", OUTCOME].sum()
    )
    lines = [
        "# Audit of the pre-T0 lactate subgroup analysis",
        "",
        f"Run timestamp: {run_time}",
        f"Correction script SHA-256: `{sha256(SCRIPT_FILE)}`",
        "",
        "## Executive finding",
        "",
        "The old 992/1042 split was **not** created by first materializing a "
        "median-imputed lactate variable. The analysis dataframe still contained 267 "
        "missing raw lactate values. The root cause was the boolean expression "
        "`(lactate_pre_t0 >= 2).astype(float)`: pandas evaluates `NaN >= 2` as "
        "`False`, after which the cast encodes it as 0. Consequently, all 267 missing "
        "values were silently assigned to the old level 0 label.",
        "",
        (
            f"Mechanistic reconciliation: observed <2 group {old_below2_n} patients/"
            f"{old_below2_events} events + missing group {missing_n} patients/"
            f"{missing_events} events = legacy group 0 {legacy['group0_N']} patients/"
            f"{legacy['group0_events']} events. The observed >=2 group remained "
            f"{legacy['group1_N']} patients/{legacy['group1_events']} events."
        ),
        "",
        "A second issue was that the historical code fitted separate stratum-specific "
        "models rather than one pooled interaction model. This correction uses one "
        "pooled model and a global 2-df Wald interaction test.",
        "",
        "## Variable lineage and preprocessing order",
        "",
        f"- Final 6-hour landmark source: `{rescue.TASK4_CONTEXT}`.",
        "- Exposure source: `map_long_pre1h_post6h.csv`, rebuilt as the hourly "
        "three-level `pattern_low65_hourly` variable by the existing rescue code.",
        "- Raw lactate source field: `mimiciv_derived.bg.lactate`, queried by "
        f"`{EXTRACTION_SCRIPT}` (source query at lines 239-247 in the audited version).",
        "- Extraction rule: last non-missing lactate with "
        "`charttime < T0` and `charttime >= T0 - 24 h` (lines 584-593). The upper "
        "bound is exclusive, so no post-T0 lactate is eligible.",
        "- No unit conversion or rounding is applied before subgroup classification. "
        "The threshold is applied to the stored numeric precision; exactly 2.0 mmol/L "
        "is assigned to the >=2 group.",
        "- The explicit audit variable `lactate_preT0_raw` is a numeric copy of the "
        "unimputed `lactate_pre_t0` source column. Missing values remain missing until "
        "the observed-lactate sample is selected.",
        "- Strict pre-T0 SOFA is replaced by the existing Task 7 helper using the last "
        "`SOFA_24hours` record with `endtime <= T0`; selected endtimes after T0 = 0.",
        "",
        "## Historical implementation and old-result mechanism",
        "",
        f"- Historical code: `{TASK7_SCRIPT}` lines 595-642; the faulty comparison is "
        "line 635 and separate per-level fits occur at lines 636-640.",
        f"- Historical table source: `{OLD_S6_CSV}`.",
        f"- Legacy reproduction: {legacy}.",
        "- The primary-model design helper does perform median imputation inside the "
        "design matrix, but that occurred after the faulty subgroup assignment and did "
        "not create a separate imputed lactate subgroup variable.",
        "",
        "Repository search also recovered the following old OR/CI/P rows:",
        "",
        markdown_table(old_results),
        "",
        "## Required hard assertions (evaluated before model fitting)",
        "",
        markdown_table(gates),
        "",
        "## Lactate-state and exposure QC",
        "",
        markdown_table(qc),
        "",
        markdown_table(qc_checks),
        "",
        "The missing-lactate row is internal QC only and is not a clinical subgroup.",
        "",
        "## Corrected model specification",
        "",
        "`day_28_mortality ~ pattern_low65_hourly + observed_lactate_group + "
        "pattern_low65_hourly × observed_lactate_group + Model 3A covariates "
        "excluding continuous lactate and the lactate missingness indicator`",
        "",
        "- Estimator: statsmodels binomial GLM with logit link, identical to the "
        "existing S6 logistic implementation.",
        "- Covariance: conventional model-based/nonrobust covariance; no robust SE, "
        "Firth correction, or estimator substitution.",
        "- Contrast CIs and P values: Wald normal approximation from the fitted "
        "coefficient covariance matrix.",
        "- Overall interaction: simultaneous 2-df Wald chi-square test of both "
        "exposure-by-lactate interaction coefficients.",
        "- Other missing covariates: fixed medians calculated once in the full "
        "N=2,034 strict-SOFA primary cohort, plus covariate-specific missingness "
        "indicators. Medians are not recalculated by lactate subgroup.",
        "",
        "## Covariate handling",
        "",
        markdown_table(covariates),
        "",
        "Zero-variance missingness indicators dropped in the observed-lactate sample: "
        + (", ".join(zero_variance_dropped) if zero_variance_dropped else "none"),
        "",
        "Exact duplicate missingness indicators collapsed to restore an identifiable "
        "but mathematically equivalent design basis: "
        + (
            ", ".join(redundant_missing_indicators_collapsed)
            if redundant_missing_indicators_collapsed
            else "none"
        ),
        "The initial uncollapsed design was rank-deficient by one column because "
        "`baseline_map_last_missing` and `baseline_min_map_pre1h_missing` were "
        "identical for every observed-lactate patient. The runner stopped at that "
        "gate, diagnosed the exact duplication, and then used one shared basis column; "
        "no substantive Model 3A covariate or protected exposure/modifier term was "
        "removed, and the model linear-predictor space was unchanged.",
        "",
        "## Model diagnostics",
        "",
        markdown_table(diag_table),
        "",
        "All six lactate-by-exposure cells passed the existing project sparsity gate "
        "(n≥10, events≥5, and non-events≥5). The final reparameterized design was full "
        "rank, and no convergence, separation, or non-finite covariance warning was "
        "detected.",
        "",
        "Internal 1-df interaction-coefficient checks (not for formal S6 reporting):",
        "",
        markdown_table(interaction_internal),
        "",
        (
            f"Global interaction test: Wald chi-square={global_test['wald_chi_square']:.6f}, "
            f"df=2, P={global_test['p_value']:.12g}."
        ),
        "",
        "## Corrected S6 lactate rows",
        "",
        markdown_table(format_results_for_audit(results)),
        "",
        "## Repository-wide affected-file inventory",
        "",
        "The search covered first-party text/code, all 239 DOCX files, and all 8 XLSX "
        "files. Isolated numeric matches without the lactate label/context were "
        "excluded.",
        "",
        markdown_table(affected_files),
        "",
        "Two historical provenance snapshots (`S5_numeric_provenance_hits.csv` and "
        "`outputs/s5_provenance_hits.json`) merely record old search hits; they are not "
        "active S6 sources and were not modified.",
        "",
        "## Figure 4 and other outputs",
        "",
        (
            "Figure 4 is affected by the corrected lactate subgroup analysis."
            if figure4_affected
            else "Figure 4 is not affected by the corrected lactate subgroup analysis."
        ),
        "The audited Figure 4 source builder selects the primary, alternative-threshold, "
        "complete-case/MICE, and three S6 restriction rows; it does not select the "
        "lactate subgroup rows. No final figure file was regenerated or modified.",
        "",
        "No patient-level data are written by this correction script.",
    ]
    (OUTDIR / "audit_lactate_subgroup.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def write_change_summary() -> None:
    rows = [
        {
            "file": "run_lactate_subgroup_correction.py",
            "change": "New reproducible, hard-gated correction entrypoint.",
            "old_logic": "NaN comparison assigned missing lactate to level 0; separate stratum models.",
            "new_logic": "Observed raw lactate only; pooled interaction model; fixed primary-cohort medians.",
            "main_analysis": "No",
            "main_manuscript_values": "No",
            "Supplementary_Table_S6": "Yes: four lactate rows and footnote only",
            "Figure_4": "No",
            "other_supplement": "No numerical change",
        },
        {
            "file": "audit_lactate_subgroup.md",
            "change": "New aggregate audit, QC assertions, lineage, and model diagnostics.",
            "old_logic": "No dedicated lactate error audit.",
            "new_logic": "Documents the exact missing-value mechanism and corrected model.",
            "main_analysis": "No",
            "main_manuscript_values": "No",
            "Supplementary_Table_S6": "Supports manual correction",
            "Figure_4": "Documents no impact",
            "other_supplement": "Cross-file audit only",
        },
        {
            "file": "table_s6_lactate_corrected.csv",
            "change": "New machine-readable four-row corrected result table.",
            "old_logic": "992/1042 strata included missing lactate in level 0 and used separate models.",
            "new_logic": "725/1042 observed-lactate strata from one pooled interaction model.",
            "main_analysis": "No",
            "main_manuscript_values": "No",
            "Supplementary_Table_S6": "Replace lactate rows",
            "Figure_4": "No",
            "other_supplement": "Only duplicated S6 text/locks require sync",
        },
        {
            "file": "table_s6_lactate_replacement.txt",
            "change": "New paste-ready English S6 rows.",
            "old_logic": "Baseline lactate >=2 mmol/L: 0/1 labels.",
            "new_logic": "Observed pre-T0 lactate <2 and ≥2 mmol/L labels.",
            "main_analysis": "No",
            "main_manuscript_values": "No",
            "Supplementary_Table_S6": "Replace lactate rows",
            "Figure_4": "No",
            "other_supplement": "Update duplicated S6 text if present",
        },
        {
            "file": "table_s6_lactate_footnote.txt",
            "change": "New formal English footnote with actual observed/missing N.",
            "old_logic": "Did not exclude missing lactate or report pooled interaction test.",
            "new_logic": "Observed-only definition, pooled model, fixed imputation strategy, global 2-df test.",
            "main_analysis": "No",
            "main_manuscript_values": "No",
            "Supplementary_Table_S6": "Replace/add footnote",
            "Figure_4": "No",
            "other_supplement": "No unless the S6 footnote is duplicated",
        },
        {
            "file": "changed_files_and_diff_summary.md",
            "change": "New scope and downstream synchronization register.",
            "old_logic": "No correction register.",
            "new_logic": "Separates generated files from historical/manual-sync artifacts.",
            "main_analysis": "No",
            "main_manuscript_values": "No",
            "Supplementary_Table_S6": "Supports manual correction",
            "Figure_4": "No",
            "other_supplement": "Inventory only",
        },
    ]
    table = pd.DataFrame(rows)
    manual_sync = [
        "The supplementary DOCX that the author designates as current: replace only the four lactate rows and their footnote. Both `2026.7.15.BMC大修/02-supplementary-information_revised.docx` and `2026.7.16.BMC大修/02-supplementary-information_revised2026.07.16.docx` contain the old rows; no DOCX was edited here.",
        str(OLD_S6_CSV),
        str(TASK7_DIR / "revised_supp_table_s6_subgroup_restriction_strict_SOFA.md"),
        str(TASK7_DIR / "task7_key_results_summary.csv"),
        "`04_BMC_Nephrology/03_supplementary_tables/supplementary_tables.xlsx` and `submission_bmc_nephrology/04_supplement/supplementary_tables.xlsx`, S6 rows 14-17, if those workbook copies remain in the active package.",
        "`outputs/build_bmc_supplement.py` and `submission_bmc_nephrology/02_tables_figures/build_bmc_tables.mjs` before any future automated rebuild; both currently filter the exact old lactate label.",
        "Task11 canonical-source metadata: register the Task12 CSV as a new formal source rather than overwriting the old Task7 CSV, because `canonical_revision_source_manifest.csv` pins the old file hash.",
    ]
    text = "\n".join(
        [
            "# Changed files and diff summary",
            "",
            "## Files created by this correction",
            "",
            markdown_table(table),
            "",
            "## Historical files deliberately not overwritten",
            "",
            "The historical Task 7 script/table and all DOCX/figure files were left untouched. "
            "This preserves the prior run and its pinned manifests while providing a focused "
            "reproducible correction as a new Task12 source.",
            "",
            "## Manual synchronization required",
            "",
            *[f"- {item}" for item in manual_sync],
            "",
            "## Scope conclusion",
            "",
            "- Main cohort N and primary analyses: unchanged.",
            "- Main-manuscript numerical results: unchanged.",
            "- Supplementary Table S6: only the lactate subgroup rows, labels, interaction P value, and footnote change.",
            "- Figure 4: not affected; no redraw required.",
            "- Other supplementary analyses: unchanged except duplicated textual/lock references that must be synchronized manually.",
        ]
    )
    (OUTDIR / "changed_files_and_diff_summary.md").write_text(
        text + "\n", encoding="utf-8"
    )


def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    run_time = datetime.now().isoformat(timespec="seconds")
    df, strict_after_t0, has_real_sofa_endtime = load_final_dataframe()
    gates = hard_gate(df, strict_after_t0, has_real_sofa_endtime)
    if not gates["status"].eq("PASS").all():
        write_failed_audit(gates)
        raise SystemExit("Required hard assertion failed; stopped before model fitting")

    qc = qc_counts(df)
    qc_checks = verify_qc(df, qc)
    if not qc_checks["status"].eq("PASS").all():
        write_failed_audit(pd.concat([gates, qc_checks], ignore_index=True))
        raise SystemExit("QC assertion failed; stopped before model fitting")

    legacy = reproduce_legacy_counts(df)
    expected_legacy = {
        "group0_N": 992,
        "group0_events": 423,
        "group1_N": 1042,
        "group1_events": 703,
        "missing_assigned_group0_N": 267,
    }
    if legacy != expected_legacy:
        write_failed_audit(gates)
        raise SystemExit(f"Legacy counts did not reproduce: {legacy}")

    (
        observed,
        y,
        design,
        covariates,
        zero_variance_dropped,
        redundant_missing_indicators_collapsed,
    ) = prepare_design(df)
    model, _, diagnostics = fit_interaction_model(y, design)

    # Coarse separation/sparsity check: every lactate-by-exposure cell must contain
    # at least one event and one non-event before accepting the standard model.
    for _, row in qc.loc[qc["lactate_status"].str.startswith("Observed")].iterrows():
        for prefix in ["no", "transient", "recurrent"]:
            n = int(row[f"{prefix}_N"])
            events = int(row[f"{prefix}_events"])
            non_events = n - events
            if n < 10 or events < 5 or non_events < 5:
                raise RuntimeError(
                    "Sparse/separated lactate-by-exposure cell under the existing "
                    f"project gate (n<10, events<5, or non-events<5): "
                    f"{row['lactate_status']} {prefix}"
                )

    global_test = global_interaction_test(model, list(design.columns))
    results = corrected_results(observed, model, global_test)

    write_corrected_csv(results)
    write_replacement_text(results)
    write_footnote(
        observed_n=int(df["lactate_preT0_raw"].notna().sum()),
        missing_n=int(df["lactate_preT0_raw"].isna().sum()),
    )
    write_audit(
        run_time,
        df,
        gates,
        qc,
        qc_checks,
        legacy,
        covariates,
        zero_variance_dropped,
        redundant_missing_indicators_collapsed,
        model,
        diagnostics,
        global_test,
        results,
    )
    write_change_summary()

    summary = {
        "run_timestamp": run_time,
        "script_sha256": sha256(SCRIPT_FILE),
        "hard_gates_passed": True,
        "observed_lactate_N": int(len(observed)),
        "observed_lactate_events": int(y.sum()),
        "global_2df_interaction_p": global_test["p_value"],
        "model_converged": bool(model.converged),
        "outputs": [
            "audit_lactate_subgroup.md",
            "table_s6_lactate_corrected.csv",
            "table_s6_lactate_replacement.txt",
            "table_s6_lactate_footnote.txt",
            "changed_files_and_diff_summary.md",
        ],
    }
    print(summary)


if __name__ == "__main__":
    main()
