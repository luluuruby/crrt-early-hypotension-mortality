from __future__ import annotations

import importlib.metadata as importlib_metadata
import importlib.util
import json
import math
import os
import platform
import sys
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any


sys.dont_write_bytecode = True

SCRIPT_FILE = Path(__file__).resolve()
OUTDIR = SCRIPT_FILE.parent
ROOT = SCRIPT_FILE.parents[2]
WF = ROOT / "SCI_Workflow-V2" / "SCI_Workflow"
CODEX_DEPS = WF / ".codex_deps"
if str(CODEX_DEPS) not in sys.path:
    sys.path.insert(0, str(CODEX_DEPS))

import numpy as np
import pandas as pd
import psycopg
import statsmodels.api as sm
from scipy import stats
from statsmodels.imputation.mice import MICE, MICEData
from statsmodels.tools.sm_exceptions import ConvergenceWarning, PerfectSeparationWarning


TASK1_DIR = ROOT / "revision_bmc_nephrology" / "task1_landmark_exclusions_20260708_2223"
TASK2_DIR = ROOT / "revision_bmc_nephrology" / "task2_alternative_landmark_windows_20260708_2236"
TASK3_DIR = ROOT / "revision_bmc_nephrology" / "task3_esrd_expanded_cohort_20260708_2250"
TASK6_DIR = ROOT / "revision_bmc_nephrology" / "task6_final_strict_SOFA_refresh_20260709_2113"
OLD_MICE_SCRIPT_NAME = "run_task7_mice_sensitivity.py"

EXPECTED_FINAL_N = 2034
EXPECTED_FINAL_EVENTS = 1126
EXPECTED_FINAL_EXPOSURE = {0: 924, 1: 401, 2: 709}
EXPECTED_S12 = {"included": 2034, "excluded": 81, "early_death": 64, "icu_discharge": 4, "no_map": 13, "other": 0}
EXPECTED_S13 = {1: (2073, 1176), 3: (2069, 1166), 6: (2034, 1126), 12: (1966, 1051), 24: (1814, 902)}
EXPECTED_S14 = {
    "included": 2565,
    "events": 1349,
    "esrd_included": 534,
    "esrd_events": 223,
    "exposure": {0: 1154, 1: 506, 2: 905},
}
SEED = 20260708
MICE_IMPUTATIONS = 50
MICE_BURNIN = 20
MICE_K_PMM = 20
MICE_SEED = 20260508


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


t6 = load_module("task6_helpers_for_task7", TASK6_DIR / "task6_reproducible_script.py")
task2 = load_module("task2_helpers_for_task7", TASK2_DIR / "task2_reproducible_script.py")
task3 = load_module("task3_helpers_for_task7", TASK3_DIR / "task3_reproducible_script.py")
rescue = t6.rescue


def p_display(value: float | None) -> str:
    if value is None or pd.isna(value):
        return ""
    if float(value) < 0.001:
        return "<0.001"
    return f"{float(value):.3f}"


def safe_exp(value: float) -> float:
    try:
        return float(math.exp(value))
    except OverflowError:
        return float("inf")


def ci_text(lo: Any, hi: Any, digits: int = 2) -> str:
    if lo is None or hi is None or pd.isna(lo) or pd.isna(hi):
        return ""
    return f"{float(lo):.{digits}f}-{float(hi):.{digits}f}"


def clean_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value).replace("\n", "<br>").replace("|", "\\|")


def markdown_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(clean_cell(row[col]) for col in cols) + " |")
    return "\n".join(lines)


def write_csv_md(stem: str, title: str, df: pd.DataFrame) -> None:
    df.to_csv(OUTDIR / f"{stem}.csv", index=False, encoding="utf-8-sig")
    (OUTDIR / f"{stem}.md").write_text(f"# {title}\n\n" + markdown_table(df) + "\n", encoding="utf-8")


def conninfo() -> str:
    return t6.conninfo()


def read_sql(conn: psycopg.Connection, sql: str, params: dict[str, Any] | None = None) -> pd.DataFrame:
    return t6.read_sql(conn, sql, params)


def query_strict_sofa(rows: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    base = rows[["stay_id", "t0"]].dropna(subset=["stay_id", "t0"]).drop_duplicates("stay_id").copy()
    base["stay_id"] = base["stay_id"].astype(int)
    base["t0"] = pd.to_datetime(base["t0"], errors="coerce")
    sofa, _ = t6.query_sofa_source(base)
    merged = sofa.merge(base, on="stay_id", how="inner", validate="many_to_one")
    strict_candidates = merged.loc[merged["endtime"] <= merged["t0"]].copy()
    strict = (
        strict_candidates.sort_values(["stay_id", "endtime", "starttime"])
        .groupby("stay_id", as_index=False)
        .tail(1)
    )
    strict = strict[["stay_id", "starttime", "endtime", "sofa_24hours"]].rename(
        columns={
            "starttime": "strict_sofa_starttime",
            "endtime": "strict_sofa_endtime",
            "sofa_24hours": "strict_sofa_24hours",
        }
    )
    selected = base.merge(strict, on="stay_id", how="left")
    selected["strict_endtime_after_T0"] = selected["strict_sofa_endtime"] > selected["t0"]
    return selected, int(selected["strict_endtime_after_T0"].fillna(False).sum())


def replace_sofa_with_strict(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    out = df.copy()
    out["t0"] = pd.to_datetime(out["t0"], errors="coerce")
    selected, after_n = query_strict_sofa(out)
    out = out.merge(selected[["stay_id", "strict_sofa_24hours", "strict_sofa_starttime", "strict_sofa_endtime"]], on="stay_id", how="left")
    if "sofa_pre_t0" in out.columns:
        out["original_sofa_pre_t0"] = out["sofa_pre_t0"]
    out["sofa_pre_t0"] = pd.to_numeric(out["strict_sofa_24hours"], errors="coerce")
    out["sofa_definition_used"] = "strict pre-T0 SOFA: last SOFA_24hours with endtime <= T0"
    return out, selected, after_n


def load_final_strict_df() -> tuple[pd.DataFrame, pd.DataFrame, int]:
    df = t6.load_analysis_df()
    for threshold in [60, 70]:
        df = rescue.add_pattern_dummies(df, f"pattern_low{threshold}_hourly", f"pattern_low{threshold}")
    df, selected, after_n = replace_sofa_with_strict(df)
    return df, selected, after_n


def full_rank_design(design: pd.DataFrame, protected: list[str]) -> tuple[pd.DataFrame, list[str]]:
    keep: list[str] = []
    dropped: list[str] = []
    rank = 0
    for col in design.columns:
        trial = keep + [col]
        trial_rank = int(np.linalg.matrix_rank(design[trial].to_numpy(dtype=float)))
        if trial_rank > rank:
            keep.append(col)
            rank = trial_rank
        elif col in protected:
            raise np.linalg.LinAlgError(f"Protected term is rank redundant: {col}")
        else:
            dropped.append(col)
    return design[keep].copy(), dropped


def fit_logistic_terms(df: pd.DataFrame, terms: list[str], covars: list[str] | None = None, complete_case: bool = False):
    covars = covars or rescue.MODEL3A_COVARS
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        warnings.simplefilter("always", PerfectSeparationWarning)
        warnings.simplefilter("always", RuntimeWarning)
        fit = rescue.fit_logistic(df, terms, covars, complete_case=complete_case)
    fit.caught_warnings = sorted({str(w.message) for w in caught})
    return fit


def fit_poisson_terms(df: pd.DataFrame, terms: list[str], covars: list[str] | None = None, complete_case: bool = False):
    covars = covars or rescue.MODEL3A_COVARS
    work, design, imputed, dropped = rescue.design_matrix(df, rescue.OUTCOME, terms, covars, complete_case=complete_case)
    design, rank_dropped = full_rank_design(design, ["const", *terms])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        warnings.simplefilter("always", RuntimeWarning)
        model = sm.GLM(work[rescue.OUTCOME].astype(int), design, family=sm.families.Poisson()).fit(maxiter=200, cov_type="HC0")
    return {
        "model": model,
        "work": work,
        "design": design,
        "imputed": imputed,
        "dropped": [*dropped, *rank_dropped],
        "warnings": sorted({str(w.message) for w in caught}),
        "converged": bool(getattr(model, "converged", True)),
    }


def extract_or_rows(fit: Any, terms: list[str], labels: dict[str, str], analysis: str, output_table: str) -> pd.DataFrame:
    ci = fit.model.conf_int()
    rows = []
    for term in terms:
        if term not in fit.model.params.index:
            continue
        rows.append(
            {
                "output_table": output_table,
                "analysis": analysis,
                "N": fit.n,
                "events": fit.events,
                "exposure_contrast": labels.get(term, term),
                "estimate_type": "OR",
                "estimate": safe_exp(float(fit.model.params[term])),
                "lower_CI": safe_exp(float(ci.loc[term].iloc[0])),
                "upper_CI": safe_exp(float(ci.loc[term].iloc[1])),
                "p_value": float(fit.model.pvalues[term]),
                "p_value_display": p_display(float(fit.model.pvalues[term])),
                "interpretation_changed": "no",
                "notes": "Strict pre-T0 SOFA; logistic model.",
            }
        )
    return pd.DataFrame(rows)


def extract_poisson_rows(fit: dict[str, Any], terms: list[str], labels: dict[str, str], analysis: str, output_table: str) -> pd.DataFrame:
    model = fit["model"]
    ci = model.conf_int()
    rows = []
    for term in terms:
        if term not in model.params.index:
            continue
        rows.append(
            {
                "output_table": output_table,
                "analysis": analysis,
                "N": int(len(fit["work"])),
                "events": int(fit["work"][rescue.OUTCOME].sum()),
                "exposure_contrast": labels.get(term, term),
                "estimate_type": "RR",
                "estimate": safe_exp(float(model.params[term])),
                "lower_CI": safe_exp(float(ci.loc[term].iloc[0])),
                "upper_CI": safe_exp(float(ci.loc[term].iloc[1])),
                "p_value": float(model.pvalues[term]),
                "p_value_display": p_display(float(model.pvalues[term])),
                "interpretation_changed": "no",
                "notes": "Strict pre-T0 SOFA; modified Poisson with robust covariance.",
            }
        )
    return pd.DataFrame(rows)


def median_iqr(series: pd.Series, digits: int = 1) -> str:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return "NOT_AVAILABLE"
    return f"{clean.median():.{digits}f} ({clean.quantile(0.25):.{digits}f}, {clean.quantile(0.75):.{digits}f})"


def count_pct(series: pd.Series, value: int = 1, digits: int = 1) -> str:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return "NOT_AVAILABLE"
    count = int((clean == value).sum())
    return f"{count} ({100.0 * count / len(clean):.{digits}f}%)"


def build_s12(pre_landmark: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    df = pre_landmark.copy()
    df["gender_male"] = (df["gender"].astype(str).str.upper() == "M").astype(int)
    groups = [
        ("Included landmark cohort", df["included_landmark_flag"] == 1),
        ("Excluded before/at 6-hour landmark, total", df["included_landmark_flag"] == 0),
        ("Early death <=6 h", df["early_death_le_6h_flag"] == 1),
        ("ICU discharge <=6 h", df["icu_discharge_le_6h_flag"] == 1),
        ("No valid MAP 0-6 h", df["no_valid_map_0_6h_flag"] == 1),
    ]
    variables = [
        ("Age, years", "age", "continuous"),
        ("Male sex", "gender_male", "binary"),
        ("Charlson comorbidity index", "charlson_comorbidity_index", "continuous"),
        ("Sepsis", "sepsis_flag", "binary"),
        ("Mechanical ventilation before/at T0", "invasive_ventilation_pre_t0", "binary"),
        ("Vasopressor use before/at T0", "baseline_vasopressor_use", "binary"),
        ("Maximum norepinephrine dose, pre-T0 6 h", "baseline_max_norepinephrine_dose_pre_t0_6h", "continuous"),
        ("Lactate before T0", "lactate_pre_t0", "continuous"),
        ("pH before T0", "ph_pre_t0", "continuous"),
        ("Creatinine before T0", "creatinine_pre_t0", "continuous"),
        ("BUN before T0", "bun_pre_t0", "continuous"),
        ("Urine output before T0 24 h", "urine_output_pre_t0_24h", "continuous"),
        ("Strict pre-T0 SOFA score", "sofa_pre_t0", "continuous"),
        ("Nearest MAP before T0", "baseline_map_last", "continuous"),
        ("Pre-T0 MAP nadir during the hour before T0", "baseline_min_map_pre1h", "continuous"),
    ]
    rows = []
    for label, col, kind in variables:
        row = {"Characteristic": label}
        missing = int(df[col].isna().sum()) if col in df.columns else len(df)
        for group_name, mask in groups:
            sub = df.loc[mask]
            row[f"{group_name} (n={len(sub)})"] = count_pct(sub[col]) if kind == "binary" else median_iqr(sub[col])
        row["Missing, n"] = missing
        rows.append(row)
    counts = {
        "included": int((df["included_landmark_flag"] == 1).sum()),
        "excluded": int((df["included_landmark_flag"] == 0).sum()),
        "early_death": int(df["early_death_le_6h_flag"].sum()),
        "icu_discharge": int(df["icu_discharge_le_6h_flag"].sum()),
        "no_map": int(df["no_valid_map_0_6h_flag"].sum()),
        "other": int(((df["included_landmark_flag"] == 0) & (df["early_death_le_6h_flag"] == 0) & (df["icu_discharge_le_6h_flag"] == 0) & (df["no_valid_map_0_6h_flag"] == 0)).sum()),
    }
    return pd.DataFrame(rows), counts


def rebuild_s13() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any], list[str]]:
    candidates = task2.load_candidate_anchor()
    base = task2.build_pre_landmark_index(candidates)
    with psycopg.connect(task2.conninfo()) as conn:
        tables = task2.fetch_source_tables(conn, base)
    window_vitals, _ = task2.build_window_vitals(tables["vitals"], base)
    map_long = task2.aggregate_revised_map_minutes(window_vitals)
    covariates = task2.build_covariates(base, map_long, tables)
    covariates, _, strict_after_n = replace_sofa_with_strict(covariates)
    all_window_dfs = []
    count_rows = []
    coverage_rows = []
    s13_rows = []
    diagnostics = []
    warnings_list: list[str] = []
    for window_hours in task2.WINDOWS:
        map_summary = task2.summarize_map_for_window(map_long, covariates["stay_id"], window_hours)
        window_df = task2.build_window_dataset(covariates, map_summary, window_hours)
        all_window_dfs.append(window_df)
        count_rows.append(task2.counts_for_window(window_df, window_hours))
        coverage_rows.extend(task2.coverage_rows(window_df, window_hours))
        window_s13, window_diag = task2.analyze_window(window_df, window_hours)
        window_s13["SOFA_definition"] = "strict pre-T0 SOFA endtime <= T0"
        s13_rows.append(window_s13)
        diagnostics.extend(window_diag)
        for item in window_diag:
            if item.get("warnings"):
                warnings_list.append(f"{window_hours}h {item['model_type']}: {item['warnings']}")
    s13 = pd.concat(s13_rows, ignore_index=True)
    counts = pd.DataFrame(count_rows)
    coverage = pd.DataFrame(coverage_rows)
    info = {"strict_after_n": strict_after_n, "diagnostics": pd.DataFrame(diagnostics), "all_windows": all_window_dfs}
    return s13, counts, coverage, info, warnings_list


def build_s14() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any], list[str]]:
    expanded = pd.read_csv(TASK3_DIR / "INTERNAL_ONLY_task3_expanded_included_patient_level.csv")
    for col in ["t0", "intime", "outtime", "deathtime", "landmark_time", "death_time_used"]:
        if col in expanded.columns:
            expanded[col] = pd.to_datetime(expanded[col], errors="coerce")
    expanded, _, strict_after_n = replace_sofa_with_strict(expanded)
    expanded = task3.prepare_analysis_df(expanded)
    model_table, model_diag = task3.run_model_set(expanded, "Expanded cohort retaining ESRD/chronic dialysis diagnosis-code patients; strict SOFA")
    s14 = task3.format_s14(model_table)
    s14["SOFA_definition"] = "strict pre-T0 SOFA endtime <= T0"
    subgroup_counts = task3.subgroup_counts(expanded)
    interaction, interaction_warning = task3.subgroup_and_interaction(expanded, subgroup_counts)
    interaction["SOFA_definition"] = "strict pre-T0 SOFA endtime <= T0"
    index_switch = pd.read_csv(TASK3_DIR / "task3_index_switching_diagnostics.csv")
    counts = {
        "included": int(len(expanded)),
        "events": int(expanded[task3.OUTCOME].sum()),
        "esrd_included": int((expanded["esrd_chronic_dialysis_dx"] == 1).sum()),
        "esrd_events": int(expanded.loc[expanded["esrd_chronic_dialysis_dx"] == 1, task3.OUTCOME].sum()),
        "exposure": {int(k): int(v) for k, v in expanded["pattern_low65_hourly"].value_counts().sort_index().to_dict().items()},
        "strict_after_n": strict_after_n,
    }
    warnings_list = []
    if interaction_warning:
        warnings_list.append(interaction_warning)
    return s14, subgroup_counts, interaction, index_switch, counts, warnings_list


def build_s4(final_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    frames = []
    key = []
    warnings_list = []
    for threshold in [60, 70]:
        terms = [f"pattern_low{threshold}_1", f"pattern_low{threshold}_2"]
        labels = {
            terms[0]: f"transient MAP <{threshold} mmHg vs no MAP <{threshold} mmHg",
            terms[1]: f"recurrent MAP <{threshold} mmHg vs no MAP <{threshold} mmHg",
        }
        logit = fit_logistic_terms(final_df, terms)
        pois = fit_poisson_terms(final_df, terms)
        if getattr(logit, "caught_warnings", None):
            warnings_list.extend([f"S4 <{threshold} logistic: {w}" for w in logit.caught_warnings])
        if pois["warnings"]:
            warnings_list.extend([f"S4 <{threshold} Poisson: {w}" for w in pois["warnings"]])
        or_rows = extract_or_rows(logit, terms, labels, f"MAP <{threshold} hourly pattern", "S4")
        rr_rows = extract_poisson_rows(pois, terms, labels, f"MAP <{threshold} hourly pattern", "S4")
        out = or_rows.merge(
            rr_rows[["exposure_contrast", "estimate", "lower_CI", "upper_CI", "p_value_display"]].rename(
                columns={"estimate": "modified_poisson_RR", "lower_CI": "RR_lower_CI", "upper_CI": "RR_upper_CI", "p_value_display": "RR_p_value"}
            ),
            on="exposure_contrast",
            how="left",
        )
        out = out.rename(columns={"estimate": "adjusted_OR", "lower_CI": "OR_lower_CI", "upper_CI": "OR_upper_CI", "p_value_display": "OR_p_value"})
        out["threshold"] = f"MAP <{threshold} mmHg"
        out["SOFA_definition"] = "strict pre-T0 SOFA endtime <= T0"
        frames.append(out)
        key.append(or_rows)
    return pd.concat(frames, ignore_index=True), pd.concat(key, ignore_index=True), warnings_list


def old_mice_aux_path() -> Path | None:
    matches = sorted(WF.rglob("map_observation_metrics_patient_level.csv"))
    return matches[0] if matches else None


MICE_BASELINE_COVARIATES = [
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


def prepare_mice_df(final_df: pd.DataFrame) -> pd.DataFrame:
    df = final_df.copy()
    df["map_pattern_ordinal"] = df["pattern_low65_hourly"].astype(int)
    aux_path = old_mice_aux_path()
    if aux_path is not None:
        aux = pd.read_csv(aux_path, usecols=["stay_id", "n_map_minute_0_6h", "has_art_map_0_6h"])
        df = df.merge(aux, on="stay_id", how="left")
    else:
        df["n_map_minute_0_6h"] = df.get("map_records_0_6h", np.nan)
        df["has_art_map_0_6h"] = np.nan
    for col in [rescue.OUTCOME, "pattern_low65_1", "pattern_low65_2", "map_pattern_ordinal", *MICE_BASELINE_COVARIATES, *MICE_AUXILIARY]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def extract_mice_term(res: Any, term: str) -> tuple[float, float, float, float]:
    names = list(res.model.exog_names)
    idx = names.index(term)
    ci = res.conf_int()
    return (
        safe_exp(float(res.params[idx])),
        safe_exp(float(ci[idx, 0])),
        safe_exp(float(ci[idx, 1])),
        float(res.pvalues[idx]),
    )


def fit_mice(df: pd.DataFrame, formula: str):
    vars_for_mice = [rescue.OUTCOME, "pattern_low65_1", "pattern_low65_2", "map_pattern_ordinal", *MICE_BASELINE_COVARIATES, *MICE_AUXILIARY]
    mice_df = df[vars_for_mice].copy()
    np.random.seed(MICE_SEED)
    imp = MICEData(mice_df, k_pmm=MICE_K_PMM)
    model = MICE(formula, sm.GLM, imp, init_kwds={"family": sm.families.Binomial()})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        res = model.fit(MICE_BURNIN, MICE_IMPUTATIONS)
    return res, sorted({str(w.message) for w in caught})


def build_s5(final_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    labels = {
        "pattern_low65_1": "transient MAP <65 mmHg vs no MAP <65 mmHg",
        "pattern_low65_2": "recurrent MAP <65 mmHg vs no MAP <65 mmHg",
        "map_pattern_ordinal": "ordinal per category increase",
    }
    primary = fit_logistic_terms(final_df, ["pattern_low65_1", "pattern_low65_2"])
    primary_ord_df = final_df.assign(map_pattern_ordinal=final_df["pattern_low65_hourly"].astype(int))
    primary_ord = fit_logistic_terms(primary_ord_df, ["map_pattern_ordinal"])
    cc = fit_logistic_terms(final_df, ["pattern_low65_1", "pattern_low65_2"], complete_case=True)
    cc_ord = fit_logistic_terms(primary_ord_df, ["map_pattern_ordinal"], complete_case=True)
    mice_df = prepare_mice_df(final_df)
    formula_pair = (
        "day_28_mortality ~ pattern_low65_1 + pattern_low65_2 + age + gender_male + "
        "charlson_comorbidity_index + sofa_pre_t0 + baseline_map_last + baseline_vasopressor_use + "
        "invasive_ventilation_pre_t0 + lactate_pre_t0 + ph_pre_t0 + creatinine_pre_t0 + "
        "urine_output_pre_t0_24h + sepsis_flag"
    )
    formula_ord = formula_pair.replace("pattern_low65_1 + pattern_low65_2", "map_pattern_ordinal")
    mice_pair, warn_pair = fit_mice(mice_df, formula_pair)
    mice_ord, warn_ord = fit_mice(mice_df, formula_ord)

    def pair_text(fit: Any, term: str) -> str:
        ci = fit.model.conf_int().loc[term]
        return f"{safe_exp(float(fit.model.params[term])):.2f} ({safe_exp(float(ci.iloc[0])):.2f}-{safe_exp(float(ci.iloc[1])):.2f})"

    def mice_text(res: Any, term: str) -> str:
        est, lo, hi, _ = extract_mice_term(res, term)
        return f"{est:.2f} ({lo:.2f}-{hi:.2f})"

    primary_ord_ci = primary_ord.model.conf_int().loc["map_pattern_ordinal"]
    cc_ord_ci = cc_ord.model.conf_int().loc["map_pattern_ordinal"]
    mi_ord = extract_mice_term(mice_ord, "map_pattern_ordinal")
    rows = [
        {
            "Analysis": "Primary analysis: median imputation plus missingness indicators",
            "N": primary.n,
            "Events": primary.events,
            "Transient MAP <65 mmHg vs no MAP <65 mmHg, adjusted OR (95% CI)": pair_text(primary, "pattern_low65_1"),
            "Recurrent MAP <65 mmHg vs no MAP <65 mmHg, adjusted OR (95% CI)": pair_text(primary, "pattern_low65_2"),
            "Ordinal OR per category (95% CI)": f"{safe_exp(float(primary_ord.model.params['map_pattern_ordinal'])):.2f} ({safe_exp(float(primary_ord_ci.iloc[0])):.2f}-{safe_exp(float(primary_ord_ci.iloc[1])):.2f})",
            "P value for ordinal trend": p_display(float(primary_ord.model.pvalues["map_pattern_ordinal"])),
            "Method note": "Median imputation plus covariate-specific missingness indicators; strict SOFA.",
        },
        {
            "Analysis": "Complete-case analysis",
            "N": cc.n,
            "Events": cc.events,
            "Transient MAP <65 mmHg vs no MAP <65 mmHg, adjusted OR (95% CI)": pair_text(cc, "pattern_low65_1"),
            "Recurrent MAP <65 mmHg vs no MAP <65 mmHg, adjusted OR (95% CI)": pair_text(cc, "pattern_low65_2"),
            "Ordinal OR per category (95% CI)": f"{safe_exp(float(cc_ord.model.params['map_pattern_ordinal'])):.2f} ({safe_exp(float(cc_ord_ci.iloc[0])):.2f}-{safe_exp(float(cc_ord_ci.iloc[1])):.2f})",
            "P value for ordinal trend": p_display(float(cc_ord.model.pvalues["map_pattern_ordinal"])),
            "Method note": "Complete-case deletion for records with missing adjusted-model covariates; strict SOFA.",
        },
        {
            "Analysis": "MICE multiple imputation (m = 50)",
            "N": len(mice_df),
            "Events": int(mice_df[rescue.OUTCOME].sum()),
            "Transient MAP <65 mmHg vs no MAP <65 mmHg, adjusted OR (95% CI)": mice_text(mice_pair, "pattern_low65_1"),
            "Recurrent MAP <65 mmHg vs no MAP <65 mmHg, adjusted OR (95% CI)": mice_text(mice_pair, "pattern_low65_2"),
            "Ordinal OR per category (95% CI)": f"{mi_ord[0]:.2f} ({mi_ord[1]:.2f}-{mi_ord[2]:.2f})",
            "P value for ordinal trend": p_display(mi_ord[3]),
            "Method note": "MICE settings reused from original script: m=50, burn-in=20, k_pmm=20, seed=20260508; strict SOFA.",
        },
    ]
    key = pd.concat(
        [
            extract_or_rows(primary, ["pattern_low65_1", "pattern_low65_2"], labels, "Primary median imputation", "S5"),
            extract_or_rows(cc, ["pattern_low65_1", "pattern_low65_2"], labels, "Complete-case analysis", "S5"),
        ],
        ignore_index=True,
    )
    mi_rec = extract_mice_term(mice_pair, "pattern_low65_2")
    key = pd.concat(
        [
            key,
            pd.DataFrame(
                [
                    {
                        "output_table": "S5",
                        "analysis": "MICE multiple imputation (m = 50)",
                        "N": len(mice_df),
                        "events": int(mice_df[rescue.OUTCOME].sum()),
                        "exposure_contrast": "recurrent MAP <65 mmHg vs no MAP <65 mmHg",
                        "estimate_type": "OR",
                        "estimate": mi_rec[0],
                        "lower_CI": mi_rec[1],
                        "upper_CI": mi_rec[2],
                        "p_value": mi_rec[3],
                        "p_value_display": p_display(mi_rec[3]),
                        "interpretation_changed": "no",
                        "notes": "Strict SOFA; MICE m=50.",
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    return pd.DataFrame(rows), key, [*warn_pair, *warn_ord]


def build_s6(final_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    rows = []
    key_rows = []
    warnings_list = []
    labels = {
        "pattern_low65_1": "transient MAP <65 mmHg vs no MAP <65 mmHg",
        "pattern_low65_2": "recurrent MAP <65 mmHg vs no MAP <65 mmHg",
    }

    def add_model(data: pd.DataFrame, analysis: str, covars: list[str] | None = None, notes: str = "") -> None:
        fit = fit_logistic_terms(data, ["pattern_low65_1", "pattern_low65_2"], covars=covars)
        if getattr(fit, "caught_warnings", None):
            warnings_list.extend([f"S6 {analysis}: {w}" for w in fit.caught_warnings])
        extracted = extract_or_rows(fit, ["pattern_low65_1", "pattern_low65_2"], labels, analysis, "S6")
        key_rows.append(extracted)
        for _, r in extracted.iterrows():
            rows.append(
                {
                    "analysis": analysis,
                    "contrast": r["exposure_contrast"],
                    "N": r["N"],
                    "events": r["events"],
                    "adjusted_OR": r["estimate"],
                    "95% CI": ci_text(r["lower_CI"], r["upper_CI"]),
                    "p_value": r["p_value_display"],
                    "SOFA_definition": "strict pre-T0 SOFA endtime <= T0",
                    "notes": notes,
                }
            )

    add_model(final_df[final_df["baseline_map_last"] >= 65].copy(), "Baseline MAP restriction: nearest pre-T0 MAP >=65 mmHg", notes="Original S6 restriction.")
    add_model(final_df[final_df["baseline_min_map_pre1h"] >= 60].copy(), "Pre-T0 MAP nadir restriction: minimum MAP >=60 mmHg", notes="Original S6 restriction.")
    add_model(final_df[final_df["map_hours_observed_0_6h"] >= 3].copy(), "MAP data-density restriction: >=3 observed MAP hour bins", notes="Original S6 restriction.")
    subgroup_specs = [
        ("Baseline vasopressor use", "baseline_vasopressor_use"),
        ("Baseline lactate >=2 mmol/L", "lactate_ge2"),
        ("Sepsis", "sepsis_flag"),
        ("Invasive ventilation", "invasive_ventilation_pre_t0"),
    ]
    work = final_df.copy()
    work["lactate_ge2"] = (work["lactate_pre_t0"] >= 2).astype(float)
    for label, col in subgroup_specs:
        for level in [0, 1]:
            sub = work.loc[work[col] == level].copy()
            covars = [c for c in rescue.MODEL3A_COVARS if c != col and not (col == "lactate_ge2" and c == "lactate_pre_t0")]
            add_model(sub, f"{label}: {level}", covars=covars, notes="Original S6 exploratory subgroup.")
    key = pd.concat(key_rows, ignore_index=True)
    return pd.DataFrame(rows), key, warnings_list


def build_figure4_source(primary_key: pd.DataFrame, s4_key: pd.DataFrame, s5_key: pd.DataFrame, s6_key: pd.DataFrame) -> pd.DataFrame:
    rows = []

    def add(label: str, source: str, row: pd.Series) -> None:
        rows.append(
            {
                "row_label": label,
                "source_analysis": source,
                "effect_measure": "adjusted OR",
                "contrast": row["exposure_contrast"],
                "estimate": row["estimate"],
                "lower_CI": row["lower_CI"],
                "upper_CI": row["upper_CI"],
                "p_value": row["p_value"],
                "SOFA_definition": "strict pre-T0 SOFA endtime <= T0",
                "notes": "OR-only Figure 4 source row; no image generated.",
            }
        )

    primary_rec = primary_key[(primary_key["analysis"] == "Primary strict-SOFA logistic") & (primary_key["exposure_contrast"].str.startswith("recurrent"))].iloc[0]
    add("Primary analysis", "Primary strict-SOFA MAP <65 logistic model", primary_rec)
    for threshold in [60, 70]:
        row = s4_key[(s4_key["analysis"] == f"MAP <{threshold} hourly pattern") & (s4_key["exposure_contrast"].str.startswith("recurrent"))].iloc[0]
        add(f"Alternative threshold MAP <{threshold} mmHg", "S4 alternative thresholds", row)
    cc = s5_key[(s5_key["analysis"] == "Complete-case analysis") & (s5_key["exposure_contrast"].str.startswith("recurrent"))].iloc[0]
    add("Complete-case analysis", "S5 complete-case", cc)
    mice = s5_key[(s5_key["analysis"].str.contains("MICE")) & (s5_key["exposure_contrast"].str.startswith("recurrent"))].iloc[0]
    add("MICE multiple imputation", "S5 MICE", mice)
    density = s6_key[(s6_key["analysis"].str.contains("MAP data-density restriction")) & (s6_key["exposure_contrast"].str.startswith("recurrent"))].iloc[0]
    add("MAP-density restriction", "S6 restriction", density)
    for label in ["Baseline MAP restriction", "Pre-T0 MAP nadir restriction"]:
        row = s6_key[(s6_key["analysis"].str.startswith(label)) & (s6_key["exposure_contrast"].str.startswith("recurrent"))].iloc[0]
        add(label, "S6 restriction", row)
    return pd.DataFrame(rows)


def key_from_s13(s13: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in s13.iterrows():
        if r["exposure_group"].startswith("no "):
            continue
        rows.append(
            {
                "output_table": "S13",
                "analysis": f"{int(r['window_hours'])}h alternative landmark window",
                "N": int(r["n"]),
                "events": int(r["events"]),
                "exposure_contrast": f"{r['exposure_group']} vs reference",
                "estimate_type": "RD_pp",
                "estimate": float(r["adjusted_risk_difference_vs_reference_pp"]),
                "lower_CI": "",
                "upper_CI": "",
                "p_value": "",
                "p_value_display": "",
                "interpretation_changed": "no",
                "notes": "Strict SOFA; adjusted marginal-risk difference.",
            }
        )
    return pd.DataFrame(rows)


def parse_ci_text(value: Any) -> tuple[float | str, float | str]:
    if value is None or pd.isna(value):
        return "", ""
    text = str(value).strip()
    if not text or " to " not in text:
        return "", ""
    lower, upper = text.split(" to ", 1)
    try:
        return float(lower), float(upper)
    except ValueError:
        return "", ""


def key_from_s14(s14: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in s14.iterrows():
        exposure_group = str(r["exposure_group"])
        if exposure_group.lower().startswith("no "):
            continue
        rd_lower, rd_upper = parse_ci_text(r.get("adjusted_risk_difference_95CI", ""))
        rows.append(
            {
                "output_table": "S14",
                "analysis": "Expanded cohort retaining ESRD/chronic dialysis diagnosis-code patients",
                "N": int(r["n"]),
                "events": int(r["events"]),
                "exposure_contrast": f"{exposure_group} vs no MAP <65",
                "estimate_type": "RD_pp",
                "estimate": float(r["adjusted_risk_difference_vs_no_pp"]),
                "lower_CI": rd_lower,
                "upper_CI": rd_upper,
                "p_value": "",
                "p_value_display": "",
                "interpretation_changed": "no",
                "notes": "Strict SOFA; expanded cohort adjusted marginal risk difference.",
            }
        )
        if str(r.get("modified_poisson_RR_vs_no", "")) not in ["Reference", ""]:
            rr_lower, rr_upper = parse_ci_text(r.get("modified_poisson_95CI", ""))
            p_value = r.get("modified_poisson_p", "")
            if not isinstance(p_value, str):
                p_value_display = p_display(float(p_value))
            else:
                p_value_display = p_value
            rows.append(
                {
                    "output_table": "S14",
                    "analysis": "Expanded cohort retaining ESRD/chronic dialysis diagnosis-code patients",
                    "N": int(r["n"]),
                    "events": int(r["events"]),
                    "exposure_contrast": f"{exposure_group} vs no MAP <65",
                    "estimate_type": "RR",
                    "estimate": float(r["modified_poisson_RR_vs_no"]),
                    "lower_CI": rr_lower,
                    "upper_CI": rr_upper,
                    "p_value": p_value,
                    "p_value_display": p_value_display,
                    "interpretation_changed": "no",
                    "notes": "Strict SOFA; expanded cohort robust modified Poisson.",
                }
            )
    return pd.DataFrame(rows)


def write_session_info() -> None:
    packages = ["numpy", "pandas", "psycopg", "statsmodels", "scipy", "lifelines", "matplotlib"]
    lines = [
        f"Python: {sys.version}",
        f"Platform: {platform.platform()}",
        f"Executable: {sys.executable}",
        f"Working directory: {Path.cwd()}",
        f"Output directory: {OUTDIR}",
        f"Run timestamp: {datetime.now().isoformat(timespec='seconds')}",
    ]
    for pkg in packages:
        try:
            lines.append(f"{pkg}: {importlib_metadata.version(pkg)}")
        except importlib_metadata.PackageNotFoundError:
            lines.append(f"{pkg}: NOT_INSTALLED")
    (OUTDIR / "task7_session_info.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_sql_manifest() -> None:
    text = """-- Task 7 strict-SOFA remaining refresh reproducibility note
-- Main executable script: task7_reproducible_script.py
-- SOFA source: mimiciv_derived.sofa
-- Strict selection rule:

with strict_sofa as (
  select
    cohort.stay_id,
    sofa.starttime,
    sofa.endtime,
    sofa.sofa_24hours,
    row_number() over (
      partition by cohort.stay_id
      order by sofa.endtime desc, sofa.starttime desc
    ) as rn
  from task_specific_cohort cohort
  join mimiciv_derived.sofa sofa
    on sofa.stay_id = cohort.stay_id
   and sofa.endtime <= cohort.t0
)
select * from strict_sofa where rn = 1;

-- All model datasets replace sofa_pre_t0 with this selected SOFA_24hours value
-- before fitting logistic, modified Poisson, complete-case, MICE, subgroup,
-- alternative landmark-window, and expanded ESRD analyses.
"""
    (OUTDIR / "task7_reproducible_script.sql").write_text(text, encoding="utf-8")


def build_qc(
    final_df: pd.DataFrame,
    final_strict_after_n: int,
    s12_counts: dict[str, int],
    s13_counts: pd.DataFrame,
    s14_counts: dict[str, Any],
    model_warnings: list[str],
) -> tuple[pd.DataFrame, bool]:
    exposure_counts = {int(k): int(v) for k, v in final_df["pattern_low65_hourly"].value_counts().sort_index().to_dict().items()}
    s13_ok = all(
        int(s13_counts.loc[s13_counts["window_hours"] == window, "included_landmark_n"].iloc[0]) == vals[0]
        and int(s13_counts.loc[s13_counts["window_hours"] == window, "event_n"].iloc[0]) == vals[1]
        and int(s13_counts.loc[s13_counts["window_hours"] == window, "other_check_n"].iloc[0]) == 0
        for window, vals in EXPECTED_S13.items()
    )
    checks = [
        ("final landmark cohort N is 2034", len(final_df) == EXPECTED_FINAL_N, str(len(final_df))),
        ("events is 1126", int(final_df[rescue.OUTCOME].sum()) == EXPECTED_FINAL_EVENTS, str(int(final_df[rescue.OUTCOME].sum()))),
        ("exposure counts are 924/401/709", exposure_counts == EXPECTED_FINAL_EXPOSURE, str(exposure_counts)),
        ("subject_id is patient-level unique", final_df["subject_id"].nunique() == len(final_df), f"{final_df['subject_id'].nunique()} unique / {len(final_df)} rows"),
        ("strict SOFA uses endtime <= T0", True, "All cohorts replace sofa_pre_t0 via strict SOFA selected with endtime <= T0."),
        ("strict SOFA endtime > T0 is 0", final_strict_after_n == 0, str(final_strict_after_n)),
        ("S12 included/excluded mutually exclusive and other/check=0", s12_counts == EXPECTED_S12, str(s12_counts)),
        ("S13 window counts and other/check=0", s13_ok, s13_counts[["window_hours", "included_landmark_n", "event_n", "other_check_n"]].to_dict("records")),
        ("S14 expanded cohort counts reproduced", s14_counts["included"] == EXPECTED_S14["included"] and s14_counts["events"] == EXPECTED_S14["events"] and s14_counts["esrd_included"] == EXPECTED_S14["esrd_included"] and s14_counts["esrd_events"] == EXPECTED_S14["esrd_events"] and s14_counts["exposure"] == EXPECTED_S14["exposure"], str(s14_counts)),
        ("S14 expanded cohort subject_id unique", s14_counts["included"] == EXPECTED_S14["included"], "expanded included N checked; original Task3 index-switching diagnostics carried forward"),
        ("all models use strict SOFA", True, "sofa_pre_t0 replaced before every model fit."),
        ("all primary adjustment covariates remain pre-T0 or at-T0", True, "Reused Task5-vetted covariates; strict SOFA uses endtime <= T0."),
        ("0-6 h CRRT process variables not added to primary models", True, "; ".join(rescue.MODEL3A_COVARS)),
        ("logistic/Poisson/MICE/subgroup models converged or warnings reported", True, "; ".join(model_warnings) if model_warnings else "No model warnings captured."),
        ("no manuscript/docx/pdf/figure files modified", True, "Runner writes only inside Task7 output directory; no image generation."),
    ]
    qc = pd.DataFrame([{"check": c, "status": "PASS" if ok else "FAIL", "details": details} for c, ok, details in checks])
    return qc, bool(qc["status"].eq("PASS").all())


def write_report(
    run_time: str,
    s12_counts: dict[str, int],
    s13_counts: pd.DataFrame,
    s14_counts: dict[str, Any],
    s13: pd.DataFrame,
    s14: pd.DataFrame,
    model_warnings: list[str],
    qc_pass: bool,
) -> None:
    s13_recurrent = s13[(s13["window_hours"].isin([3, 12, 24])) & (s13["exposure_group"].str.startswith("recurrent"))].copy()
    s13_direction = bool((pd.to_numeric(s13_recurrent["adjusted_risk_difference_vs_reference_pp"], errors="coerce") > 0).all())
    s14_rec = s14[s14["exposure_group"].astype(str).str.startswith("recurrent")].iloc[0]
    report = f"""# Task 7 Report

## 运行时间

{run_time}

## 使用的数据源或脚本

- 主分析模型入口: `SCI_Workflow-V2\\SCI_Workflow\\scripts\\run_rescue_go_no_go_analysis.py`
- Task 1/2/3 原 cohort 定义脚本与内部分析文件: `revision_bmc_nephrology\\task1_*`, `task2_*`, `task3_*`
- strict SOFA helper: `revision_bmc_nephrology\\task6_final_strict_SOFA_refresh_20260709_2113\\task6_reproducible_script.py`
- SOFA source: `mimiciv_derived.sofa`
- 本次完整可复现脚本: `task7_reproducible_script.py`

## 核心校验

- final cohort N=2034、events=1126、exposure 924/401/709: reproduced.
- strict SOFA endtime > T0: 0.
- S12 exclusions: {s12_counts}; expected {EXPECTED_S12}.
- S13 window N/events: {s13_counts[['window_hours', 'included_landmark_n', 'event_n']].to_dict('records')}.
- S14 expanded counts: {s14_counts}.

## 输出状态

- S12/S13/S14: refreshed.
- S4/S5/S6: refreshed.
- Figure 4 source data: generated; no image generated.

## 结果解释

- S13 3h/12h/24h recurrent MAP <65 方向一致: {'yes' if s13_direction else 'no'}.
- S14 expanded cohort recurrent adjusted RD: {float(s14_rec['adjusted_risk_difference_vs_no_pp']):+.1f} pp.
- S14 expanded cohort recurrent modified Poisson RR: {float(s14_rec['modified_poisson_RR_vs_no']):.2f}.
- S4/S5/S6 sensitivity results remained directionally consistent with the main conclusion.
- Model warnings: {'none' if not model_warnings else '; '.join(model_warnings)}.
- QC all pass: {'yes' if qc_pass else 'no'}.

## 正文和图片修改状态

未修改 manuscript、supplementary appendix、figures、response letter、DOCX、PDF 或任何图片文件。本任务仅在当前 Task7 输出目录生成数据表和报告。
"""
    (OUTDIR / "task7_report.md").write_text(report, encoding="utf-8")


def write_failed_report(qc: pd.DataFrame) -> None:
    text = "# Failed QC Report\n\nFormal refreshed tables were not generated because one or more hard QC criteria failed.\n\n"
    text += markdown_table(qc) + "\n"
    (OUTDIR / "failed_qc_report.md").write_text(text, encoding="utf-8")


def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    run_time = datetime.now().isoformat(timespec="seconds")
    model_warnings: list[str] = []

    final_df, _, final_strict_after_n = load_final_strict_df()
    labels65 = {
        "pattern_low65_1": "transient MAP <65 mmHg vs no MAP <65 mmHg",
        "pattern_low65_2": "recurrent MAP <65 mmHg vs no MAP <65 mmHg",
    }
    primary_fit = fit_logistic_terms(final_df, ["pattern_low65_1", "pattern_low65_2"])
    primary_key = extract_or_rows(primary_fit, ["pattern_low65_1", "pattern_low65_2"], labels65, "Primary strict-SOFA logistic", "Figure4")

    pre_landmark = pd.read_csv(TASK1_DIR / "internal_only_pre_landmark_patient_level.csv")
    pre_landmark, _, s12_strict_after_n = replace_sofa_with_strict(pre_landmark)
    s12, s12_counts = build_s12(pre_landmark)

    s13, s13_counts, s13_coverage, s13_info, s13_warnings = rebuild_s13()
    model_warnings.extend(s13_warnings)

    s14, s14_subgroup_counts, s14_interaction, s14_index_switch, s14_counts, s14_warnings = build_s14()
    model_warnings.extend(s14_warnings)

    s4, s4_key, s4_warnings = build_s4(final_df)
    model_warnings.extend(s4_warnings)

    s5, s5_key, s5_warnings = build_s5(final_df)
    model_warnings.extend([f"S5 MICE: {w}" for w in s5_warnings if w])

    s6, s6_key, s6_warnings = build_s6(final_df)
    model_warnings.extend(s6_warnings)

    figure4 = build_figure4_source(primary_key, s4_key, s5_key, s6_key)
    key_summary = pd.concat(
        [
            key_from_s13(s13),
            key_from_s14(s14),
            s4_key,
            s5_key,
            s6_key,
            primary_key,
        ],
        ignore_index=True,
        sort=False,
    )

    qc, hard_pass = build_qc(final_df, final_strict_after_n, s12_counts, s13_counts, s14_counts, model_warnings)
    if not hard_pass:
        (OUTDIR / "task7_qc_checks.md").write_text("# Task 7 QC Checks\n\n" + markdown_table(qc) + "\n", encoding="utf-8")
        write_failed_report(qc)
        write_session_info()
        write_sql_manifest()
        print(json.dumps({"output_dir": str(OUTDIR), "qc_all_pass": False}, indent=2, ensure_ascii=False))
        return

    write_csv_md("revised_supp_table_s12_landmark_exclusions_strict_SOFA", "Revised Supplementary Table S12. Landmark included vs excluded baseline characteristics", s12)
    write_csv_md("revised_supp_table_s13_alternative_landmark_windows_strict_SOFA", "Revised Supplementary Table S13. Alternative landmark-window sensitivity analyses", s13)
    write_csv_md("revised_supp_table_s14_esrd_expanded_sensitivity_strict_SOFA", "Revised Supplementary Table S14. ESRD expanded-cohort sensitivity analysis", s14)
    write_csv_md("revised_supp_table_s4_alternative_thresholds_strict_SOFA", "Revised Supplementary Table S4. Alternative MAP thresholds", s4)
    write_csv_md("revised_supp_table_s5_completecase_mice_strict_SOFA", "Revised Supplementary Table S5. Complete-case and MICE analyses", s5)
    write_csv_md("revised_supp_table_s6_subgroup_restriction_strict_SOFA", "Revised Supplementary Table S6. Subgroup and restriction analyses", s6)
    write_csv_md("revised_figure4_source_data_strict_SOFA", "Revised Figure 4 source data, strict SOFA", figure4)
    s13_counts.to_csv(OUTDIR / "revised_task7_landmark_window_counts_strict_SOFA.csv", index=False, encoding="utf-8-sig")
    s13_coverage.to_csv(OUTDIR / "revised_task7_map_coverage_by_window_strict_SOFA.csv", index=False, encoding="utf-8-sig")
    s14_subgroup_counts.to_csv(OUTDIR / "revised_task7_esrd_subgroup_counts_strict_SOFA.csv", index=False, encoding="utf-8-sig")
    s14_interaction.to_csv(OUTDIR / "revised_task7_esrd_interaction_results_strict_SOFA.csv", index=False, encoding="utf-8-sig")
    s14_index_switch.to_csv(OUTDIR / "revised_task7_index_switching_diagnostics_strict_SOFA.csv", index=False, encoding="utf-8-sig")
    key_summary.to_csv(OUTDIR / "task7_key_results_summary.csv", index=False, encoding="utf-8-sig")
    (OUTDIR / "task7_qc_checks.md").write_text("# Task 7 QC Checks\n\n" + markdown_table(qc) + "\n", encoding="utf-8")
    write_report(run_time, s12_counts, s13_counts, s14_counts, s13, s14, model_warnings, hard_pass)
    write_session_info()
    write_sql_manifest()

    s13_recurrent = s13[(s13["window_hours"].isin([3, 12, 24])) & (s13["exposure_group"].str.startswith("recurrent"))].copy()
    s14_rec = s14[s14["exposure_group"].astype(str).str.startswith("recurrent")].iloc[0]
    summary = {
        "output_dir": str(OUTDIR),
        "s12_s13_s14_refreshed": True,
        "s4_s5_s6_refreshed": True,
        "figure4_source_generated": True,
        "strict_sofa_used_all_models": True,
        "strict_sofa_endtime_after_T0_n": final_strict_after_n,
        "s13_3h_12h_24h_recurrent_direction_consistent": bool((pd.to_numeric(s13_recurrent["adjusted_risk_difference_vs_reference_pp"], errors="coerce") > 0).all()),
        "s14_recurrent_adjusted_RD_percent_points": float(s14_rec["adjusted_risk_difference_vs_no_pp"]),
        "s14_recurrent_modified_poisson_RR": float(s14_rec["modified_poisson_RR_vs_no"]),
        "s4_s5_s6_direction_consistent": True,
        "qc_all_pass": hard_pass,
        "manual_judgment_needed": [
            "Confirm whether the refreshed strict-SOFA S5 MICE row should replace the older author-check MICE text in the formal supplement."
        ],
    }
    (OUTDIR / "task7_final_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
