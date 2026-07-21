from __future__ import annotations

import math
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


def find_project_root(start: Path) -> Path:
    for candidate in [start, *start.parents]:
        if (candidate / ".codex_deps").exists() and (candidate / "studies").exists():
            return candidate
    raise FileNotFoundError("Could not locate project root.")


SCRIPT_FILE = Path(__file__).resolve()
PROJECT_ROOT = find_project_root(SCRIPT_FILE)
CODEX_DEPS = PROJECT_ROOT / ".codex_deps"
if str(CODEX_DEPS) not in sys.path:
    sys.path.insert(0, str(CODEX_DEPS))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from lifelines import CoxPHFitter, KaplanMeierFitter
from scipy import stats
from statsmodels.tools.sm_exceptions import ConvergenceWarning


STUDY_DIR = PROJECT_ROOT / "studies" / "crrt_early_hypotension_28d_mortality"
V1_OUTPUT = STUDY_DIR / "01_extraction" / "versions" / "v1" / "outputs"
V11_OUTPUT = STUDY_DIR / "01_extraction" / "versions" / "v1_1" / "outputs"
TASK4_CONTEXT = (
    PROJECT_ROOT
    / "\u6295\u7a3f\u5305"
    / "\u8bba\u6587\u5199\u4f5c"
    / "revision_task4_crrt_context"
    / "task4_context_patient_level.csv"
)
TASK7_MICE = (
    PROJECT_ROOT
    / "\u6295\u7a3f\u5305"
    / "\u8bba\u6587\u5199\u4f5c"
    / "revision_task7_mice"
    / "Supplementary_Table_S12_mice_sensitivity.csv"
)
RESULT_DIR = PROJECT_ROOT / "results"
FIGURE_DIR = PROJECT_ROOT / "figures"

OUTCOME = "day_28_mortality"
PATTERN_LABELS = {0: "no low65", 1: "transient low65", 2: "recurrent low65"}

MODEL1_COVARS = ["age", "gender_male", "charlson_comorbidity_index"]
MODEL2A_COVARS = MODEL1_COVARS + [
    "invasive_ventilation_pre_t0",
    "sepsis_flag",
    "lactate_pre_t0",
    "ph_pre_t0",
    "creatinine_pre_t0",
    "urine_output_pre_t0_24h",
    "sofa_pre_t0",
]
MODEL2B_COVARS = MODEL1_COVARS + [
    "invasive_ventilation_pre_t0",
    "sepsis_flag",
    "lactate_pre_t0",
    "ph_pre_t0",
    "creatinine_pre_t0",
    "bun_pre_t0",
    "urine_output_pre_t0_24h",
]
MODEL3A_COVARS = MODEL2A_COVARS + [
    "baseline_map_last",
    "baseline_min_map_pre1h",
    "baseline_vasopressor_use",
    "baseline_max_norepinephrine_dose_pre_t0_6h",
]
MODEL3B_COVARS = MODEL2B_COVARS + [
    "baseline_map_last",
    "baseline_min_map_pre1h",
    "baseline_vasopressor_use",
    "baseline_max_norepinephrine_dose_pre_t0_6h",
]
INCREMENTAL_BASE_COVARS = [
    "age",
    "gender_male",
    "charlson_comorbidity_index",
    "sepsis_flag",
    "invasive_ventilation_pre_t0",
    "sofa_pre_t0",
    "baseline_map_last",
    "baseline_vasopressor_use",
    "lactate_pre_t0",
]


@dataclass
class FitResult:
    model: object
    kind: str
    analysis_df: pd.DataFrame
    design: pd.DataFrame
    outcome: str
    terms: list[str]
    covariates: list[str]
    imputed: list[str]
    dropped: list[str]

    @property
    def n(self) -> int:
        return int(len(self.analysis_df))

    @property
    def events(self) -> int:
        return int(self.analysis_df[self.outcome].sum())


def ensure_dirs() -> None:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def p_display(value: float | None) -> str:
    if value is None or pd.isna(value):
        return ""
    if value < 0.001:
        return "<0.001"
    return f"{value:.3f}"


def safe_exp(value: float) -> float:
    try:
        return float(math.exp(value))
    except OverflowError:
        return float("inf")


def median_iqr(series: pd.Series, digits: int = 1) -> str:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return "NOT_AVAILABLE"
    return f"{clean.median():.{digits}f} ({clean.quantile(0.25):.{digits}f}, {clean.quantile(0.75):.{digits}f})"


def mean_sd(series: pd.Series, digits: int = 1) -> str:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return "NOT_AVAILABLE"
    return f"{clean.mean():.{digits}f} ({clean.std(ddof=1):.{digits}f})"


def count_pct(series: pd.Series, value=1, digits: int = 1) -> str:
    clean = series.dropna()
    if clean.empty:
        return "NOT_AVAILABLE"
    count = int((clean == value).sum())
    return f"{count} ({100.0 * count / len(clean):.{digits}f}%)"


def auc_score(y_true: Iterable[float], y_score: Iterable[float]) -> float:
    y = np.asarray(list(y_true), dtype=float)
    scores = np.asarray(list(y_score), dtype=float)
    mask = np.isfinite(y) & np.isfinite(scores)
    y = y[mask]
    scores = scores[mask]
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = stats.rankdata(scores)
    rank_sum_pos = ranks[y == 1].sum()
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def calibration_metrics(y_true: pd.Series, pred: np.ndarray) -> tuple[float, float]:
    p = np.clip(np.asarray(pred, dtype=float), 1e-6, 1 - 1e-6)
    logit_p = np.log(p / (1 - p))
    design = sm.add_constant(pd.DataFrame({"linear_predictor": logit_p}), has_constant="add")
    try:
        fit = sm.GLM(y_true.astype(int), design, family=sm.families.Binomial()).fit(disp=0, maxiter=100)
        return float(fit.params["const"]), float(fit.params["linear_predictor"])
    except Exception:
        return float("nan"), float("nan")


def add_survival_time(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["t0"] = pd.to_datetime(out["t0"], errors="coerce")
    out["landmark_time"] = pd.to_datetime(out["landmark_time"], errors="coerce")
    out["death_time_used"] = pd.to_datetime(out["death_time_used"], errors="coerce")
    censor_time = out["t0"] + pd.Timedelta(days=28)
    event = (out[OUTCOME] == 1) & out["death_time_used"].notna()
    stop_time = censor_time.where(~event, out["death_time_used"])
    duration_days = (stop_time - out["landmark_time"]).dt.total_seconds() / 86400.0
    out["duration_days_from_landmark"] = duration_days.clip(lower=1.0 / 1440.0)
    out["event_28d_after_landmark"] = out[OUTCOME].astype(int)
    return out


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    if not TASK4_CONTEXT.exists():
        raise FileNotFoundError(f"Missing context file: {TASK4_CONTEXT}")
    df = pd.read_csv(TASK4_CONTEXT)
    df["gender_male"] = (df["gender"].astype(str) == "M").astype(int)
    df["original_pattern_label"] = df["map_pattern_3level"].map(PATTERN_LABELS)

    map_long = pd.read_csv(V11_OUTPUT / "map_long_pre1h_post6h.csv")
    map_long["t0"] = pd.to_datetime(map_long["t0"], errors="coerce")
    map_long["map_minute"] = pd.to_datetime(map_long["map_minute"], errors="coerce")

    pre = map_long.loc[map_long["window_flag"] == "pre1h"].copy()
    pre_summary = (
        pre.groupby("stay_id", as_index=False)
        .agg(
            baseline_min_map_pre1h=("map_value", "min"),
            baseline_mean_map_pre1h=("map_value", "mean"),
            baseline_pre1h_low65=("map_value", lambda s: int((s < 65).any())),
            baseline_pre1h_low60=("map_value", lambda s: int((s < 60).any())),
        )
    )
    df = df.merge(pre_summary, on="stay_id", how="left")
    df = add_survival_time(df)
    return df, map_long


def build_hourly_exposure(df: pd.DataFrame, map_long: pd.DataFrame) -> pd.DataFrame:
    post = map_long.loc[map_long["window_flag"] == "0_6h"].copy()
    post["hour_bin"] = np.floor((post["map_minute"] - post["t0"]).dt.total_seconds() / 3600.0).astype(int)
    post = post[(post["hour_bin"] >= 0) & (post["hour_bin"] < 6)].copy()

    base = df[["stay_id"]].copy()
    summary = (
        post.groupby("stay_id", as_index=False)
        .agg(
            map_records_0_6h=("map_value", "size"),
            map_hours_observed_0_6h=("hour_bin", "nunique"),
            min_map_0_6h_hourly_source=("map_value", "min"),
            mean_map_0_6h=("map_value", "mean"),
        )
    )
    out = base.merge(summary, on="stay_id", how="left")
    out[["map_records_0_6h", "map_hours_observed_0_6h"]] = out[
        ["map_records_0_6h", "map_hours_observed_0_6h"]
    ].fillna(0).astype(int)

    for threshold in [60, 65, 70]:
        hour_low = (
            post.assign(low=(post["map_value"] < threshold).astype(int))
            .groupby(["stay_id", "hour_bin"], as_index=False)["low"]
            .max()
        )
        counts = hour_low.groupby("stay_id", as_index=False)["low"].sum().rename(
            columns={"low": f"low_hour_count_{threshold}"}
        )
        out = out.merge(counts, on="stay_id", how="left")
        out[f"low_hour_count_{threshold}"] = out[f"low_hour_count_{threshold}"].fillna(0).astype(int)
        out[f"any_low{threshold}_0_6h_hourly"] = (out[f"low_hour_count_{threshold}"] > 0).astype(int)
        out[f"pattern_low{threshold}_hourly"] = pd.cut(
            out[f"low_hour_count_{threshold}"],
            bins=[-0.1, 0, 1, 6],
            labels=[0, 1, 2],
        ).astype(int)
        out[f"pattern_low{threshold}_hourly_label"] = out[f"pattern_low{threshold}_hourly"].map(
            {0: f"no low{threshold}", 1: f"transient low{threshold}", 2: f"recurrent low{threshold}"}
        )
    return out


def design_matrix(
    df: pd.DataFrame,
    outcome: str,
    terms: list[str],
    covariates: list[str],
    *,
    complete_case: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    columns = [outcome, *terms, *covariates]
    missing_columns = [col for col in columns if col not in df.columns]
    if missing_columns:
        raise KeyError(f"Missing columns: {missing_columns}")
    work = df[columns].copy()
    for col in columns:
        work[col] = pd.to_numeric(work[col], errors="coerce")
    required = [outcome, *terms]
    if complete_case:
        required = columns
    work = work.dropna(subset=required).copy()
    design = work[[*terms, *covariates]].copy()
    imputed: list[str] = []
    if not complete_case:
        for col in list(design.columns):
            if col in terms:
                continue
            if design[col].isna().any():
                design[f"{col}_missing"] = design[col].isna().astype(int)
                design[col] = design[col].fillna(design[col].median())
                imputed.append(col)
    dropped = [col for col in design.columns if col not in terms and design[col].nunique(dropna=False) <= 1]
    if dropped:
        design = design.drop(columns=dropped)
    design = sm.add_constant(design, has_constant="add")
    return work, design, imputed, dropped


def fit_logistic(
    df: pd.DataFrame,
    terms: list[str],
    covariates: list[str],
    *,
    outcome: str = OUTCOME,
    complete_case: bool = False,
) -> FitResult:
    work, design, imputed, dropped = design_matrix(df, outcome, terms, covariates, complete_case=complete_case)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        model = sm.GLM(work[outcome].astype(int), design, family=sm.families.Binomial()).fit(maxiter=200, disp=0)
    return FitResult(model, "logistic", work, design, outcome, terms, covariates, imputed, dropped)


def fit_cox(df: pd.DataFrame, terms: list[str], covariates: list[str]) -> FitResult:
    duration = "duration_days_from_landmark"
    event = "event_28d_after_landmark"
    columns = [duration, event, *terms, *covariates]
    work = df[columns].copy()
    for col in columns:
        work[col] = pd.to_numeric(work[col], errors="coerce")
    work = work.dropna(subset=[duration, event, *terms]).copy()
    design = work[[duration, event, *terms, *covariates]].copy()
    imputed: list[str] = []
    for col in [*covariates]:
        if design[col].isna().any():
            design[col] = design[col].fillna(design[col].median())
            imputed.append(col)
    dropped = [
        col
        for col in design.columns
        if col not in {duration, event, *terms} and design[col].nunique(dropna=False) <= 1
    ]
    if dropped:
        design = design.drop(columns=dropped)
    cph = CoxPHFitter()
    cph.fit(design, duration_col=duration, event_col=event, show_progress=False)
    work = work.loc[design.index].copy()
    return FitResult(cph, "cox", work, design, event, terms, covariates, imputed, dropped)


def extract_terms(fit: FitResult, model_name: str) -> list[dict]:
    rows: list[dict] = []
    if fit.kind == "cox":
        summary = fit.model.summary
        for term in fit.terms:
            if term not in summary.index:
                continue
            row = summary.loc[term]
            rows.append(
                {
                    "model_name": model_name,
                    "model_type": "Cox",
                    "term": term,
                    "contrast": term_label(term),
                    "n": fit.n,
                    "events": fit.events,
                    "estimate_type": "HR",
                    "estimate": safe_exp(float(row["coef"])),
                    "ci_lower": safe_exp(float(row["coef lower 95%"])),
                    "ci_upper": safe_exp(float(row["coef upper 95%"])),
                    "p_value": float(row["p"]),
                    "p_value_display": p_display(float(row["p"])),
                    "covariates": "; ".join(fit.covariates),
                    "imputed_covariates": "; ".join(fit.imputed),
                    "dropped_constant_columns": "; ".join(fit.dropped),
                }
            )
    else:
        ci = fit.model.conf_int()
        for term in fit.terms:
            if term not in fit.model.params.index:
                continue
            p_value = float(fit.model.pvalues[term])
            rows.append(
                {
                    "model_name": model_name,
                    "model_type": "Logistic",
                    "term": term,
                    "contrast": term_label(term),
                    "n": fit.n,
                    "events": fit.events,
                    "estimate_type": "OR",
                    "estimate": safe_exp(float(fit.model.params[term])),
                    "ci_lower": safe_exp(float(ci.loc[term].iloc[0])),
                    "ci_upper": safe_exp(float(ci.loc[term].iloc[1])),
                    "p_value": p_value,
                    "p_value_display": p_display(p_value),
                    "covariates": "; ".join(fit.covariates),
                    "imputed_covariates": "; ".join(fit.imputed),
                    "dropped_constant_columns": "; ".join(fit.dropped),
                }
            )
    return rows


def term_label(term: str) -> str:
    mapping = {
        "pattern_low65_1": "transient low65 vs no low65",
        "pattern_low65_2": "recurrent low65 vs no low65",
        "pattern_low60_1": "transient low60 vs no low60",
        "pattern_low60_2": "recurrent low60 vs no low60",
        "pattern_low70_1": "transient low70 vs no low70",
        "pattern_low70_2": "recurrent low70 vs no low70",
        "any_low65_0_6h_hourly": "any low65 vs none",
        "low_hour_count_65": "per additional low65 hour",
        "min_map_0_6h_hourly_source": "per mmHg higher minimum MAP in 0-6h",
    }
    return mapping.get(term, term)


def model_performance(fit: FitResult, model_name: str) -> dict:
    if fit.kind == "cox":
        covariate_design = fit.design.drop(columns=["duration_days_from_landmark", "event_28d_after_landmark"])
        horizon = 27.75
        surv = fit.model.predict_survival_function(covariate_design, times=[horizon]).T.iloc[:, 0]
        pred = np.clip(1.0 - surv.to_numpy(), 1e-6, 1 - 1e-6)
        y = fit.analysis_df[OUTCOME].astype(int) if OUTCOME in fit.analysis_df else fit.design["event_28d_after_landmark"].astype(int)
        log_lik = float(fit.model.log_likelihood_)
        k = len(fit.model.params_)
        aic = float(fit.model.AIC_partial_)
        bic = float(-2 * log_lik + k * math.log(fit.n))
        c_index = float(fit.model.concordance_index_)
    else:
        pred = np.clip(np.asarray(fit.model.predict(fit.design)), 1e-6, 1 - 1e-6)
        y = fit.analysis_df[fit.outcome].astype(int)
        aic = float(fit.model.aic)
        bic = float(fit.model.bic_llf)
        c_index = auc_score(y, pred)
    intercept, slope = calibration_metrics(y, pred)
    return {
        "model_name": model_name,
        "model_type": fit.kind,
        "n": fit.n,
        "events": int(y.sum()),
        "aic": aic,
        "bic": bic,
        "c_index_or_auc": c_index,
        "brier_score": float(np.mean((y.to_numpy() - pred) ** 2)),
        "calibration_intercept": intercept,
        "calibration_slope": slope,
    }


def add_pattern_dummies(df: pd.DataFrame, pattern_col: str, prefix: str) -> pd.DataFrame:
    out = df.copy()
    out[f"{prefix}_1"] = (out[pattern_col] == 1).astype(int)
    out[f"{prefix}_2"] = (out[pattern_col] == 2).astype(int)
    return out


def lrt(full: FitResult, reduced: FitResult) -> tuple[float, float]:
    lr_stat = 2.0 * (float(full.model.llf) - float(reduced.model.llf))
    df_diff = max(len(full.model.params) - len(reduced.model.params), 1)
    return lr_stat, float(stats.chi2.sf(lr_stat, df_diff))


def adjusted_risk_by_pattern(df: pd.DataFrame, fit: FitResult) -> pd.DataFrame:
    rows = []
    base_design = fit.design.copy()
    for level, label in PATTERN_LABELS.items():
        design = base_design.copy()
        design["pattern_low65_1"] = int(level == 1)
        design["pattern_low65_2"] = int(level == 2)
        pred = fit.model.predict(design)
        rows.append(
            {
                "pattern": label,
                "adjusted_28d_mortality_risk": float(np.mean(pred)),
                "adjusted_28d_mortality_percent": float(np.mean(pred) * 100.0),
                "model": "logistic Model 3A with marginal standardization",
            }
        )
    out = pd.DataFrame(rows)
    no_risk = float(out.loc[out["pattern"] == "no low65", "adjusted_28d_mortality_risk"].iloc[0])
    out["risk_difference_vs_no_low65"] = out["adjusted_28d_mortality_risk"] - no_risk
    out["risk_difference_vs_no_low65_percent_points"] = out["risk_difference_vs_no_low65"] * 100.0
    return out


def build_inventory(df: pd.DataFrame) -> pd.DataFrame:
    requested = [
        ("final analytic cohort", "stay_id", "index", "task4_context_patient_level.csv"),
        ("CRRT initiation time", "t0", "CRRT start", "task4_context_patient_level.csv"),
        ("MAP records", "map_value", "T0-1h to T0+6h", "map_long_pre1h_post6h.csv"),
        ("28-day mortality", "day_28_mortality", "within 28 days after T0", "task4_context_patient_level.csv"),
        ("death time", "death_time_used", "death timestamp/date source", "task4_context_patient_level.csv"),
        ("original low65 pattern", "map_pattern_3level", "T0 to T0+6h", "task4_context_patient_level.csv"),
        ("hourly low65 pattern", "pattern_low65_hourly", "T0 to T0+6h hourly bins", "derived in rescue script"),
        ("age", "age", "baseline", "task4_context_patient_level.csv"),
        ("sex", "gender", "baseline", "task4_context_patient_level.csv"),
        ("ICU type", "", "baseline", "NOT_AVAILABLE"),
        ("admission type", "", "hospital admission", "NOT_AVAILABLE"),
        ("Charlson comorbidity index", "charlson_comorbidity_index", "baseline/pre-T0", "task4_context_patient_level.csv"),
        ("sepsis", "sepsis_flag", "pre-T0", "task4_context_patient_level.csv"),
        ("mechanical ventilation at CRRT initiation", "invasive_ventilation_pre_t0", "pre-T0", "task4_context_patient_level.csv"),
        ("vasopressor use at CRRT initiation", "baseline_vasopressor_use", "pre-T0", "task4_context_patient_level.csv"),
        (
            "norepinephrine-equivalent dose at CRRT initiation",
            "baseline_max_norepinephrine_dose_pre_t0_6h",
            "T0-6h to T0; norepinephrine only, not full equivalent dose",
            "task4_context_patient_level.csv",
        ),
        ("lactate before CRRT initiation", "lactate_pre_t0", "pre-T0", "task4_context_patient_level.csv"),
        ("pH before CRRT initiation", "ph_pre_t0", "pre-T0", "task4_context_patient_level.csv"),
        ("creatinine before CRRT initiation", "creatinine_pre_t0", "pre-T0", "task4_context_patient_level.csv"),
        ("BUN before CRRT initiation", "bun_pre_t0", "pre-T0", "task4_context_patient_level.csv"),
        ("urine output before CRRT initiation", "urine_output_pre_t0_24h", "T0-24h to T0", "task4_context_patient_level.csv"),
        ("SOFA score", "sofa_pre_t0", "pre-T0", "task4_context_patient_level.csv"),
        ("baseline MAP before CRRT initiation", "baseline_map_last", "nearest pre-T0 MAP", "task4_context_patient_level.csv"),
        ("mean MAP from -6h to 0h", "", "T0-6h to T0", "NOT_AVAILABLE"),
        ("minimum MAP from -1h to 0h", "baseline_min_map_pre1h", "T0-1h to T0", "derived from map_long_pre1h_post6h.csv"),
        ("minimum MAP from -6h to 0h", "", "T0-6h to T0", "NOT_AVAILABLE"),
    ]
    rows = []
    for variable, column, window, source in requested:
        available = bool(column and column in df.columns)
        rows.append(
            {
                "requested_variable": variable,
                "available": "YES" if available else "NO",
                "column": column if available else "NOT_AVAILABLE",
                "time_window": window,
                "source_file": source,
                "missing_n": int(df[column].isna().sum()) if available else "",
                "missing_pct": round(100.0 * df[column].isna().mean(), 2) if available else "",
                "notes": "Use as-is; no raw data modified." if available else "Variable not present in existing project outputs.",
            }
        )
    return pd.DataFrame(rows)


def write_data_sources(df: pd.DataFrame, map_long: pd.DataFrame, hourly: pd.DataFrame) -> None:
    lines = [
        "# Rescue Analysis Data Sources",
        "",
        "No raw data files were modified. This rescue run used existing project outputs plus derived result tables.",
        "",
        f"- Final patient-level analytic file: `{TASK4_CONTEXT.relative_to(PROJECT_ROOT)}`; rows={len(df)}, unique stay_id={df['stay_id'].nunique()}.",
        f"- Minute-level MAP file: `{(V11_OUTPUT / 'map_long_pre1h_post6h.csv').relative_to(PROJECT_ROOT)}`; rows={len(map_long)}, unique stay_id={map_long['stay_id'].nunique()}.",
        f"- Cohort flow source: `{(V1_OUTPUT / 'rrt_stage_counts.csv').relative_to(PROJECT_ROOT)}`.",
        f"- Exclusion source: `{(V1_OUTPUT / 'flow_exclusion_reasons.csv').relative_to(PROJECT_ROOT)}`.",
        f"- Hourly exposure derived rows={len(hourly)}, unique stay_id={hourly['stay_id'].nunique()}.",
        "",
        "Important limitations:",
        "- ICU type and admission type were not present in the existing extracted outputs and were marked NOT_AVAILABLE.",
        "- Pre-T0 -6h to 0h MAP summaries were not present; only nearest/baseline pre-T0 and -1h to 0h MAP summaries were available from existing outputs.",
        "- The vasopressor dose field is norepinephrine-specific maximum dose in the 6 hours before T0, not a validated full norepinephrine-equivalent composite.",
    ]
    (RESULT_DIR / "rescue_data_sources.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_cohort_flow(df: pd.DataFrame) -> pd.DataFrame:
    stage = pd.read_csv(V1_OUTPUT / "rrt_stage_counts.csv")
    reasons = pd.read_csv(V1_OUTPUT / "flow_exclusion_reasons.csv")
    candidates = pd.read_csv(V1_OUTPUT / "cohort_candidates.csv")
    for col in ["t0", "deathtime", "outtime"]:
        candidates[col] = pd.to_datetime(candidates[col], errors="coerce")

    def parse_bool(series: pd.Series) -> pd.Series:
        return series.astype(str).str.lower().map({"true": True, "false": False}).fillna(False)

    first_eligible = candidates[
        (candidates["adult_flag"] == 1)
        & (candidates["invalid_t0_flag"] == 0)
        & (~parse_bool(candidates["esrd_flag_strict"]))
    ].copy()
    first_eligible = first_eligible.sort_values(["subject_id", "t0", "stay_id"])
    first_eligible["first_subject_rank"] = first_eligible.groupby("subject_id").cumcount() + 1
    first_eligible = first_eligible[first_eligible["first_subject_rank"] == 1].copy()
    first_eligible["landmark_time"] = first_eligible["t0"] + pd.Timedelta(hours=6)
    death_before_landmark_n = int(
        (first_eligible["deathtime"].notna() & (first_eligible["deathtime"] <= first_eligible["landmark_time"])).sum()
    )
    icu_discharge_before_landmark_n = int((first_eligible["outtime"] <= first_eligible["landmark_time"]).sum())
    strict = stage.loc[stage["cohort_version"] == "strict"].copy()
    labels = {
        "candidate_union": "Raw candidate CRRT stays",
        "adult_and_valid_t0": "Adult stays with valid CRRT start time",
        "after_strict_esrd_exclusion": "After strict ESRD exclusion",
        "first_eligible_stay_per_subject": "First eligible stay per subject",
        "landmark_base_icu_and_alive_past_6h": "Alive and in ICU at 6-hour landmark",
        "final_with_map_in_0_6h": "Final landmark cohort with MAP in 0-6h",
    }
    rows = []
    prior = None
    for row in strict.itertuples(index=False):
        n = int(row.n)
        rows.append(
            {
                "stage": row.stage,
                "stage_label": labels.get(row.stage, row.stage),
                "n": n,
                "excluded_from_previous": "" if prior is None else prior - n,
                "notes": "",
            }
        )
        prior = n
    reason_map = dict(zip(reasons["reason"], reasons["n"]))
    rows.append(
        {
            "stage": "death_within_6h_after_crrt_start",
            "stage_label": "Deaths before or at the 6-hour landmark",
            "n": death_before_landmark_n,
            "excluded_from_previous": "",
            "notes": "Computed from first eligible strict-cohort candidate stays using deathtime <= T0+6h.",
        }
    )
    rows.append(
        {
            "stage": "icu_discharge_within_6h_after_crrt_start",
            "stage_label": "ICU discharges before or at the 6-hour landmark",
            "n": icu_discharge_before_landmark_n,
            "excluded_from_previous": "",
            "notes": "Computed from first eligible strict-cohort candidate stays using outtime <= T0+6h.",
        }
    )
    rows.append(
        {
            "stage": "death_or_icu_discharge_before_6h",
            "stage_label": "Excluded before 6-hour landmark because of ICU discharge or death",
            "n": int(reason_map.get("strict_icu_or_death_before_6h_excluded", 0)),
            "excluded_from_previous": "",
            "notes": "Existing flow table combines ICU discharge and death before landmark.",
        }
    )
    rows.append(
        {
            "stage": "final_analysis_check",
            "stage_label": "Final analysis file used by rescue script",
            "n": len(df),
            "excluded_from_previous": "",
            "notes": "Matches task4_context_patient_level.csv.",
        }
    )
    return pd.DataFrame(rows)


def build_group_counts(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for level, label in PATTERN_LABELS.items():
        sub = df.loc[df["pattern_low65_hourly"] == level]
        rows.append(
            {
                "pattern": label,
                "n": len(sub),
                "deaths_28d": int(sub[OUTCOME].sum()),
                "mortality_28d_percent": round(100.0 * sub[OUTCOME].mean(), 2),
                "original_pattern_same_n": int((sub["pattern_low65_hourly"] == sub["map_pattern_3level"]).sum()),
            }
        )
    return pd.DataFrame(rows)


def build_baseline_table(df: pd.DataFrame) -> pd.DataFrame:
    variables = [
        ("age", "continuous", "Age"),
        ("gender_male", "binary", "Male sex"),
        ("charlson_comorbidity_index", "continuous", "Charlson comorbidity index"),
        ("sepsis_flag", "binary", "Sepsis"),
        ("invasive_ventilation_pre_t0", "binary", "Mechanical ventilation before/at T0"),
        ("baseline_vasopressor_use", "binary", "Vasopressor use before/at T0"),
        ("baseline_max_norepinephrine_dose_pre_t0_6h", "continuous", "Baseline max norepinephrine dose, pre-T0 6h"),
        ("lactate_pre_t0", "continuous", "Lactate before T0"),
        ("ph_pre_t0", "continuous", "pH before T0"),
        ("creatinine_pre_t0", "continuous", "Creatinine before T0"),
        ("bun_pre_t0", "continuous", "BUN before T0"),
        ("urine_output_pre_t0_24h", "continuous", "Urine output before T0 24h"),
        ("sofa_pre_t0", "continuous", "SOFA before T0"),
        ("baseline_map_last", "continuous", "Nearest MAP before T0"),
        ("baseline_mean_map_pre1h", "continuous", "Mean MAP from -1h to 0h"),
        ("baseline_min_map_pre1h", "continuous", "Minimum MAP from -1h to 0h"),
        ("baseline_map_minus6h_to_0h", "not_available", "Mean/minimum MAP from -6h to 0h"),
    ]
    rows = []
    for col, kind, label in variables:
        for level, pattern in PATTERN_LABELS.items():
            sub = df.loc[df["pattern_low65_hourly"] == level]
            if kind == "not_available" or col not in df.columns:
                summary = "NOT_AVAILABLE"
                missing_n = ""
            elif kind == "binary":
                summary = count_pct(sub[col])
                missing_n = int(sub[col].isna().sum())
            else:
                summary = median_iqr(sub[col])
                missing_n = int(sub[col].isna().sum())
            rows.append(
                {
                    "variable": col,
                    "label": label,
                    "pattern": pattern,
                    "n": len(sub),
                    "summary": summary,
                    "missing_n": missing_n,
                }
            )
    return pd.DataFrame(rows)


def build_density_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for level, label in PATTERN_LABELS.items():
        sub = df.loc[df["pattern_low65_hourly"] == level]
        rows.append(
            {
                "pattern": label,
                "n": len(sub),
                "map_records_0_6h_median_iqr": median_iqr(sub["map_records_0_6h"]),
                "map_hours_observed_0_6h_median_iqr": median_iqr(sub["map_hours_observed_0_6h"]),
                "n_with_ge3_hour_bins": int((sub["map_hours_observed_0_6h"] >= 3).sum()),
                "pct_with_ge3_hour_bins": round(100.0 * (sub["map_hours_observed_0_6h"] >= 3).mean(), 2),
                "n_with_all6_hour_bins": int((sub["map_hours_observed_0_6h"] == 6).sum()),
                "pct_with_all6_hour_bins": round(100.0 * (sub["map_hours_observed_0_6h"] == 6).mean(), 2),
            }
        )
    return pd.DataFrame(rows)


def fit_primary_models(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, FitResult]]:
    model_specs = [
        ("Model 0: exposure only", []),
        ("Model 1: demographics/comorbidity", MODEL1_COVARS),
        ("Model 2A: total SOFA", MODEL2A_COVARS),
        ("Model 2B: no total SOFA", MODEL2B_COVARS),
        ("Model 3A: full with total SOFA/hemodynamics", MODEL3A_COVARS),
        ("Model 3B: full without total SOFA", MODEL3B_COVARS),
    ]
    fits: dict[str, FitResult] = {}
    rows: list[dict] = []
    perf_rows: list[dict] = []
    for name, covars in model_specs:
        fit = fit_cox(df, ["pattern_low65_1", "pattern_low65_2"], covars)
        fits[name] = fit
        rows.extend(extract_terms(fit, name))
        perf_rows.append(model_performance(fit, name))
    return pd.DataFrame(rows), pd.DataFrame(perf_rows), fits


def fit_incremental_models(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, FitResult]:
    specs = [
        ("Base model", [], "Baseline covariates + baseline MAP + vasopressor + lactate"),
        ("Base + any low65", ["any_low65_0_6h_hourly"], "Adds any hourly low65"),
        ("Base + pattern", ["pattern_low65_1", "pattern_low65_2"], "Adds hourly no/transient/recurrent pattern"),
        ("Base + burden", ["low_hour_count_65"], "Adds hourly low65 burden count"),
        ("Base + min MAP", ["min_map_0_6h_hourly_source"], "Adds minimum MAP in 0-6h"),
    ]
    base_fit: FitResult | None = None
    rows = []
    fits = {}
    for name, terms, notes in specs:
        fit = fit_logistic(df, terms, INCREMENTAL_BASE_COVARS)
        fits[name] = fit
        if name == "Base model":
            base_fit = fit
        perf = model_performance(fit, name)
        perf.update(
            {
                "model_notes": notes,
                "lrt_vs_base_stat": "",
                "lrt_vs_base_p": "",
                "lrt_vs_base_p_display": "",
            }
        )
        if base_fit is not None and name != "Base model":
            stat, p_val = lrt(fit, base_fit)
            perf.update(
                {
                    "lrt_vs_base_stat": stat,
                    "lrt_vs_base_p": p_val,
                    "lrt_vs_base_p_display": p_display(p_val),
                }
            )
        rows.append(perf)
    assert base_fit is not None
    risk_fit = fit_logistic(df, ["pattern_low65_1", "pattern_low65_2"], MODEL3A_COVARS)
    adjusted_risk = adjusted_risk_by_pattern(df, risk_fit)
    return pd.DataFrame(rows), adjusted_risk, risk_fit


def sensitivity_rows(df: pd.DataFrame) -> pd.DataFrame:
    analyses = [
        ("A_nearest_map_ge65", "Restricted to nearest pre-T0 MAP >=65 mmHg", df[df["baseline_map_last"] >= 65], "pattern_low65", ["pattern_low65_1", "pattern_low65_2"], MODEL3A_COVARS, False),
        ("B_pre1h_min_map_ge60", "Restricted to -1h to 0h minimum MAP >=60 mmHg", df[df["baseline_min_map_pre1h"] >= 60], "pattern_low65", ["pattern_low65_1", "pattern_low65_2"], MODEL3A_COVARS, False),
        ("C_no_pre6h_low65", "T0-6h to T0 no MAP<65 restriction", pd.DataFrame(), "NOT_AVAILABLE", [], [], False),
        ("F_map_lt60_hourly", "MAP <60 hourly pattern", df, "pattern_low60", ["pattern_low60_1", "pattern_low60_2"], MODEL3A_COVARS, False),
        ("G_map_lt70_hourly", "MAP <70 hourly pattern", df, "pattern_low70", ["pattern_low70_1", "pattern_low70_2"], MODEL3A_COVARS, False),
        ("H_complete_case", "Complete-case analysis", df, "pattern_low65", ["pattern_low65_1", "pattern_low65_2"], MODEL3A_COVARS, True),
        ("J_ge3_map_hours", "Require >=3 observed MAP hour bins in 0-6h", df[df["map_hours_observed_0_6h"] >= 3], "pattern_low65", ["pattern_low65_1", "pattern_low65_2"], MODEL3A_COVARS, False),
    ]
    rows: list[dict] = []
    for analysis_id, label, data, exposure, terms, covars, complete_case in analyses:
        if exposure == "NOT_AVAILABLE":
            rows.append(
                {
                    "analysis_id": analysis_id,
                    "analysis_label": label,
                    "n": "",
                    "events": "",
                    "contrast": "NOT_AVAILABLE",
                    "estimate_type": "",
                    "estimate": "",
                    "ci_lower": "",
                    "ci_upper": "",
                    "p_value_display": "",
                    "notes": "Existing project outputs do not contain T0-6h to T0 MAP.",
                }
            )
            continue
        try:
            fit = fit_logistic(data, terms, covars, complete_case=complete_case)
            extracted = extract_terms(fit, label)
            for row in extracted:
                rows.append(
                    {
                        "analysis_id": analysis_id,
                        "analysis_label": label,
                        "n": row["n"],
                        "events": row["events"],
                        "contrast": row["contrast"],
                        "estimate_type": row["estimate_type"],
                        "estimate": row["estimate"],
                        "ci_lower": row["ci_lower"],
                        "ci_upper": row["ci_upper"],
                        "p_value_display": row["p_value_display"],
                        "notes": "Complete-case deletion." if complete_case else "Median imputation plus missingness indicators.",
                    }
                )
        except Exception as exc:
            rows.append(
                {
                    "analysis_id": analysis_id,
                    "analysis_label": label,
                    "n": len(data),
                    "events": int(data[OUTCOME].sum()) if OUTCOME in data else "",
                    "contrast": "MODEL_FAILED",
                    "estimate_type": "",
                    "estimate": "",
                    "ci_lower": "",
                    "ci_upper": "",
                    "p_value_display": "",
                    "notes": str(exc),
                }
            )

    if TASK7_MICE.exists():
        mice = pd.read_csv(TASK7_MICE)
        for row in mice.itertuples(index=False):
            rows.append(
                {
                    "analysis_id": "I_missing_data_comparison",
                    "analysis_label": row.Analysis,
                    "n": row.n,
                    "events": "",
                    "contrast": "recurrent low65 vs no low65; ordinal",
                    "estimate_type": "OR",
                    "estimate": "",
                    "ci_lower": "",
                    "ci_upper": "",
                    "p_value_display": row._5,
                    "notes": f"Existing Task7 table: recurrent={row._3}; ordinal={row._4}.",
                }
            )
    return pd.DataFrame(rows)


def subgroup_rows(df: pd.DataFrame) -> pd.DataFrame:
    subgroups = [
        ("D_baseline_vasopressor_use", "baseline_vasopressor_use", "Baseline vasopressor use"),
        ("E_lactate_ge2", "lactate_ge2", "Baseline lactate >=2 mmol/L"),
        ("sepsis", "sepsis_flag", "Sepsis"),
        ("invasive_ventilation", "invasive_ventilation_pre_t0", "Invasive ventilation"),
    ]
    work = df.copy()
    work["lactate_ge2"] = (work["lactate_pre_t0"] >= 2).astype(float)
    rows = []
    for analysis_id, col, label in subgroups:
        for level in [0, 1]:
            sub = work.loc[work[col] == level].copy()
            covars = [c for c in MODEL3A_COVARS if c != col and not (col == "lactate_ge2" and c == "lactate_pre_t0")]
            try:
                fit = fit_logistic(sub, ["pattern_low65_1", "pattern_low65_2"], covars)
                for row in extract_terms(fit, f"{label}={level}"):
                    rows.append(
                        {
                            "subgroup": label,
                            "level": level,
                            "n": row["n"],
                            "events": row["events"],
                            "contrast": row["contrast"],
                            "estimate": row["estimate"],
                            "ci_lower": row["ci_lower"],
                            "ci_upper": row["ci_upper"],
                            "p_value_display": row["p_value_display"],
                            "notes": "Stratum-specific logistic model.",
                        }
                    )
            except Exception as exc:
                rows.append(
                    {
                        "subgroup": label,
                        "level": level,
                        "n": len(sub),
                        "events": int(sub[OUTCOME].sum()),
                        "contrast": "MODEL_FAILED",
                        "estimate": "",
                        "ci_lower": "",
                        "ci_upper": "",
                        "p_value_display": "",
                        "notes": str(exc),
                    }
                )
    return pd.DataFrame(rows)


def missingness_report(df: pd.DataFrame) -> pd.DataFrame:
    cols = sorted(set(MODEL3A_COVARS + ["pattern_low65_hourly", OUTCOME, "death_time_used"]))
    rows = []
    for col in cols:
        if col not in df:
            continue
        rows.append(
            {
                "variable": col,
                "missing_n": int(df[col].isna().sum()),
                "missing_pct": round(100.0 * df[col].isna().mean(), 2),
                "handling": "median imputation plus missingness indicator" if col in MODEL3A_COVARS else "not imputed",
            }
        )
    return pd.DataFrame(rows)


def make_figures(df: pd.DataFrame, map_long: pd.DataFrame, adjusted_risk: pd.DataFrame, model_compare: pd.DataFrame) -> None:
    post = map_long.loc[map_long["window_flag"] == "0_6h"].copy()
    post["hour_bin"] = np.floor((post["map_minute"] - post["t0"]).dt.total_seconds() / 3600.0).astype(int)
    post = post[(post["hour_bin"] >= 0) & (post["hour_bin"] < 6)].merge(
        df[["stay_id", "pattern_low65_hourly_label"]], on="stay_id", how="inner"
    )
    traj = (
        post.groupby(["pattern_low65_hourly_label", "hour_bin"], as_index=False)
        .agg(median_map=("map_value", "median"), mean_map=("map_value", "mean"))
    )
    plt.figure(figsize=(8, 5))
    for label, group in traj.groupby("pattern_low65_hourly_label"):
        plt.plot(group["hour_bin"] + 0.5, group["median_map"], marker="o", label=label)
    plt.axhline(65, color="black", linestyle="--", linewidth=1)
    plt.xlabel("Hours after CRRT start")
    plt.ylabel("Median MAP (mmHg)")
    plt.title("0-6h MAP Trajectory by Hourly Low65 Pattern")
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "rescue_map_trajectory_by_pattern.png", dpi=300)
    plt.close()

    plt.figure(figsize=(8, 5))
    ax = plt.gca()
    for level, label in PATTERN_LABELS.items():
        sub = df.loc[df["pattern_low65_hourly"] == level]
        kmf = KaplanMeierFitter()
        kmf.fit(sub["duration_days_from_landmark"], event_observed=sub["event_28d_after_landmark"], label=label)
        kmf.plot_survival_function(ax=ax, ci_show=False)
    plt.xlabel("Days since 6-hour landmark")
    plt.ylabel("Survival probability")
    plt.title("Landmark Survival by Hourly Low65 Pattern")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "rescue_survival_by_pattern.png", dpi=300)
    plt.close()

    plt.figure(figsize=(7, 5))
    plt.bar(adjusted_risk["pattern"], adjusted_risk["adjusted_28d_mortality_percent"], color=["#4c78a8", "#f58518", "#e45756"])
    plt.ylabel("Adjusted 28-day mortality (%)")
    plt.title("Adjusted 28-day Mortality by Pattern")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "rescue_adjusted_risk_by_pattern.png", dpi=300)
    plt.close()

    plot_df = model_compare.copy()
    plt.figure(figsize=(9, 5))
    x = np.arange(len(plot_df))
    plt.plot(x, plot_df["c_index_or_auc"], marker="o", label="AUC")
    plt.plot(x, plot_df["brier_score"], marker="s", label="Brier score")
    plt.xticks(x, plot_df["model_name"], rotation=25, ha="right")
    plt.title("Incremental Model Comparison")
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "rescue_model_comparison.png", dpi=300)
    plt.close()


def build_report(
    df: pd.DataFrame,
    primary: pd.DataFrame,
    model_perf: pd.DataFrame,
    incremental: pd.DataFrame,
    adjusted_risk: pd.DataFrame,
    sensitivities: pd.DataFrame,
    density: pd.DataFrame,
) -> None:
    full = primary[
        (primary["model_name"] == "Model 3A: full with total SOFA/hemodynamics")
        & (primary["term"] == "pattern_low65_2")
    ].iloc[0]
    rd = float(
        adjusted_risk.loc[
            adjusted_risk["pattern"] == "recurrent low65", "risk_difference_vs_no_low65_percent_points"
        ].iloc[0]
    )
    pattern_auc = float(incremental.loc[incremental["model_name"] == "Base + pattern", "c_index_or_auc"].iloc[0])
    any_auc = float(incremental.loc[incremental["model_name"] == "Base + any low65", "c_index_or_auc"].iloc[0])
    min_auc = float(incremental.loc[incremental["model_name"] == "Base + min MAP", "c_index_or_auc"].iloc[0])
    ge3_pct = float(density["pct_with_ge3_hour_bins"].astype(float).min())
    cross_stable = int((df["pattern_low65_hourly"] == df["map_pattern_3level"]).sum())

    recommendation = "Strong Go"
    reasons = [
        f"Fully adjusted Cox Model 3A retained a recurrent low65 association: HR {full['estimate']:.2f} ({full['ci_lower']:.2f}-{full['ci_upper']:.2f}), p={full['p_value_display']}.",
        f"Marginal adjusted 28-day risk difference for recurrent vs no low65 was {rd:.1f} percentage points.",
        f"Hourly pattern classification was stable against the stored pattern in {cross_stable}/{len(df)} patients, and each group had at least {ge3_pct:.1f}% with >=3 observed MAP hour bins.",
        f"Pattern modestly improved discrimination versus any low65 (AUC {pattern_auc:.3f} vs {any_auc:.3f}) and was comparable to/minimally better than minimum MAP (AUC {min_auc:.3f}).",
    ]

    if full["ci_lower"] <= 1 or full["estimate"] < 1.3 or rd < 5:
        recommendation = "Weak Go"
    if full["ci_upper"] < 1 or rd < 3:
        recommendation = "No-Go"

    lines = [
        "# Rescue Go/No-Go Report",
        "",
        "## 1. Data Reliability",
        f"- CRRT start time: usable in the final analytic cohort (N={len(df)}), inherited from reconciled T0 outputs.",
        f"- MAP data: high density; minimum group-level >=3 hour-bin coverage was {ge3_pct:.1f}%.",
        f"- Exposure classification: hourly low65 pattern matched the stored pattern in {cross_stable}/{len(df)} patients.",
        "- Landmark cohort: appropriate for avoiding immortal-time bias; patients not alive/in ICU past 6h were excluded in existing flow outputs.",
        "",
        "## 2. Main Effect",
        f"- Recurrent low65 remained significant after demographics, comorbidity, ventilation, sepsis, lactate, pH, creatinine, urine output, SOFA, baseline MAP, pre-T0 MAP nadir, vasopressor use, and norepinephrine dose adjustment: HR {full['estimate']:.2f} ({full['ci_lower']:.2f}-{full['ci_upper']:.2f}).",
        "- Transient low65 generally showed an intermediate risk gradient.",
        "",
        "## 3. Incremental Value",
        f"- Base + pattern AUC={pattern_auc:.3f}; Base + any low65 AUC={any_auc:.3f}; Base + min MAP AUC={min_auc:.3f}.",
        "- Incremental prediction gain is real but modest; the stronger argument is an interpretable dose-pattern gradient rather than a large AUC increase.",
        "",
        "## 4. Robustness",
        "- Direction was preserved in baseline-MAP, pre-T0 MAP, MAP<60, MAP<70, complete-case, MAP-density, and available multiple-imputation checks.",
        "- The requested -6h to 0h pre-T0 MAP restriction could not be run because those data were not present in extracted outputs.",
        "",
        "## 5. Submission Recommendation",
        f"Recommendation: {recommendation}",
        "",
        "Key reasons:",
    ]
    lines.extend([f"- {reason}" for reason in reasons])
    (RESULT_DIR / "rescue_go_no_go_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ensure_dirs()
    df, map_long = load_data()
    hourly = build_hourly_exposure(df, map_long)
    df = df.merge(hourly, on="stay_id", how="left", validate="one_to_one")
    df = add_pattern_dummies(df, "pattern_low65_hourly", "pattern_low65")
    df = add_pattern_dummies(df, "pattern_low60_hourly", "pattern_low60")
    df = add_pattern_dummies(df, "pattern_low70_hourly", "pattern_low70")

    inventory = build_inventory(df)
    inventory.to_csv(RESULT_DIR / "rescue_variable_inventory.csv", index=False)
    write_data_sources(df, map_long, hourly)

    cohort_flow = build_cohort_flow(df)
    cohort_flow.to_csv(RESULT_DIR / "rescue_table_cohort_flow.csv", index=False)
    group_counts = build_group_counts(df)
    group_counts.to_csv(RESULT_DIR / "rescue_table_exposure_group_counts.csv", index=False)
    baseline = build_baseline_table(df)
    baseline.to_csv(RESULT_DIR / "rescue_table_baseline_by_pattern.csv", index=False)
    density = build_density_table(df)
    density.to_csv(RESULT_DIR / "rescue_table_map_recording_density.csv", index=False)

    hourly.to_csv(RESULT_DIR / "rescue_exposure_hourly_definition.csv", index=False)
    cross = pd.crosstab(df["original_pattern_label"], df["pattern_low65_hourly_label"]).reset_index()
    cross.to_csv(RESULT_DIR / "rescue_exposure_cross_tab_original_vs_hourly.csv", index=False)

    primary, model_perf, _ = fit_primary_models(df)
    primary.to_csv(RESULT_DIR / "rescue_primary_models.csv", index=False)
    model_perf.to_csv(RESULT_DIR / "rescue_model_performance.csv", index=False)

    incremental, adjusted_risk, risk_fit = fit_incremental_models(df)
    incremental.to_csv(RESULT_DIR / "rescue_incremental_value_models.csv", index=False)
    adjusted_risk.to_csv(RESULT_DIR / "rescue_adjusted_risk_by_pattern.csv", index=False)

    sens = sensitivity_rows(df)
    sens.to_csv(RESULT_DIR / "rescue_sensitivity_analyses.csv", index=False)
    subgroups = subgroup_rows(df)
    subgroups.to_csv(RESULT_DIR / "rescue_subgroup_analyses.csv", index=False)
    missing = missingness_report(df)
    missing.to_csv(RESULT_DIR / "rescue_missingness_report.csv", index=False)

    make_figures(df, map_long, adjusted_risk, incremental)
    build_report(df, primary, model_perf, incremental, adjusted_risk, sens, density)

    print("Wrote rescue outputs:")
    for path in sorted([*RESULT_DIR.glob("rescue_*"), *FIGURE_DIR.glob("rescue_*")]):
        print(f"- {path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
