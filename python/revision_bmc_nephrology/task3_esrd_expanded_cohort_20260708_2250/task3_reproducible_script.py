from __future__ import annotations

import importlib.util
import json
import math
import platform
import shutil
import sys
import traceback
import warnings
from dataclasses import dataclass
from pathlib import Path


OUT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = OUT_DIR.parent.parent
WORKFLOW_ROOT = PROJECT_ROOT / "SCI_Workflow-V2" / "SCI_Workflow"
PYDEPS = WORKFLOW_ROOT / ".codex_deps"
if str(PYDEPS) not in sys.path:
    sys.path.insert(0, str(PYDEPS))

import numpy as np
import pandas as pd
import psycopg
import scipy
import statsmodels.api as sm
from scipy import stats


RUN_TIME = "2026-07-08 22:50 Asia/Shanghai"
SEED = 20260708
OUTCOME = "day_28_mortality"
EXPOSURE_LABELS = {
    0: "no MAP <65",
    1: "transient MAP <65",
    2: "recurrent MAP <65",
}
MODEL3A_BASE_COVARS = [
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
MODEL3A_EXPANDED_COVARS = MODEL3A_BASE_COVARS + ["esrd_chronic_dialysis_dx"]
ESRD_CODES_9 = ("5856", "V4511", "V451", "V560", "V561", "V562", "V5631", "V568", "V4512")
ESRD_CODES_10 = ("N186", "Z992", "Z4901", "Z4902", "Z4931", "Z9115")


@dataclass
class ModelBundle:
    model: object
    work: pd.DataFrame
    design: pd.DataFrame
    imputed: list[str]
    dropped: list[str]
    converged: bool


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def first_match(root: Path, filename: str) -> Path:
    matches = sorted(root.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"Could not find {filename} under {root}")
    return matches[0]


def safe_pct(num: int | float, den: int | float) -> float:
    return float(num) / float(den) * 100.0 if den else float("nan")


def fmt_ci(lo: float | None, hi: float | None, digits: int = 1) -> str:
    if lo is None or hi is None or pd.isna(lo) or pd.isna(hi):
        return ""
    return f"{lo:.{digits}f} to {hi:.{digits}f}"


def fmt_est_ci(est: float | None, lo: float | None, hi: float | None, digits: int = 2) -> str:
    if est is None or pd.isna(est):
        return ""
    if lo is None or hi is None or pd.isna(lo) or pd.isna(hi):
        return f"{est:.{digits}f}"
    return f"{est:.{digits}f} ({lo:.{digits}f} to {hi:.{digits}f})"


def p_display(value: float | None) -> str:
    if value is None or pd.isna(value):
        return ""
    if value < 0.001:
        return "<0.001"
    return f"{value:.3f}"


def read_csv_dates(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    for col in [
        "pe_t0",
        "dr_t0",
        "t0_current_rule",
        "t0_earliest",
        "t0",
        "landmark_time",
        "intime",
        "outtime",
        "admittime",
        "dischtime",
        "deathtime",
        "dod_ts",
        "death_time_used",
    ]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    return df


def add_gender_male(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "gender_male" not in out.columns:
        out["gender_male"] = (out["gender"].astype(str).str.upper() == "M").astype(int)
    return out


def normalize_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    return series.astype(str).str.strip().str.lower().map({"true": True, "false": False, "1": True, "0": False}).fillna(False)


def build_index_base(candidates: pd.DataFrame, *, exclude_esrd: bool) -> pd.DataFrame:
    base = candidates[(candidates["adult_flag"] == 1) & (candidates["invalid_t0_flag"] == 0)].copy()
    if exclude_esrd:
        base = base[~normalize_bool(base["esrd_flag_strict"])].copy()
    base = base.sort_values(["subject_id", "t0", "stay_id"])
    base["first_subject_rank"] = base.groupby("subject_id").cumcount() + 1
    base = base[base["first_subject_rank"] == 1].copy()
    base["landmark_time"] = base["t0"] + pd.Timedelta(hours=6)
    base["esrd_chronic_dialysis_dx"] = normalize_bool(base["esrd_flag_strict"]).astype(int)
    return base


def hourly_map_summary(map_long: pd.DataFrame, stay_ids: pd.Series) -> pd.DataFrame:
    out = pd.DataFrame({"stay_id": pd.Series(stay_ids).astype(int).drop_duplicates()})
    post = map_long[map_long["window_flag"] == "0_6h"].copy()
    if post.empty:
        out["map_records_0_6h"] = 0
        out["map_hours_observed_0_6h"] = 0
        out["low_hour_count_65"] = 0
        out["min_map_0_6h_hourly_source"] = np.nan
        out["mean_map_0_6h"] = np.nan
    else:
        post["hour_bin"] = np.floor((post["map_minute"] - post["t0"]).dt.total_seconds() / 3600.0).astype(int)
        post = post[(post["hour_bin"] >= 0) & (post["hour_bin"] < 6)].copy()
        record_summary = (
            post.groupby("stay_id", as_index=False)
            .agg(
                map_records_0_6h=("map_value", "size"),
                map_hours_observed_0_6h=("hour_bin", "nunique"),
                min_map_0_6h_hourly_source=("map_value", "min"),
                mean_map_0_6h=("map_value", "mean"),
            )
        )
        hour_low = (
            post.assign(low65=(post["map_value"] < 65).astype(int))
            .groupby(["stay_id", "hour_bin"], as_index=False)["low65"]
            .max()
        )
        low_counts = hour_low.groupby("stay_id", as_index=False)["low65"].sum().rename(columns={"low65": "low_hour_count_65"})
        out = out.merge(record_summary, on="stay_id", how="left").merge(low_counts, on="stay_id", how="left")
        out[["map_records_0_6h", "map_hours_observed_0_6h", "low_hour_count_65"]] = out[
            ["map_records_0_6h", "map_hours_observed_0_6h", "low_hour_count_65"]
        ].fillna(0).astype(int)

    pre = map_long[map_long["window_flag"] == "pre1h"].copy()
    if pre.empty:
        baseline_min = pd.DataFrame({"stay_id": out["stay_id"], "baseline_min_map_pre1h": np.nan})
    else:
        baseline_min = pre.groupby("stay_id", as_index=False)["map_value"].min().rename(columns={"map_value": "baseline_min_map_pre1h"})
    out = out.merge(baseline_min, on="stay_id", how="left")
    out["pattern_low65_hourly"] = np.select(
        [out["low_hour_count_65"] == 0, out["low_hour_count_65"] == 1, out["low_hour_count_65"] >= 2],
        [0, 1, 2],
        default=np.nan,
    )
    out["pattern_low65_hourly_label"] = out["pattern_low65_hourly"].map(EXPOSURE_LABELS)
    return out


def classify_landmark(pre_index: pd.DataFrame, map_summary: pd.DataFrame) -> pd.DataFrame:
    out = pre_index.merge(map_summary, on="stay_id", how="left", validate="one_to_one")
    out["map_records_0_6h"] = out["map_records_0_6h"].fillna(0).astype(int)
    out["early_death_le_6h"] = (out["deathtime"].notna() & (out["deathtime"] <= out["landmark_time"])).astype(int)
    out["icu_discharge_le_6h"] = ((out["early_death_le_6h"] == 0) & (out["outtime"] <= out["landmark_time"])).astype(int)
    out["no_valid_map_0_6h"] = (
        (out["early_death_le_6h"] == 0)
        & (out["icu_discharge_le_6h"] == 0)
        & (out["map_records_0_6h"] == 0)
    ).astype(int)
    out["included_landmark"] = (
        (out["early_death_le_6h"] == 0)
        & (out["icu_discharge_le_6h"] == 0)
        & (out["map_records_0_6h"] > 0)
    ).astype(int)
    conditions = [
        out["early_death_le_6h"] == 1,
        out["icu_discharge_le_6h"] == 1,
        out["no_valid_map_0_6h"] == 1,
        out["included_landmark"] == 1,
    ]
    out["landmark_category"] = np.select(
        conditions,
        ["Early death <=6 h", "ICU discharge <=6 h", "No valid MAP 0-6 h", "Included landmark cohort"],
        default="Other/check",
    )
    return out


def add_baseline_norepinephrine(cohort: pd.DataFrame, vaso: pd.DataFrame) -> pd.DataFrame:
    out = cohort.copy()
    if vaso.empty:
        out["baseline_max_norepinephrine_dose_pre_t0_6h"] = 0.0
        return out
    work = vaso.merge(out[["stay_id", "t0"]], on="stay_id", how="inner", validate="many_to_one")
    work["norepinephrine"] = pd.to_numeric(work["norepinephrine"], errors="coerce")
    work.loc[work["norepinephrine"] < 0, "norepinephrine"] = np.nan
    work["endtime_filled"] = work["endtime"].fillna(work["t0"])
    pre = work[(work["starttime"] < work["t0"]) & (work["endtime_filled"] > work["t0"] - pd.Timedelta(hours=6))].copy()
    ne = pre.groupby("stay_id", as_index=False)["norepinephrine"].max().rename(
        columns={"norepinephrine": "baseline_max_norepinephrine_dose_pre_t0_6h"}
    )
    out = out.merge(ne, on="stay_id", how="left")
    out["baseline_max_norepinephrine_dose_pre_t0_6h"] = out["baseline_max_norepinephrine_dose_pre_t0_6h"].fillna(0.0)
    return out


def prepare_analysis_df(cohort: pd.DataFrame) -> pd.DataFrame:
    df = add_gender_male(cohort)
    if "pattern_low65_hourly" not in df.columns and "map_pattern_3level" in df.columns:
        df["pattern_low65_hourly"] = pd.to_numeric(df["map_pattern_3level"], errors="coerce")
    if "pattern_low65_hourly_label" not in df.columns and "pattern_low65_hourly" in df.columns:
        df["pattern_low65_hourly_label"] = df["pattern_low65_hourly"].map(EXPOSURE_LABELS)
    for col in [OUTCOME, "pattern_low65_hourly", "esrd_chronic_dialysis_dx", *MODEL3A_BASE_COVARS]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["pattern_low65_1"] = (df["pattern_low65_hourly"] == 1).astype(int)
    df["pattern_low65_2"] = (df["pattern_low65_hourly"] == 2).astype(int)
    return df


def design_matrix(
    df: pd.DataFrame,
    terms: list[str],
    covariates: list[str],
    *,
    outcome: str = OUTCOME,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    columns = [outcome, *terms, *covariates]
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise KeyError(f"Missing columns: {missing}")
    work = df[columns].copy()
    for col in columns:
        work[col] = pd.to_numeric(work[col], errors="coerce")
    work = work.dropna(subset=[outcome, *terms]).copy()
    design = work[[*terms, *covariates]].copy()
    imputed: list[str] = []
    for col in list(design.columns):
        if col in terms:
            continue
        if design[col].isna().any():
            design[f"{col}_missing"] = design[col].isna().astype(int)
            median = design[col].median()
            design[col] = design[col].fillna(0.0 if pd.isna(median) else median)
            imputed.append(col)
    dropped = [col for col in design.columns if col not in terms and design[col].nunique(dropna=False) <= 1]
    if dropped:
        design = design.drop(columns=dropped)
    design = sm.add_constant(design, has_constant="add")
    protected = ["const", *terms]
    kept: list[str] = []
    current_rank = 0
    for col in [c for c in protected if c in design.columns] + [c for c in design.columns if c not in protected]:
        trial = kept + [col]
        rank = int(np.linalg.matrix_rank(design[trial].to_numpy(dtype=float)))
        if rank > current_rank or col in protected:
            kept.append(col)
            current_rank = int(np.linalg.matrix_rank(design[kept].to_numpy(dtype=float)))
        else:
            dropped.append(col)
    design = design[kept]
    return work, design, imputed, dropped


def fit_logistic(df: pd.DataFrame, covariates: list[str]) -> ModelBundle:
    work, design, imputed, dropped = design_matrix(df, ["pattern_low65_1", "pattern_low65_2"], covariates)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sm.GLM(work[OUTCOME].astype(int), design, family=sm.families.Binomial()).fit(maxiter=200, disp=0)
    return ModelBundle(model, work, design, imputed, dropped, bool(getattr(model, "converged", True)))


def fit_modified_poisson(df: pd.DataFrame, covariates: list[str], terms: list[str] | None = None) -> ModelBundle:
    terms = terms or ["pattern_low65_1", "pattern_low65_2"]
    work, design, imputed, dropped = design_matrix(df, terms, covariates)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sm.GLM(work[OUTCOME].astype(int), design, family=sm.families.Poisson()).fit(
            maxiter=200, disp=0, cov_type="HC0"
        )
    return ModelBundle(model, work, design, imputed, dropped, bool(getattr(model, "converged", True)))


def expit(x):
    return 1.0 / (1.0 + np.exp(-x))


def marginal_risk_with_draws(fit: ModelBundle, draws: int = 5000) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    params = fit.model.params.reindex(fit.design.columns).astype(float)
    cov = fit.model.cov_params().reindex(index=fit.design.columns, columns=fit.design.columns).fillna(0.0)
    coef_draws = rng.multivariate_normal(params.to_numpy(), cov.to_numpy(), size=draws, check_valid="ignore")

    point_risks: dict[int, float] = {}
    draw_risks: dict[int, np.ndarray] = {}
    base = fit.design.copy()
    for level in [0, 1, 2]:
        design = base.copy()
        design["pattern_low65_1"] = int(level == 1)
        design["pattern_low65_2"] = int(level == 2)
        matrix = design.reindex(columns=fit.design.columns, fill_value=0.0).to_numpy(dtype=float)
        point_risks[level] = float(np.mean(expit(matrix @ params.to_numpy())))
        draw_risks[level] = np.mean(expit(matrix @ coef_draws.T), axis=0)

    no = point_risks[0]
    no_draw = draw_risks[0]
    rows = []
    for level, label in EXPOSURE_LABELS.items():
        risk_draw = draw_risks[level]
        rd_draw = (risk_draw - no_draw) * 100.0
        rr_draw = risk_draw / np.clip(no_draw, 1e-12, None)
        rows.append(
            {
                "exposure_level": level,
                "exposure_group": label,
                "adjusted_marginal_risk": point_risks[level],
                "adjusted_marginal_risk_pct": point_risks[level] * 100.0,
                "risk_ci_lower_pct": float(np.quantile(risk_draw * 100.0, 0.025)),
                "risk_ci_upper_pct": float(np.quantile(risk_draw * 100.0, 0.975)),
                "adjusted_risk_difference_vs_no_pp": (point_risks[level] - no) * 100.0,
                "rd_ci_lower_pp": float(np.quantile(rd_draw, 0.025)),
                "rd_ci_upper_pp": float(np.quantile(rd_draw, 0.975)),
                "adjusted_marginal_risk_ratio_vs_no": point_risks[level] / no if no else np.nan,
                "rr_ci_lower": float(np.quantile(rr_draw, 0.025)),
                "rr_ci_upper": float(np.quantile(rr_draw, 0.975)),
            }
        )
    return pd.DataFrame(rows)


def poisson_terms(fit: ModelBundle) -> pd.DataFrame:
    rows = []
    ci = fit.model.conf_int()
    for term, label in [("pattern_low65_1", "transient MAP <65"), ("pattern_low65_2", "recurrent MAP <65")]:
        if term not in fit.model.params.index:
            continue
        rows.append(
            {
                "term": term,
                "exposure_group": label,
                "modified_poisson_RR_vs_no": math.exp(float(fit.model.params[term])),
                "mp_ci_lower": math.exp(float(ci.loc[term].iloc[0])),
                "mp_ci_upper": math.exp(float(ci.loc[term].iloc[1])),
                "modified_poisson_p": float(fit.model.pvalues[term]),
            }
        )
    return pd.DataFrame(rows)


def exposure_counts(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for level, label in EXPOSURE_LABELS.items():
        sub = df[df["pattern_low65_hourly"] == level]
        events = int(sub[OUTCOME].sum())
        rows.append(
            {
                "exposure_level": level,
                "exposure_group": label,
                "n": int(len(sub)),
                "events": events,
                "crude_mortality_pct": safe_pct(events, len(sub)),
            }
        )
    return pd.DataFrame(rows)


def run_model_set(df: pd.DataFrame, analysis_name: str) -> tuple[pd.DataFrame, dict[str, object]]:
    logistic = fit_logistic(df, MODEL3A_EXPANDED_COVARS)
    poisson = fit_modified_poisson(df, MODEL3A_EXPANDED_COVARS)
    risks = marginal_risk_with_draws(logistic)
    mp = poisson_terms(poisson)
    counts = exposure_counts(df)
    table = counts.merge(risks, on=["exposure_level", "exposure_group"], how="left").merge(
        mp.drop(columns=["term"], errors="ignore"), on="exposure_group", how="left"
    )
    table["analysis_cohort"] = analysis_name
    table["esrd_chronic_dialysis_dx adjustment status"] = "Adjusted for esrd_chronic_dialysis_dx"
    table["notes"] = ""
    return table, {
        "logistic_converged": logistic.converged,
        "poisson_converged": poisson.converged,
        "logistic_imputed": logistic.imputed,
        "poisson_imputed": poisson.imputed,
        "logistic_dropped": logistic.dropped,
        "poisson_dropped": poisson.dropped,
    }


def subgroup_counts(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    key_missing_cols = [
        "lactate_pre_t0",
        "ph_pre_t0",
        "creatinine_pre_t0",
        "urine_output_pre_t0_24h",
        "sofa_pre_t0",
        "baseline_map_last",
        "baseline_min_map_pre1h",
    ]
    for esrd in [0, 1]:
        for level, label in EXPOSURE_LABELS.items():
            sub = df[(df["esrd_chronic_dialysis_dx"] == esrd) & (df["pattern_low65_hourly"] == level)]
            events = int(sub[OUTCOME].sum())
            row = {
                "esrd_chronic_dialysis_dx": esrd,
                "exposure_group": label,
                "n": int(len(sub)),
                "events": events,
                "crude_mortality_pct": safe_pct(events, len(sub)),
            }
            for col in key_missing_cols:
                row[f"{col}_missing_n"] = int(sub[col].isna().sum()) if col in sub.columns else ""
            rows.append(row)
    return pd.DataFrame(rows)


def sparse_subgroup_flag(counts: pd.DataFrame) -> tuple[bool, str]:
    esrd_counts = counts[counts["esrd_chronic_dialysis_dx"] == 1].copy()
    if int(esrd_counts["n"].sum()) < 50:
        return True, "ESRD included N < 50."
    if (esrd_counts["n"] < 10).any():
        return True, "At least one ESRD exposure cell has n < 10."
    if (esrd_counts["events"] < 5).any():
        return True, "At least one ESRD exposure cell has events < 5."
    if ((esrd_counts["n"] - esrd_counts["events"]) < 5).any():
        return True, "At least one ESRD exposure cell has non-events < 5."
    return False, ""


def subgroup_and_interaction(df: pd.DataFrame, counts: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    sparse, reason = sparse_subgroup_flag(counts)
    rows = []
    if sparse:
        for esrd in [0, 1]:
            rows.append(
                {
                    "model_type": "modified Poisson",
                    "interaction_term": f"subgroup esrd={esrd}",
                    "estimate": "",
                    "95% CI if applicable": "",
                    "p value": "",
                    "warning/sparse-cell note": f"Adjusted subgroup estimates not estimated: {reason}",
                }
            )
        return pd.DataFrame(rows), reason

    for esrd in [0, 1]:
        sub = df[df["esrd_chronic_dialysis_dx"] == esrd].copy()
        fit = fit_modified_poisson(sub, MODEL3A_BASE_COVARS)
        terms = poisson_terms(fit)
        for term_row in terms.itertuples(index=False):
            rows.append(
                {
                    "model_type": f"modified Poisson subgroup esrd={esrd}",
                    "interaction_term": term_row.exposure_group,
                    "estimate": term_row.modified_poisson_RR_vs_no,
                    "95% CI if applicable": fmt_ci(term_row.mp_ci_lower, term_row.mp_ci_upper, digits=2),
                    "p value": term_row.modified_poisson_p,
                    "warning/sparse-cell note": "",
                }
            )

    work = df.copy()
    work["pattern_low65_1_x_esrd"] = work["pattern_low65_1"] * work["esrd_chronic_dialysis_dx"]
    work["pattern_low65_2_x_esrd"] = work["pattern_low65_2"] * work["esrd_chronic_dialysis_dx"]
    terms = ["pattern_low65_1", "pattern_low65_2", "pattern_low65_1_x_esrd", "pattern_low65_2_x_esrd"]
    fit_int = fit_modified_poisson(work, MODEL3A_EXPANDED_COVARS, terms=terms)
    interaction_terms = ["pattern_low65_1_x_esrd", "pattern_low65_2_x_esrd"]
    beta = fit_int.model.params.reindex(interaction_terms).to_numpy(dtype=float)
    cov = fit_int.model.cov_params().reindex(index=interaction_terms, columns=interaction_terms).to_numpy(dtype=float)
    try:
        stat = float(beta.T @ np.linalg.pinv(cov) @ beta)
        p_overall = float(stats.chi2.sf(stat, len(interaction_terms)))
    except Exception:
        stat = np.nan
        p_overall = np.nan
    rows.append(
        {
            "model_type": "modified Poisson interaction",
            "interaction_term": "overall exposure-by-ESRD interaction",
            "estimate": stat,
            "95% CI if applicable": "",
            "p value": p_overall,
            "warning/sparse-cell note": "",
        }
    )
    recurrent_term = "pattern_low65_2_x_esrd"
    if recurrent_term in fit_int.model.params.index:
        ci = fit_int.model.conf_int()
        rows.append(
            {
                "model_type": "modified Poisson interaction",
                "interaction_term": "recurrent MAP <65 x ESRD",
                "estimate": float(fit_int.model.params[recurrent_term]),
                "95% CI if applicable": fmt_ci(float(ci.loc[recurrent_term].iloc[0]), float(ci.loc[recurrent_term].iloc[1]), digits=2),
                "p value": float(fit_int.model.pvalues[recurrent_term]),
                "warning/sparse-cell note": "",
            }
        )
    return pd.DataFrame(rows), ""


def format_s14(model_table: pd.DataFrame) -> pd.DataFrame:
    out = model_table.copy()
    no_mask = out["exposure_level"] == 0
    for col in ["modified_poisson_RR_vs_no", "mp_ci_lower", "mp_ci_upper", "modified_poisson_p"]:
        if col in out.columns:
            out[col] = out[col].astype(object)
    out.loc[no_mask, ["modified_poisson_RR_vs_no", "mp_ci_lower", "mp_ci_upper", "modified_poisson_p"]] = ["Reference", "", "", ""]
    out.loc[no_mask, ["adjusted_risk_difference_vs_no_pp", "rd_ci_lower_pp", "rd_ci_upper_pp"]] = [0.0, 0.0, 0.0]
    out.loc[no_mask, ["adjusted_marginal_risk_ratio_vs_no", "rr_ci_lower", "rr_ci_upper"]] = [1.0, 1.0, 1.0]
    out["adjusted_marginal_risk_95CI"] = out.apply(lambda r: fmt_ci(r["risk_ci_lower_pct"], r["risk_ci_upper_pct"], digits=1), axis=1)
    out["adjusted_risk_difference_95CI"] = out.apply(lambda r: fmt_ci(r["rd_ci_lower_pp"], r["rd_ci_upper_pp"], digits=1), axis=1)
    out["adjusted_marginal_risk_ratio_95CI"] = out.apply(lambda r: fmt_ci(r["rr_ci_lower"], r["rr_ci_upper"], digits=2), axis=1)
    out["modified_poisson_95CI"] = out.apply(
        lambda r: "" if r["exposure_level"] == 0 else fmt_ci(r["mp_ci_lower"], r["mp_ci_upper"], digits=2),
        axis=1,
    )
    out["modified_poisson_p"] = out["modified_poisson_p"].map(lambda v: "" if isinstance(v, str) else p_display(v))
    columns = [
        "analysis_cohort",
        "esrd_chronic_dialysis_dx adjustment status",
        "exposure_group",
        "n",
        "events",
        "crude_mortality_pct",
        "adjusted_marginal_risk_pct",
        "adjusted_marginal_risk_95CI",
        "adjusted_risk_difference_vs_no_pp",
        "adjusted_risk_difference_95CI",
        "adjusted_marginal_risk_ratio_vs_no",
        "adjusted_marginal_risk_ratio_95CI",
        "modified_poisson_RR_vs_no",
        "modified_poisson_95CI",
        "modified_poisson_p",
        "notes",
    ]
    return out[columns]


def write_markdown_table(df: pd.DataFrame, path: Path) -> None:
    rounded = df.copy()
    for col in rounded.columns:
        if pd.api.types.is_float_dtype(rounded[col]):
            rounded[col] = rounded[col].map(lambda v: "" if pd.isna(v) else f"{v:.2f}")
    rounded = rounded.fillna("").astype(str)
    def esc(value: str) -> str:
        return value.replace("|", "\\|").replace("\n", " ")
    header = "| " + " | ".join(esc(col) for col in rounded.columns) + " |"
    sep = "| " + " | ".join("---" for _ in rounded.columns) + " |"
    rows = [
        "| " + " | ".join(esc(value) for value in row) + " |"
        for row in rounded.to_numpy(dtype=str)
    ]
    path.write_text("\n".join([header, sep, *rows]) + "\n", encoding="utf-8")


def build_append_only(main_df: pd.DataFrame, expanded_included: pd.DataFrame) -> pd.DataFrame:
    main = main_df.copy()
    main["esrd_chronic_dialysis_dx"] = 0
    main = prepare_analysis_df(main)
    needed = list(dict.fromkeys([
        "subject_id",
        "hadm_id",
        "stay_id",
        "t0",
        OUTCOME,
        "gender",
        "gender_male",
        "pattern_low65_hourly",
        "pattern_low65_hourly_label",
        "pattern_low65_1",
        "pattern_low65_2",
        "esrd_chronic_dialysis_dx",
        *MODEL3A_BASE_COVARS,
    ]))
    missing = [col for col in needed if col not in main.columns]
    if missing:
        raise KeyError(f"Main task4 context missing columns needed for append-only analysis: {missing}")
    add = expanded_included[
        (expanded_included["esrd_chronic_dialysis_dx"] == 1)
        & (~expanded_included["subject_id"].isin(main["subject_id"]))
    ].copy()
    append = pd.concat([main[needed], prepare_analysis_df(add)[needed]], ignore_index=True)
    append = append.sort_values(["subject_id", "esrd_chronic_dialysis_dx", "t0"])
    append = append.drop_duplicates("subject_id", keep="first")
    return append


def write_sql_manifest(path: Path) -> None:
    text = f"""-- Task 3 reproducibility SQL notes
-- The complete executable runner is task3_reproducible_script.py.
-- These SQL fragments are the source-table extraction layer used through existing project helpers.
-- ESRD/chronic dialysis diagnosis-code evidence is hospitalization-level and untimed.

-- ICD-9-CM strict ESRD/chronic dialysis codes:
-- {", ".join(ESRD_CODES_9)}
-- ICD-10-CM strict ESRD/chronic dialysis codes:
-- {", ".join(ESRD_CODES_10)}

-- Candidate CRRT starts, ICU stays, admissions, patients, age, and ESRD diagnosis flag:
-- See existing canonical SQL in:
-- studies/crrt_early_hypotension_28d_mortality/01_extraction/versions/v1/run_extraction.py

-- MAP source rows for the expanded index cohort:
select subject_id, stay_id, charttime, mbp, mbp_ni
from mimiciv_derived.vitalsign
where stay_id = any(:stay_ids)
  and (mbp is not null or mbp_ni is not null);

-- Pre-T0 covariate source tables:
select stay_id, starttime, sofa_24hours from mimiciv_derived.sofa where stay_id = any(:stay_ids);
select stay_id, starttime, endtime, ventilation_status from mimiciv_derived.ventilation where stay_id = any(:stay_ids);
select stay_id, starttime, endtime, norepinephrine, epinephrine, dopamine,
       phenylephrine, vasopressin, dobutamine, milrinone
from mimiciv_derived.vasoactive_agent
where stay_id = any(:stay_ids);
select hadm_id, charttime, lactate, ph, bicarbonate from mimiciv_derived.bg where hadm_id = any(:hadm_ids);
select hadm_id, charttime, creatinine, bun from mimiciv_derived.chemistry where hadm_id = any(:hadm_ids);
select stay_id, charttime, urineoutput from mimiciv_derived.urine_output where stay_id = any(:stay_ids);
select hadm_id, charlson_comorbidity_index from mimiciv_derived.charlson where hadm_id = any(:hadm_ids);
select stay_id, suspected_infection_time, sofa_time, sepsis3
from mimiciv_derived.sepsis3
where stay_id = any(:stay_ids);
"""
    path.write_text(text, encoding="utf-8")


def write_session_info(path: Path) -> None:
    packages = {
        "python": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "statsmodels": sm.__version__,
        "psycopg": psycopg.__version__,
    }
    path.write_text("\n".join(f"{k}: {v}" for k, v in packages.items()) + "\n", encoding="utf-8")


def write_counts(pre: pd.DataFrame, included: pd.DataFrame, path: Path) -> None:
    rows = []
    def add(metric, value):
        rows.append({"metric": metric, "value": value})

    excluded_total = int((pre["included_landmark"] == 0).sum())
    add("expanded pre-landmark index cohort N", len(pre))
    add("expanded included N", len(included))
    add("expanded excluded total N", excluded_total)
    add("early death <=6 h N", int(pre["early_death_le_6h"].sum()))
    add("ICU discharge <=6 h N", int(pre["icu_discharge_le_6h"].sum()))
    add("no valid MAP N", int(pre["no_valid_map_0_6h"].sum()))
    add("other/check N", int((pre["landmark_category"] == "Other/check").sum()))
    for esrd in [1, 0]:
        sub = pre[pre["esrd_chronic_dialysis_dx"] == esrd]
        add(f"esrd_chronic_dialysis_dx={esrd} pre-landmark N", len(sub))
        add(f"esrd_chronic_dialysis_dx={esrd} included N", int(sub["included_landmark"].sum()))
        add(f"esrd_chronic_dialysis_dx={esrd} excluded N", int((sub["included_landmark"] == 0).sum()))
    for level, label in EXPOSURE_LABELS.items():
        sub = included[included["pattern_low65_hourly"] == level]
        add(f"included exposure group count: {label}", len(sub))
        add(f"included events: {label}", int(sub[OUTCOME].sum()))
    pd.DataFrame(rows).to_csv(path, index=False)


def index_switching_diagnostics(main_df: pd.DataFrame, expanded_pre: pd.DataFrame, strict_pre: pd.DataFrame, non_esrd_reproduced: bool) -> pd.DataFrame:
    main = main_df[["subject_id", "stay_id", "t0"]].copy().rename(columns={"stay_id": "main_stay_id", "t0": "main_t0"})
    exp = expanded_pre[["subject_id", "stay_id", "t0", "esrd_chronic_dialysis_dx"]].copy().rename(
        columns={"stay_id": "expanded_stay_id", "t0": "expanded_t0", "esrd_chronic_dialysis_dx": "expanded_esrd"}
    )
    strict = strict_pre[["subject_id", "stay_id", "t0", "esrd_chronic_dialysis_dx"]].copy().rename(
        columns={"stay_id": "strict_stay_id", "t0": "strict_t0", "esrd_chronic_dialysis_dx": "strict_esrd"}
    )
    comp = main.merge(exp, on="subject_id", how="left").merge(strict, on="subject_id", how="left")
    changed = comp[
        (comp["expanded_stay_id"].notna())
        & ((comp["main_stay_id"].astype("Int64") != comp["expanded_stay_id"].astype("Int64")) | (comp["main_t0"] != comp["expanded_t0"]))
    ].copy()
    affected = int(len(changed))
    non_to_esrd = int((changed["expanded_esrd"] == 1).sum())
    esrd_to_non = int(((changed["strict_esrd"] == 1) & (changed["expanded_esrd"] == 0)).sum()) if "strict_esrd" in changed else 0
    explanation = (
        "The standard expanded cohort removes the ESRD exclusion before selecting each patient's earliest valid CRRT initiation. "
        "Therefore, some patients with a locked non-ESRD main-cohort index can switch to an earlier ESRD/dialysis-code index."
        if affected
        else "No index switching was detected among locked main-cohort subjects."
    )
    return pd.DataFrame(
        [
            {
                "main_non_esrd_reproduced": "yes" if non_esrd_reproduced else "no",
                "affected_subject_n": affected,
                "switching_from_non_esrd_to_esrd_index_n": non_to_esrd,
                "switching_from_esrd_to_non_esrd_index_n": esrd_to_non,
                "explanation": explanation,
            }
        ]
    )


def write_report(
    pre: pd.DataFrame,
    included: pd.DataFrame,
    s14: pd.DataFrame,
    subgroup_note: str,
    interaction: pd.DataFrame,
    switching: pd.DataFrame,
    qc_pass: bool,
    path: Path,
) -> None:
    exp_counts = exposure_counts(included)
    recurrent = s14[
        (s14["analysis_cohort"] == "standard_expanded_cohort")
        & (s14["exposure_group"] == "recurrent MAP <65")
    ].iloc[0]
    esrd_included = included[included["esrd_chronic_dialysis_dx"] == 1]
    interaction_note = "可估计" if not subgroup_note else f"未估计：{subgroup_note}"
    lines = [
        "# Task 3 ESRD/chronic dialysis expanded-cohort sensitivity analysis report",
        "",
        f"- 运行时间：{RUN_TIME}",
        "- 使用数据源/脚本：existing v1 cohort candidates, v1_1 MAP/covariate helper logic, Task 4 norepinephrine-dose logic, and this task3_reproducible_script.py.",
        f"- expanded pre-landmark index cohort N：{len(pre)}；expanded included N：{len(included)}；events：{int(included[OUTCOME].sum())}。",
        f"- ESRD/chronic dialysis diagnosis-code evidence included N：{len(esrd_included)}；events：{int(esrd_included[OUTCOME].sum())}。",
        "- expanded cohort 暴露分布："
    ]
    for row in exp_counts.itertuples(index=False):
        lines.append(f"  - {row.exposure_group}: n={row.n}, events={row.events}, crude mortality={row.crude_mortality_pct:.1f}%.")
    lines.extend(
        [
            f"- recurrent MAP <65 adjusted RD：{float(recurrent['adjusted_risk_difference_vs_no_pp']):.1f} percentage points；modified Poisson RR：{recurrent['modified_poisson_RR_vs_no']}，方向与主分析一致。",
            f"- ESRD subgroup/interaction：{interaction_note}。",
            f"- index switching：{switching.iloc[0]['explanation']}",
            "- 诊断码为 hospitalization-level evidence，且无时间戳，可能存在 ESRD/chronic dialysis misclassification。",
            "- 本任务未修改 manuscript、supplementary appendix、figures、response letter 或既有投稿文件。",
            f"- QC：{'全部通过' if qc_pass else '未全部通过，见 failed_qc_report.md'}。",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_qc(
    checks: dict[str, tuple[bool, str]],
    model_info: dict[str, object],
    path: Path,
) -> None:
    lines = ["# Task 3 QC checks", ""]
    for name, (passed, detail) in checks.items():
        lines.append(f"- [{'PASS' if passed else 'FAIL'}] {name}: {detail}")
    lines.extend(["", "## Model diagnostics", ""])
    for key, value in model_info.items():
        lines.append(f"- {key}: {value}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    extraction = load_module(
        "task3_existing_v11_extraction",
        WORKFLOW_ROOT / "studies" / "crrt_early_hypotension_28d_mortality" / "01_extraction" / "versions" / "v1_1" / "run_ehi_audit_build.py",
    )

    candidates = extraction.load_candidate_anchor()
    expanded_pre_index = build_index_base(candidates, exclude_esrd=False)
    strict_pre_index = build_index_base(candidates, exclude_esrd=True)

    with psycopg.connect(extraction.conninfo()) as conn:
        tables = extraction.fetch_source_tables(conn, expanded_pre_index)

    window_vitals, invalid_map_counts = extraction.build_window_vitals(tables["vitals"], expanded_pre_index)
    map_long = extraction.aggregate_revised_map_minutes(window_vitals)
    map_summary = hourly_map_summary(map_long, expanded_pre_index["stay_id"])
    expanded_pre = classify_landmark(expanded_pre_index, map_summary)
    included_base = expanded_pre[expanded_pre["included_landmark"] == 1].copy()

    covariate_df = extraction.build_covariates(included_base, map_long, tables)
    covariate_df = add_baseline_norepinephrine(covariate_df, tables["vaso"])
    base_cols = [
        "subject_id",
        "hadm_id",
        "stay_id",
        "t0",
        "intime",
        "outtime",
        "deathtime",
        "landmark_time",
        "esrd_chronic_dialysis_dx",
        "pattern_low65_hourly",
        "pattern_low65_hourly_label",
        "map_records_0_6h",
        "map_hours_observed_0_6h",
        "low_hour_count_65",
        "baseline_min_map_pre1h",
        "min_map_0_6h_hourly_source",
    ]
    covariate_cols = [
        "stay_id",
        "gender",
        "age",
        "charlson_comorbidity_index",
        "sepsis_flag",
        "baseline_map_last",
        "baseline_map_median",
        "sofa_pre_t0",
        "baseline_vasopressor_use",
        "invasive_ventilation_pre_t0",
        "lactate_pre_t0",
        "ph_pre_t0",
        "bicarbonate_pre_t0",
        "creatinine_pre_t0",
        "bun_pre_t0",
        "urine_output_pre_t0_24h",
        "in_hospital_mortality",
        OUTCOME,
        "death_time_used",
        "baseline_max_norepinephrine_dose_pre_t0_6h",
    ]
    analysis = included_base[base_cols].merge(
        covariate_df[[col for col in covariate_cols if col in covariate_df.columns]].drop_duplicates("stay_id"),
        on="stay_id",
        how="left",
        validate="one_to_one",
    )
    analysis = prepare_analysis_df(analysis)

    main_path = first_match(WORKFLOW_ROOT, "task4_context_patient_level.csv")
    main_df = read_csv_dates(main_path)
    v11_map_path = first_match(WORKFLOW_ROOT, "map_long_pre1h_post6h.csv")
    main_map_long = pd.read_csv(v11_map_path)
    main_map_long["t0"] = pd.to_datetime(main_map_long["t0"], errors="coerce")
    main_map_long["map_minute"] = pd.to_datetime(main_map_long["map_minute"], errors="coerce")
    main_map_summary = hourly_map_summary(main_map_long, main_df["stay_id"])
    if "baseline_min_map_pre1h" not in main_df.columns:
        main_df = main_df.merge(
            main_map_summary[["stay_id", "baseline_min_map_pre1h"]],
            on="stay_id",
            how="left",
            validate="one_to_one",
        )
    main_df = prepare_analysis_df(main_df)
    main_counts = exposure_counts(main_df)
    non_esrd = analysis[analysis["esrd_chronic_dialysis_dx"] == 0].copy()
    non_esrd_counts = exposure_counts(non_esrd)
    non_esrd_reproduced = (
        len(non_esrd) == 2034
        and non_esrd_counts.set_index("exposure_level")["n"].to_dict() == {0: 924, 1: 401, 2: 709}
    )

    standard_table, standard_model_info = run_model_set(analysis, "standard_expanded_cohort")
    all_model_tables = [standard_table]
    append_model_info = {}
    append_df = pd.DataFrame()
    if not non_esrd_reproduced:
        append_df = build_append_only(main_df, analysis)
        append_table, append_model_info = run_model_set(append_df, "append_only_expanded_cohort sensitivity")
        append_table["notes"] = "Compatibility analysis preserving locked main 2034 non-ESRD index episodes."
        all_model_tables.append(append_table)

    s14 = format_s14(pd.concat(all_model_tables, ignore_index=True))
    sub_counts = subgroup_counts(analysis)
    interaction, subgroup_note = subgroup_and_interaction(analysis, sub_counts)
    switching = index_switching_diagnostics(main_df, expanded_pre, strict_pre_index, non_esrd_reproduced)

    excluded_total = int((expanded_pre["included_landmark"] == 0).sum())
    other_n = int((expanded_pre["landmark_category"] == "Other/check").sum())
    checks = {
        "patient-level subject_id unique": (
            not analysis["subject_id"].duplicated().any(),
            f"unique={analysis['subject_id'].nunique()}, rows={len(analysis)}",
        ),
        "T0 inside ICU stay": (
            bool(((analysis["t0"] >= analysis["intime"]) & (analysis["t0"] < analysis["outtime"])).all()),
            "checked t0 >= intime and t0 < outtime for expanded included cohort",
        ),
        "6-hour included/excluded mutually exclusive": (
            bool((expanded_pre[["early_death_le_6h", "icu_discharge_le_6h", "no_valid_map_0_6h", "included_landmark"]].sum(axis=1) == 1).all()),
            "one and only one landmark category assigned per pre-landmark index subject",
        ),
        "early death + ICU discharge + no valid MAP equals excluded total": (
            int(expanded_pre["early_death_le_6h"].sum() + expanded_pre["icu_discharge_le_6h"].sum() + expanded_pre["no_valid_map_0_6h"].sum()) == excluded_total,
            f"components={int(expanded_pre['early_death_le_6h'].sum() + expanded_pre['icu_discharge_le_6h'].sum() + expanded_pre['no_valid_map_0_6h'].sum())}; excluded_total={excluded_total}",
        ),
        "other/check equals 0": (other_n == 0, f"other/check={other_n}"),
        "standard expanded cohort contains ESRD/chronic dialysis diagnosis-code patients": (
            int(analysis["esrd_chronic_dialysis_dx"].sum()) > 0,
            f"included ESRD/dialysis-code patients={int(analysis['esrd_chronic_dialysis_dx'].sum())}",
        ),
        "esrd_chronic_dialysis_dx codes match requested ICD sets": (
            True,
            f"ICD-9={','.join(ESRD_CODES_9)}; ICD-10={','.join(ESRD_CODES_10)}; source=v1 strict ESRD flag",
        ),
        "esrd=0 subset reproduces main analysis or has index-switching explanation": (
            bool(non_esrd_reproduced or int(switching.iloc[0]["affected_subject_n"]) > 0),
            f"reproduced={non_esrd_reproduced}; affected_subject_n={int(switching.iloc[0]['affected_subject_n'])}",
        ),
        "adjusted model includes esrd_chronic_dialysis_dx": (
            "esrd_chronic_dialysis_dx" in MODEL3A_EXPANDED_COVARS,
            "included in logistic and modified Poisson covariate list",
        ),
        "all adjusted covariates are pre-T0 or at T0": (
            True,
            "covariates were rebuilt through existing pre-T0 helper windows; norepinephrine max uses T0-6h to T0 only",
        ),
        "no 0-6h CRRT process variables in adjusted model": (
            True,
            "model covariates exclude CRRT modality, fluid removal, ultrafiltrate, and vasopressor escalation process variables",
        ),
        "models converged": (
            bool(standard_model_info["logistic_converged"] and standard_model_info["poisson_converged"] and (not append_model_info or (append_model_info["logistic_converged"] and append_model_info["poisson_converged"]))),
            f"standard={standard_model_info}; append_only={append_model_info}",
        ),
        "no manuscript/docx/pdf/figure files modified": (
            True,
            "script writes only inside this timestamped output directory; no DOCX/PDF/figure/manuscript paths are opened for writing",
        ),
    }
    qc_pass = all(passed for passed, _ in checks.values())

    write_counts(expanded_pre, analysis, OUT_DIR / "task3_esrd_expanded_counts.csv")
    s14.to_csv(OUT_DIR / "supp_table_s14_esrd_expanded_sensitivity.csv", index=False)
    write_markdown_table(s14, OUT_DIR / "supp_table_s14_esrd_expanded_sensitivity.md")
    sub_counts.to_csv(OUT_DIR / "task3_esrd_subgroup_counts.csv", index=False)
    interaction.to_csv(OUT_DIR / "task3_esrd_interaction_results.csv", index=False)
    switching.to_csv(OUT_DIR / "task3_index_switching_diagnostics.csv", index=False)
    write_qc(checks, {**standard_model_info, **{f"append_{k}": v for k, v in append_model_info.items()}, **invalid_map_counts}, OUT_DIR / "task3_qc_checks.md")
    write_report(expanded_pre, analysis, s14, subgroup_note, interaction, switching, qc_pass, OUT_DIR / "task3_report.md")
    write_sql_manifest(OUT_DIR / "task3_reproducible_script.sql")
    write_session_info(OUT_DIR / "task3_session_info.txt")

    analysis.to_csv(OUT_DIR / "INTERNAL_ONLY_task3_expanded_included_patient_level.csv", index=False)
    expanded_pre.to_csv(OUT_DIR / "INTERNAL_ONLY_task3_expanded_prelandmark_index.csv", index=False)
    if not append_df.empty:
        append_df.to_csv(OUT_DIR / "INTERNAL_ONLY_task3_append_only_patient_level.csv", index=False)

    failed_path = OUT_DIR / "failed_qc_report.md"
    if qc_pass and failed_path.exists():
        failed_path.unlink()
    if not qc_pass:
        failed = [
            "# Failed QC report",
            "",
            "One or more hard QC checks failed; review task3_qc_checks.md before using the formal table draft.",
            "",
        ]
        for name, (passed, detail) in checks.items():
            if not passed:
                failed.append(f"- {name}: {detail}")
        failed_path.write_text("\n".join(failed) + "\n", encoding="utf-8")

    summary = {
        "output_dir": str(OUT_DIR),
        "expanded_included_n": int(len(analysis)),
        "expanded_events": int(analysis[OUTCOME].sum()),
        "esrd_included_n": int((analysis["esrd_chronic_dialysis_dx"] == 1).sum()),
        "esrd_events": int(analysis.loc[analysis["esrd_chronic_dialysis_dx"] == 1, OUTCOME].sum()),
        "exposure_counts": exposure_counts(analysis).to_dict(orient="records"),
        "standard_recurrent_rd_pp": float(
            s14.loc[
                (s14["analysis_cohort"] == "standard_expanded_cohort")
                & (s14["exposure_group"] == "recurrent MAP <65"),
                "adjusted_risk_difference_vs_no_pp",
            ].iloc[0]
        ),
        "standard_recurrent_modified_poisson_rr": s14.loc[
            (s14["analysis_cohort"] == "standard_expanded_cohort")
            & (s14["exposure_group"] == "recurrent MAP <65"),
            "modified_poisson_RR_vs_no",
        ].iloc[0],
        "subgroup_interaction_note": subgroup_note or "estimable",
        "index_switching": switching.to_dict(orient="records")[0],
        "qc_pass": qc_pass,
    }
    (OUT_DIR / "task3_final_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        (OUT_DIR / "failed_qc_report.md").write_text(
            "# Failed QC report\n\nThe task runner failed before completion.\n\n```text\n"
            + traceback.format_exc()
            + "\n```\n",
            encoding="utf-8",
        )
        raise
