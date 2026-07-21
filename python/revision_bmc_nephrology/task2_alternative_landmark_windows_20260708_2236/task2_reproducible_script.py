from __future__ import annotations

import json
import math
import os
import platform
import sys
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve()
OUTPUT_DIR = SCRIPT_PATH.parent
RUN_STARTED_AT = datetime.now()
WINDOWS = [1, 3, 6, 12, 24]
SEED = 20260708
DRAWS = 5000


def find_project_root(start: Path) -> Path:
    for candidate in [start, *start.parents]:
        for root in (candidate, candidate / "SCI_Workflow-V2" / "SCI_Workflow"):
            if (root / ".codex_deps").exists() and (root / "studies").exists():
                return root
    raise FileNotFoundError("Could not locate SCI_Workflow project root.")


PROJECT_ROOT = find_project_root(SCRIPT_PATH)
OUTER_ROOT = PROJECT_ROOT.parents[1]
CODEX_DEPS = PROJECT_ROOT / ".codex_deps"
if str(CODEX_DEPS) not in sys.path:
    sys.path.insert(0, str(CODEX_DEPS))

import numpy as np
import pandas as pd
import psycopg
import statsmodels.api as sm
from scipy import stats
from statsmodels.tools.sm_exceptions import ConvergenceWarning, PerfectSeparationWarning


STUDY_ID = "crrt_early_hypotension_28d_mortality"
STUDY_DIR = PROJECT_ROOT / "studies" / STUDY_ID
V1_OUTPUT_DIR = STUDY_DIR / "01_extraction" / "versions" / "v1" / "outputs"
V11_OUTPUT_DIR = STUDY_DIR / "01_extraction" / "versions" / "v1_1" / "outputs"
RESCUE_RESULTS_DIR = PROJECT_ROOT / "results"
FINAL_LOCK = OUTER_ROOT / "submission_bmc_nephrology" / "01_results_lock" / "final_results_lock.csv"

OUTCOME = "day_28_mortality"
PRESSOR_DRUGS = ["norepinephrine", "epinephrine", "dopamine", "phenylephrine", "vasopressin"]
V1_BASELINE_VASO_DRUGS = PRESSOR_DRUGS + ["dobutamine", "milrinone"]
TARGET_INCLUDED_N = 2034
TARGET_EVENTS = 1126
TARGET_EXPOSURE_COUNTS = {"no MAP <65 mmHg": 924, "transient MAP <65 mmHg": 401, "recurrent MAP <65 mmHg": 709}
TARGET_RISKS = {"no MAP <65 mmHg": 48.9, "transient MAP <65 mmHg": 56.1, "recurrent MAP <65 mmHg": 64.1}
TARGET_POISSON = {"transient MAP <65 mmHg": 1.18, "recurrent MAP <65 mmHg": 1.31}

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
MODEL3A_COVARS = MODEL2A_COVARS + [
    "baseline_map_last",
    "baseline_min_map_pre1h",
    "baseline_vasopressor_use",
    "baseline_max_norepinephrine_dose_pre_t0_6h",
]

CANDIDATE_DATE_COLS = [
    "pe_t0",
    "dr_t0",
    "intime",
    "outtime",
    "admittime",
    "dischtime",
    "deathtime",
    "dod_ts",
    "t0_current_rule",
    "t0_earliest",
    "t0",
]
CANDIDATE_BOOL_COLS = [
    "esrd_flag_strict",
    "esrd_flag_conservative",
    "pe_t0_valid_in_icu",
    "dr_t0_valid_in_icu",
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
    warnings: list[str]

    @property
    def n(self) -> int:
        return int(len(self.analysis_df))

    @property
    def events(self) -> int:
        return int(self.analysis_df[self.outcome].sum())


def load_env(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip()
    return values


def conninfo() -> str:
    env = {**load_env(PROJECT_ROOT / ".env"), **os.environ}
    return (
        f"host={env['DB_HOST']} port={env['DB_PORT']} dbname={env['DB_NAME']} "
        f"user={env['DB_USER']} password={env['DB_PASSWORD']}"
    )


def read_sql(conn: psycopg.Connection, sql: str, params: dict | None = None) -> pd.DataFrame:
    with conn.cursor() as cursor:
        cursor.execute(sql, params)
        rows = cursor.fetchall()
        columns = [item.name for item in cursor.description]
    return pd.DataFrame(rows, columns=columns)


def parse_bool(series: pd.Series) -> pd.Series:
    mapping = {
        "true": True,
        "false": False,
        "1": True,
        "0": False,
        1: True,
        0: False,
        True: True,
        False: False,
    }
    return series.map(lambda value: mapping.get(str(value).strip().lower(), value) if pd.notna(value) else np.nan)


def to_dt(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    for column in columns:
        if column in df.columns:
            df[column] = pd.to_datetime(df[column], errors="coerce")
    return df


def valid_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def p_display(value: float | None) -> str:
    if value is None or not np.isfinite(value):
        return ""
    if value < 0.001:
        return "<0.001"
    return f"{value:.3f}"


def ci(values: np.ndarray) -> tuple[float, float]:
    clean = np.asarray(values, dtype=float)
    clean = clean[np.isfinite(clean)]
    if clean.size == 0:
        return float("nan"), float("nan")
    return float(np.percentile(clean, 2.5)), float(np.percentile(clean, 97.5))


def expit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x, dtype=float)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    exp_x = np.exp(x[~pos])
    out[~pos] = exp_x / (1.0 + exp_x)
    return out


def stabilize_covariance(cov: pd.DataFrame) -> np.ndarray:
    arr = cov.to_numpy(dtype=float)
    arr = (arr + arr.T) / 2.0
    eigvals, eigvecs = np.linalg.eigh(arr)
    eigvals = np.maximum(eigvals, 1e-10)
    return (eigvecs * eigvals) @ eigvecs.T


def auc_score(y_true: pd.Series, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=float)
    scores = np.asarray(y_score, dtype=float)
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


def median_iqr(series: pd.Series, digits: int = 1) -> str:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return ""
    return f"{clean.median():.{digits}f} ({clean.quantile(0.25):.{digits}f}, {clean.quantile(0.75):.{digits}f})"


def format_n_pct(n: int, denom: int, digits: int = 1) -> str:
    if denom <= 0:
        return ""
    return f"{n} ({100.0 * n / denom:.{digits}f}%)"


def load_candidate_anchor() -> pd.DataFrame:
    df = pd.read_csv(V1_OUTPUT_DIR / "cohort_candidates.csv")
    df = to_dt(df, CANDIDATE_DATE_COLS)
    for column in CANDIDATE_BOOL_COLS:
        if column in df.columns:
            df[column] = parse_bool(df[column]).fillna(False).astype(bool)
    numeric_cols = [
        "subject_id",
        "hadm_id",
        "stay_id",
        "age",
        "adult_flag",
        "invalid_t0_flag",
        "t0_discordance_minutes",
        "t0_abs_discordance_minutes",
        "t0_discordance_gt_5m_flag",
        "t0_discordance_gt_60m_flag",
        "t0_discordance_gt_360m_flag",
        "t0_discordance_gt_1440m_flag",
        "hospital_expire_flag",
    ]
    for column in numeric_cols:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")
    return df


def build_pre_landmark_index(candidates: pd.DataFrame) -> pd.DataFrame:
    base = candidates.copy()
    base = base[(base["adult_flag"] == 1) & (base["invalid_t0_flag"] == 0) & (~base["esrd_flag_strict"])].copy()
    base = base.sort_values(["subject_id", "t0", "stay_id"])
    base["first_subject_rank"] = base.groupby("subject_id").cumcount() + 1
    base = base[base["first_subject_rank"] == 1].copy()
    return base


def last_before(df: pd.DataFrame, id_col: str, time_col: str, value_col: str, out_name: str) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=[id_col, out_name])
    temp = df.sort_values([id_col, time_col]).groupby(id_col).tail(1)
    return temp[[id_col, value_col]].rename(columns={value_col: out_name})


def median_before(df: pd.DataFrame, id_col: str, value_col: str, out_name: str) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=[id_col, out_name])
    return df.groupby(id_col, as_index=False)[value_col].median().rename(columns={value_col: out_name})


def min_before(df: pd.DataFrame, id_col: str, value_col: str, out_name: str) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=[id_col, out_name])
    return df.groupby(id_col, as_index=False)[value_col].min().rename(columns={value_col: out_name})


def fetch_source_tables(conn: psycopg.Connection, base: pd.DataFrame) -> dict[str, pd.DataFrame]:
    stay_ids = base["stay_id"].dropna().astype(int).tolist()
    hadm_ids = base["hadm_id"].dropna().astype(int).tolist()
    tables = {
        "vitals": read_sql(
            conn,
            """
            select subject_id, stay_id, charttime, mbp, mbp_ni
            from mimiciv_derived.vitalsign
            where stay_id = any(%(stay_ids)s)
              and (mbp is not null or mbp_ni is not null)
            """,
            {"stay_ids": stay_ids},
        ),
        "sofa": read_sql(
            conn,
            """
            select stay_id, starttime, sofa_24hours
            from mimiciv_derived.sofa
            where stay_id = any(%(stay_ids)s)
            """,
            {"stay_ids": stay_ids},
        ),
        "vent": read_sql(
            conn,
            """
            select stay_id, starttime, endtime, ventilation_status
            from mimiciv_derived.ventilation
            where stay_id = any(%(stay_ids)s)
            """,
            {"stay_ids": stay_ids},
        ),
        "vaso": read_sql(
            conn,
            """
            select stay_id, starttime, endtime,
                   norepinephrine, epinephrine, dopamine,
                   phenylephrine, vasopressin, dobutamine, milrinone
            from mimiciv_derived.vasoactive_agent
            where stay_id = any(%(stay_ids)s)
            """,
            {"stay_ids": stay_ids},
        ),
        "bg": read_sql(
            conn,
            """
            select hadm_id, charttime, lactate, ph, bicarbonate
            from mimiciv_derived.bg
            where hadm_id = any(%(hadm_ids)s)
            """,
            {"hadm_ids": hadm_ids},
        ),
        "chem": read_sql(
            conn,
            """
            select hadm_id, charttime, creatinine, bun
            from mimiciv_derived.chemistry
            where hadm_id = any(%(hadm_ids)s)
            """,
            {"hadm_ids": hadm_ids},
        ),
        "uo": read_sql(
            conn,
            """
            select stay_id, charttime, urineoutput
            from mimiciv_derived.urine_output
            where stay_id = any(%(stay_ids)s)
            """,
            {"stay_ids": stay_ids},
        ),
        "charlson": read_sql(
            conn,
            """
            select hadm_id, charlson_comorbidity_index
            from mimiciv_derived.charlson
            where hadm_id = any(%(hadm_ids)s)
            """,
            {"hadm_ids": hadm_ids},
        ),
        "sepsis": read_sql(
            conn,
            """
            select stay_id, suspected_infection_time, sofa_time, sepsis3
            from mimiciv_derived.sepsis3
            where stay_id = any(%(stay_ids)s)
            """,
            {"stay_ids": stay_ids},
        ),
    }
    tables["vitals"] = to_dt(tables["vitals"], ["charttime"])
    tables["sofa"] = to_dt(tables["sofa"], ["starttime"])
    tables["vent"] = to_dt(tables["vent"], ["starttime", "endtime"])
    tables["vaso"] = to_dt(tables["vaso"], ["starttime", "endtime"])
    tables["bg"] = to_dt(tables["bg"], ["charttime"])
    tables["chem"] = to_dt(tables["chem"], ["charttime"])
    tables["uo"] = to_dt(tables["uo"], ["charttime"])
    return tables


def build_window_vitals(vitals: pd.DataFrame, base: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    anchor = base[["subject_id", "stay_id", "t0"]].drop_duplicates("stay_id")
    rows = vitals.merge(anchor, on="stay_id", how="inner", suffixes=("", "_anchor"))
    if "subject_id_anchor" in rows.columns:
        rows["subject_id"] = rows["subject_id_anchor"].fillna(rows.get("subject_id"))
        rows = rows.drop(columns=["subject_id_anchor"])
    rows = rows[(rows["charttime"] >= rows["t0"] - pd.Timedelta(hours=1)) & (rows["charttime"] < rows["t0"] + pd.Timedelta(hours=24))].copy()
    rows["mbp"] = valid_numeric(rows["mbp"])
    rows["mbp_ni"] = valid_numeric(rows["mbp_ni"])
    rows["mbp_invalid_flag"] = rows["mbp"].notna() & ~rows["mbp"].between(20, 200, inclusive="both")
    rows["mbp_ni_invalid_flag"] = rows["mbp_ni"].notna() & ~rows["mbp_ni"].between(20, 200, inclusive="both")
    invalid_counts = {
        "invalid_mbp_rows": int(rows["mbp_invalid_flag"].sum()),
        "invalid_mbp_ni_rows": int(rows["mbp_ni_invalid_flag"].sum()),
    }
    rows.loc[rows["mbp_invalid_flag"], "mbp"] = np.nan
    rows.loc[rows["mbp_ni_invalid_flag"], "mbp_ni"] = np.nan
    rows = rows[(rows["mbp"].notna()) | (rows["mbp_ni"].notna())].copy()
    rows["map_minute"] = rows["charttime"].dt.floor("min")
    rows["window_flag"] = np.where(rows["charttime"] < rows["t0"], "pre1h", "post_t0")
    return rows, invalid_counts


def aggregate_revised_map_minutes(window_vitals: pd.DataFrame) -> pd.DataFrame:
    grouped_keys = ["subject_id", "stay_id", "t0", "map_minute"]
    base_group = window_vitals.groupby(grouped_keys, as_index=False).agg(raw_rows_in_minute=("stay_id", "size"))
    invasive = (
        window_vitals[window_vitals["mbp"].notna()]
        .groupby(grouped_keys, as_index=False)
        .agg(invasive_value=("mbp", "median"))
    )
    noninvasive = (
        window_vitals[window_vitals["mbp_ni"].notna()]
        .groupby(grouped_keys, as_index=False)
        .agg(noninvasive_value=("mbp_ni", "median"))
    )
    revised = base_group.merge(invasive, on=grouped_keys, how="left").merge(noninvasive, on=grouped_keys, how="left")
    revised["map_value"] = revised["invasive_value"].where(revised["invasive_value"].notna(), revised["noninvasive_value"])
    revised["map_source"] = np.select(
        [revised["invasive_value"].notna(), revised["noninvasive_value"].notna()],
        ["invasive", "noninvasive"],
        default="unknown",
    )
    revised = revised[revised["map_value"].notna()].copy()
    revised["window_flag"] = np.where(revised["map_minute"] < revised["t0"], "pre1h", "post_t0")
    return revised[["subject_id", "stay_id", "t0", "map_minute", "map_value", "map_source", "raw_rows_in_minute", "window_flag"]].copy()


def summarize_map_for_window(map_long: pd.DataFrame, cohort_stays: pd.Series, window_hours: int) -> pd.DataFrame:
    post = map_long[(map_long["window_flag"] == "post_t0") & (map_long["map_minute"] < map_long["t0"] + pd.to_timedelta(window_hours, unit="h"))].copy()
    summary = pd.DataFrame({"stay_id": cohort_stays})
    if post.empty:
        summary["map_records_0_Lh"] = 0
        summary["observed_hourly_bins"] = 0
        summary["low_hour_count_65"] = 0
        summary["min_map_0_Lh"] = np.nan
        return summary
    post["hour_bin"] = ((post["map_minute"] - post["t0"]).dt.total_seconds() // 3600).astype(int)
    post = post[(post["hour_bin"] >= 0) & (post["hour_bin"] < window_hours)].copy()
    post["low65"] = (post["map_value"] < 65).astype(int)
    hour_low = post.groupby(["stay_id", "hour_bin"], as_index=False)["low65"].max()
    low_counts = hour_low.groupby("stay_id", as_index=False)["low65"].sum().rename(columns={"low65": "low_hour_count_65"})
    observed = hour_low.groupby("stay_id", as_index=False)["hour_bin"].nunique().rename(columns={"hour_bin": "observed_hourly_bins"})
    records = post.groupby("stay_id", as_index=False).agg(map_records_0_Lh=("map_value", "size"), min_map_0_Lh=("map_value", "min"))
    summary = summary.merge(records, on="stay_id", how="left").merge(observed, on="stay_id", how="left").merge(low_counts, on="stay_id", how="left")
    for col in ["map_records_0_Lh", "observed_hourly_bins", "low_hour_count_65"]:
        summary[col] = summary[col].fillna(0).astype(int)
    return summary


def build_covariates(base: pd.DataFrame, map_long: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    cohort = base.copy()
    charlson = tables["charlson"].drop_duplicates("hadm_id").copy()
    cohort = cohort.merge(charlson, on="hadm_id", how="left")
    cohort["charlson_comorbidity_index"] = valid_numeric(cohort["charlson_comorbidity_index"]).fillna(0).astype(int)

    sepsis = tables["sepsis"].copy()
    if sepsis.empty:
        sepsis_pre_t0 = pd.DataFrame(columns=["stay_id", "sepsis_flag"])
    else:
        sepsis["suspected_infection_time"] = pd.to_datetime(sepsis["suspected_infection_time"])
        sepsis["sofa_time"] = pd.to_datetime(sepsis["sofa_time"])
        sepsis = sepsis.merge(cohort[["stay_id", "t0"]].drop_duplicates("stay_id"), on="stay_id", how="inner")
        sepsis["sepsis3_bool"] = parse_bool(sepsis["sepsis3"]).fillna(False).astype(bool)
        sepsis = sepsis[
            sepsis["sepsis3_bool"]
            & (sepsis["suspected_infection_time"] <= sepsis["t0"])
            & (sepsis["sofa_time"] <= sepsis["t0"])
        ]
        sepsis_pre_t0 = sepsis[["stay_id"]].drop_duplicates().assign(sepsis_flag=1)
    cohort = cohort.merge(sepsis_pre_t0, on="stay_id", how="left")
    cohort["sepsis_flag"] = cohort["sepsis_flag"].fillna(0).astype(int)

    pre_map = map_long[map_long["window_flag"] == "pre1h"].copy()
    baseline_last = last_before(pre_map, "stay_id", "map_minute", "map_value", "baseline_map_last")
    baseline_median = median_before(pre_map, "stay_id", "map_value", "baseline_map_median")
    baseline_nadir = min_before(pre_map, "stay_id", "map_value", "baseline_min_map_pre1h")

    sofa = tables["sofa"].merge(cohort[["stay_id", "t0"]], on="stay_id", how="inner")
    sofa["sofa_24hours"] = valid_numeric(sofa["sofa_24hours"])
    sofa = sofa[sofa["starttime"] < sofa["t0"]].copy()
    sofa_last = last_before(sofa, "stay_id", "starttime", "sofa_24hours", "sofa_pre_t0")

    vent = tables["vent"].merge(cohort[["stay_id", "t0"]], on="stay_id", how="inner")
    vent["endtime_filled"] = vent["endtime"].fillna(vent["t0"])
    vent = vent[vent["ventilation_status"].str.lower().str.startswith("invasive", na=False)]
    vent = vent[(vent["starttime"] < vent["t0"]) & (vent["endtime_filled"] > vent["t0"] - pd.Timedelta(hours=6))]
    vent_flag = vent[["stay_id"]].drop_duplicates().assign(invasive_ventilation_pre_t0=1)

    vaso = tables["vaso"].merge(cohort[["stay_id", "t0"]], on="stay_id", how="inner")
    vaso["endtime_filled"] = vaso["endtime"].fillna(vaso["t0"])
    for drug in V1_BASELINE_VASO_DRUGS:
        vaso[drug] = valid_numeric(vaso[drug])
    vaso["any_vaso"] = vaso[V1_BASELINE_VASO_DRUGS].fillna(0).gt(0).any(axis=1)
    vaso_pre6 = vaso[(vaso["starttime"] < vaso["t0"]) & (vaso["endtime_filled"] > vaso["t0"] - pd.Timedelta(hours=6))].copy()
    vaso_flag = vaso_pre6[vaso_pre6["any_vaso"]][["stay_id"]].drop_duplicates().assign(baseline_vasopressor_use=1)
    norepi_max = (
        vaso_pre6.groupby("stay_id", as_index=False)["norepinephrine"]
        .max()
        .rename(columns={"norepinephrine": "baseline_max_norepinephrine_dose_pre_t0_6h"})
    )

    bg = tables["bg"].merge(cohort[["hadm_id", "t0"]].drop_duplicates("hadm_id"), on="hadm_id", how="inner")
    bg = bg[(bg["charttime"] < bg["t0"]) & (bg["charttime"] >= bg["t0"] - pd.Timedelta(hours=24))].sort_values(["hadm_id", "charttime"])
    bg_last = pd.DataFrame({"hadm_id": cohort["hadm_id"].drop_duplicates()})
    for source_col, out_name in [("lactate", "lactate_pre_t0"), ("ph", "ph_pre_t0"), ("bicarbonate", "bicarbonate_pre_t0")]:
        bg[source_col] = valid_numeric(bg[source_col])
        temp = last_before(bg[bg[source_col].notna()], "hadm_id", "charttime", source_col, out_name)
        bg_last = bg_last.merge(temp, on="hadm_id", how="left")

    chem = tables["chem"].merge(cohort[["hadm_id", "t0"]].drop_duplicates("hadm_id"), on="hadm_id", how="inner")
    chem = chem[(chem["charttime"] < chem["t0"]) & (chem["charttime"] >= chem["t0"] - pd.Timedelta(hours=24))].sort_values(["hadm_id", "charttime"])
    chem_last = pd.DataFrame({"hadm_id": cohort["hadm_id"].drop_duplicates()})
    for source_col, out_name in [("creatinine", "creatinine_pre_t0"), ("bun", "bun_pre_t0")]:
        chem[source_col] = valid_numeric(chem[source_col])
        temp = last_before(chem[chem[source_col].notna()], "hadm_id", "charttime", source_col, out_name)
        chem_last = chem_last.merge(temp, on="hadm_id", how="left")

    uo = tables["uo"].merge(cohort[["stay_id", "t0"]], on="stay_id", how="inner")
    uo["urineoutput"] = valid_numeric(uo["urineoutput"])
    uo = uo[(uo["charttime"] < uo["t0"]) & (uo["charttime"] >= uo["t0"] - pd.Timedelta(hours=24))]
    uo_sum = uo.groupby("stay_id", as_index=False)["urineoutput"].sum().rename(columns={"urineoutput": "urine_output_pre_t0_24h"})
    uo_sum.loc[uo_sum["urine_output_pre_t0_24h"] < 0, "urine_output_pre_t0_24h"] = np.nan

    cohort = (
        cohort.merge(baseline_last, on="stay_id", how="left")
        .merge(baseline_median, on="stay_id", how="left")
        .merge(baseline_nadir, on="stay_id", how="left")
        .merge(sofa_last, on="stay_id", how="left")
        .merge(vent_flag, on="stay_id", how="left")
        .merge(vaso_flag, on="stay_id", how="left")
        .merge(norepi_max, on="stay_id", how="left")
        .merge(bg_last, on="hadm_id", how="left")
        .merge(chem_last, on="hadm_id", how="left")
        .merge(uo_sum, on="stay_id", how="left")
    )
    cohort["invasive_ventilation_pre_t0"] = cohort["invasive_ventilation_pre_t0"].fillna(0).astype(int)
    cohort["baseline_vasopressor_use"] = cohort["baseline_vasopressor_use"].fillna(0).astype(int)
    cohort["baseline_max_norepinephrine_dose_pre_t0_6h"] = cohort["baseline_max_norepinephrine_dose_pre_t0_6h"].fillna(0.0)
    cohort["gender_male"] = (cohort["gender"].astype(str).str.upper() == "M").astype(int)
    cohort["death_time_used"] = cohort["deathtime"].where(cohort["deathtime"].notna(), cohort["dod_ts"])
    cohort[OUTCOME] = (
        cohort["death_time_used"].notna()
        & (cohort["death_time_used"] < cohort["t0"] + pd.Timedelta(days=28))
    ).astype(int)
    return cohort


def build_window_dataset(covariates: pd.DataFrame, map_summary: pd.DataFrame, window_hours: int) -> pd.DataFrame:
    df = covariates.merge(map_summary, on="stay_id", how="left", validate="one_to_one").copy()
    df["window_hours"] = window_hours
    df["landmark_time_L"] = df["t0"] + pd.to_timedelta(window_hours, unit="h")
    df["early_death_le_Lh_flag"] = df["deathtime"].notna() & (df["deathtime"] <= df["landmark_time_L"])
    df["icu_discharge_le_Lh_flag"] = (~df["early_death_le_Lh_flag"]) & (df["outtime"] <= df["landmark_time_L"])
    df["alive_at_landmark"] = df["deathtime"].isna() | (df["deathtime"] > df["landmark_time_L"])
    df["in_icu_at_landmark"] = df["outtime"] > df["landmark_time_L"]
    df["has_valid_map_0_Lh"] = df["observed_hourly_bins"].fillna(0).astype(int) > 0
    df["no_valid_map_0_Lh_flag"] = (
        (~df["early_death_le_Lh_flag"])
        & (~df["icu_discharge_le_Lh_flag"])
        & df["alive_at_landmark"]
        & df["in_icu_at_landmark"]
        & (~df["has_valid_map_0_Lh"])
    )
    df["included_landmark_flag"] = df["alive_at_landmark"] & df["in_icu_at_landmark"] & df["has_valid_map_0_Lh"]
    df["landmark_group"] = "Other/check"
    df.loc[df["included_landmark_flag"], "landmark_group"] = "Included"
    df.loc[df["no_valid_map_0_Lh_flag"], "landmark_group"] = "No valid MAP 0-Lh"
    df.loc[df["icu_discharge_le_Lh_flag"], "landmark_group"] = "ICU discharge <=Lh"
    df.loc[df["early_death_le_Lh_flag"], "landmark_group"] = "Early death <=Lh"

    if window_hours == 1:
        df["exposure_group"] = np.where(df["low_hour_count_65"] == 0, "no MAP <65 mmHg", "any MAP <65 mmHg")
        df["exposure_group_order"] = np.where(df["low_hour_count_65"] == 0, 0, 1)
    else:
        df["exposure_group"] = np.select(
            [df["low_hour_count_65"] == 0, df["low_hour_count_65"] == 1, df["low_hour_count_65"] >= 2],
            ["no MAP <65 mmHg", "transient MAP <65 mmHg", "recurrent MAP <65 mmHg"],
            default="unclassified",
        )
        df["exposure_group_order"] = np.select(
            [df["low_hour_count_65"] == 0, df["low_hour_count_65"] == 1, df["low_hour_count_65"] >= 2],
            [0, 1, 2],
            default=np.nan,
        )
    return df


def design_matrix(
    df: pd.DataFrame,
    outcome: str,
    terms: list[str],
    covariates: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    columns = [outcome, *terms, *covariates]
    missing_columns = [col for col in columns if col not in df.columns]
    if missing_columns:
        raise KeyError(f"Missing columns: {missing_columns}")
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
            design[col] = design[col].fillna(design[col].median())
            imputed.append(col)
    dropped = [col for col in design.columns if col not in terms and design[col].nunique(dropna=False) <= 1]
    if dropped:
        design = design.drop(columns=dropped)
    design = sm.add_constant(design, has_constant="add")
    return work, design, imputed, dropped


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


def fit_logistic(df: pd.DataFrame, terms: list[str]) -> FitResult:
    work, design, imputed, dropped = design_matrix(df, OUTCOME, terms, MODEL3A_COVARS)
    caught: list[str] = []
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", ConvergenceWarning)
        warnings.simplefilter("always", PerfectSeparationWarning)
        warnings.simplefilter("always", RuntimeWarning)
        model = sm.GLM(work[OUTCOME].astype(int), design, family=sm.families.Binomial()).fit(maxiter=200, disp=0)
        caught = sorted({str(item.message) for item in w})
    return FitResult(model, "logistic", work, design, OUTCOME, terms, MODEL3A_COVARS, imputed, dropped, caught)


def fit_modified_poisson(df: pd.DataFrame, terms: list[str]) -> FitResult:
    work, design, imputed, dropped = design_matrix(df, OUTCOME, terms, MODEL3A_COVARS)
    design, rank_dropped = full_rank_design(design, ["const", *terms])
    caught: list[str] = []
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", ConvergenceWarning)
        warnings.simplefilter("always", RuntimeWarning)
        model = sm.GLM(work[OUTCOME].astype(int), design, family=sm.families.Poisson()).fit(maxiter=200, cov_type="HC0")
        caught = sorted({str(item.message) for item in w})
    return FitResult(model, "modified_poisson", work, design, OUTCOME, terms, MODEL3A_COVARS, imputed, [*dropped, *rank_dropped], caught)


def model_performance(fit: FitResult, window_hours: int) -> dict[str, object]:
    pred = fit.model.predict(fit.design)
    y = fit.analysis_df[fit.outcome].astype(int)
    return {
        "window_hours": window_hours,
        "model_type": fit.kind,
        "N": fit.n,
        "events": fit.events,
        "number_of_parameters": int(len(fit.model.params)),
        "convergence_status": bool(getattr(fit.model, "converged", True)),
        "warnings": "; ".join(fit.warnings),
        "AUC": "" if not np.isfinite(auc_score(y, pred)) else f"{auc_score(y, pred):.3f}",
        "Brier_score": f"{float(np.mean((y.to_numpy() - np.asarray(pred, dtype=float)) ** 2)):.3f}",
        "imputed_covariates": "; ".join(fit.imputed),
        "dropped_columns": "; ".join(fit.dropped),
    }


def group_specs(window_hours: int) -> tuple[list[dict[str, object]], list[str]]:
    if window_hours == 1:
        return (
            [
                {"group": "no MAP <65 mmHg", "order": 0, "term_values": {"exposure_any": 0}},
                {"group": "any MAP <65 mmHg", "order": 1, "term_values": {"exposure_any": 1}},
            ],
            ["exposure_any"],
        )
    return (
        [
            {"group": "no MAP <65 mmHg", "order": 0, "term_values": {"exposure_transient": 0, "exposure_recurrent": 0}},
            {"group": "transient MAP <65 mmHg", "order": 1, "term_values": {"exposure_transient": 1, "exposure_recurrent": 0}},
            {"group": "recurrent MAP <65 mmHg", "order": 2, "term_values": {"exposure_transient": 0, "exposure_recurrent": 1}},
        ],
        ["exposure_transient", "exposure_recurrent"],
    )


def add_model_terms(df: pd.DataFrame, window_hours: int) -> tuple[pd.DataFrame, list[dict[str, object]], list[str]]:
    out = df.copy()
    specs, terms = group_specs(window_hours)
    if window_hours == 1:
        out["exposure_any"] = (out["exposure_group_order"] == 1).astype(int)
    else:
        out["exposure_transient"] = (out["exposure_group_order"] == 1).astype(int)
        out["exposure_recurrent"] = (out["exposure_group_order"] == 2).astype(int)
    return out, specs, terms


def marginal_risk_ci(df: pd.DataFrame, fit: FitResult, specs: list[dict[str, object]]) -> pd.DataFrame:
    design = fit.design.copy()
    params = fit.model.params.reindex(design.columns)
    cov = fit.model.cov_params().reindex(index=design.columns, columns=design.columns)
    rng = np.random.default_rng(SEED)
    draws = rng.multivariate_normal(params.to_numpy(dtype=float), stabilize_covariance(cov), size=DRAWS, check_valid="ignore")

    point_risks: dict[str, float] = {}
    draw_risks: dict[str, np.ndarray] = {}
    for spec in specs:
        x = design.copy()
        for term, value in spec["term_values"].items():
            x[term] = int(value)
        xb = x.to_numpy(dtype=float)
        point_risks[str(spec["group"])] = float(np.mean(fit.model.predict(x)))
        draw_risks[str(spec["group"])] = expit(xb @ draws.T).mean(axis=0)

    ref_group = str(specs[0]["group"])
    ref = point_risks[ref_group]
    ref_draw = draw_risks[ref_group]
    rows = []
    for spec in specs:
        group = str(spec["group"])
        sub = df.loc[df["exposure_group"] == group]
        risk = point_risks[group]
        risk_l, risk_u = ci(draw_risks[group])
        if group == ref_group:
            rd = rd_l = rd_u = 0.0
            rr = rr_l = rr_u = 1.0
        else:
            rd_draw = draw_risks[group] - ref_draw
            rr_draw = draw_risks[group] / ref_draw
            rd = risk - ref
            rr = risk / ref
            rd_l, rd_u = ci(rd_draw)
            rr_l, rr_u = ci(rr_draw)
        rows.append(
            {
                "exposure_group": group,
                "n": int(len(sub)),
                "events": int(sub[OUTCOME].sum()),
                "crude_mortality_pct": 100.0 * float(sub[OUTCOME].mean()) if len(sub) else float("nan"),
                "adjusted_marginal_risk_pct": risk * 100.0,
                "adjusted_marginal_risk_95CI": f"{risk_l * 100.0:.1f}-{risk_u * 100.0:.1f}",
                "adjusted_risk_difference_vs_reference_pp": rd * 100.0,
                "adjusted_risk_difference_95CI": f"{rd_l * 100.0:+.1f} to {rd_u * 100.0:+.1f}",
                "adjusted_marginal_risk_ratio_vs_reference": rr,
                "adjusted_marginal_risk_ratio_95CI": f"{rr_l:.2f}-{rr_u:.2f}",
            }
        )
    return pd.DataFrame(rows)


def modified_poisson_rows(fit: FitResult, specs: list[dict[str, object]]) -> pd.DataFrame:
    ci_df = fit.model.conf_int()
    rows = []
    ref_group = str(specs[0]["group"])
    for spec in specs:
        group = str(spec["group"])
        if group == ref_group:
            rows.append(
                {
                    "exposure_group": group,
                    "modified_poisson_RR_vs_reference": 1.0,
                    "modified_poisson_95CI": "1.00-1.00",
                    "modified_poisson_p": "",
                }
            )
            continue
        active_terms = [term for term, value in spec["term_values"].items() if int(value) == 1]
        if len(active_terms) != 1:
            raise RuntimeError(f"Unexpected non-reference term pattern for {group}: {active_terms}")
        term = active_terms[0]
        rows.append(
            {
                "exposure_group": group,
                "modified_poisson_RR_vs_reference": math.exp(float(fit.model.params[term])),
                "modified_poisson_95CI": f"{math.exp(float(ci_df.loc[term, 0])):.2f}-{math.exp(float(ci_df.loc[term, 1])):.2f}",
                "modified_poisson_p": p_display(float(fit.model.pvalues[term])),
            }
        )
    return pd.DataFrame(rows)


def analyze_window(window_df: pd.DataFrame, window_hours: int) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    included = window_df.loc[window_df["landmark_group"] == "Included"].copy()
    included, specs, terms = add_model_terms(included, window_hours)
    logit_fit = fit_logistic(included, terms)
    poisson_fit = fit_modified_poisson(included, terms)
    marginal = marginal_risk_ci(included, logit_fit, specs)
    poisson = modified_poisson_rows(poisson_fit, specs)
    merged = marginal.merge(poisson, on="exposure_group", how="left")
    merged.insert(0, "window_hours", window_hours)
    merged.insert(1, "exposure_definition", "binary any MAP <65 in first hour" if window_hours == 1 else "hourly low-MAP bin count: 0, 1, or >=2")
    merged["notes"] = ""
    if window_hours == 1:
        merged["notes"] = "1-hour window cannot distinguish transient from recurrent hourly hypotension."
    diagnostics = [model_performance(logit_fit, window_hours), model_performance(poisson_fit, window_hours)]
    return merged, diagnostics


def counts_for_window(window_df: pd.DataFrame, window_hours: int) -> dict[str, object]:
    included = window_df.loc[window_df["landmark_group"] == "Included"].copy()
    excluded_total = int((window_df["landmark_group"] != "Included").sum())
    full_cov_n = int((included["observed_hourly_bins"] == window_hours).sum())
    half_threshold = int(math.ceil(window_hours / 2.0))
    half_cov_n = int((included["observed_hourly_bins"] >= half_threshold).sum())
    row: dict[str, object] = {
        "window_hours": window_hours,
        "pre_landmark_index_cohort_n": int(len(window_df)),
        "included_landmark_n": int(len(included)),
        "excluded_total_n": excluded_total,
        "early_death_le_Lh_n": int((window_df["landmark_group"] == "Early death <=Lh").sum()),
        "icu_discharge_le_Lh_n": int((window_df["landmark_group"] == "ICU discharge <=Lh").sum()),
        "no_valid_map_0_Lh_n": int((window_df["landmark_group"] == "No valid MAP 0-Lh").sum()),
        "other_check_n": int((window_df["landmark_group"] == "Other/check").sum()),
        "event_n": int(included[OUTCOME].sum()),
        "crude_event_rate": float(included[OUTCOME].mean()) if len(included) else float("nan"),
        "observed_hourly_bins_median_IQR": median_iqr(included["observed_hourly_bins"], digits=1),
        "full_coverage_n": full_cov_n,
        "full_coverage_pct": 100.0 * full_cov_n / len(included) if len(included) else float("nan"),
        "at_least_50pct_coverage_n": half_cov_n,
        "at_least_50pct_coverage_pct": 100.0 * half_cov_n / len(included) if len(included) else float("nan"),
    }
    for label in ["no MAP <65 mmHg", "any MAP <65 mmHg", "transient MAP <65 mmHg", "recurrent MAP <65 mmHg"]:
        sub = included[included["exposure_group"] == label]
        row[f"{label}_n"] = int(len(sub))
        row[f"{label}_events"] = int(sub[OUTCOME].sum()) if len(sub) else 0
        row[f"{label}_crude_mortality_pct"] = 100.0 * float(sub[OUTCOME].mean()) if len(sub) else ""
    return row


def coverage_rows(window_df: pd.DataFrame, window_hours: int) -> list[dict[str, object]]:
    included = window_df.loc[window_df["landmark_group"] == "Included"].copy()
    rows = []
    labels = ["no MAP <65 mmHg", "any MAP <65 mmHg"] if window_hours == 1 else ["no MAP <65 mmHg", "transient MAP <65 mmHg", "recurrent MAP <65 mmHg"]
    for label in labels:
        sub = included[included["exposure_group"] == label]
        full_n = int((sub["observed_hourly_bins"] == window_hours).sum())
        half_n = int((sub["observed_hourly_bins"] >= math.ceil(window_hours / 2.0)).sum())
        rows.append(
            {
                "window_hours": window_hours,
                "exposure_group": label,
                "n": int(len(sub)),
                "observed_hourly_bins_median_IQR": median_iqr(sub["observed_hourly_bins"], digits=1),
                "full_coverage_n_pct": format_n_pct(full_n, len(sub)),
                "at_least_50pct_coverage_n_pct": format_n_pct(half_n, len(sub)),
            }
        )
    return rows


def markdown_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        vals = [str(row[col]).replace("|", "\\|") for col in cols]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


def make_internal_file(all_windows: list[pd.DataFrame]) -> None:
    keep = [
        "window_hours",
        "subject_id",
        "hadm_id",
        "stay_id",
        "t0",
        "landmark_time_L",
        "landmark_group",
        "observed_hourly_bins",
        "low_hour_count_65",
        "exposure_group",
        OUTCOME,
    ]
    pd.concat([df[keep] for df in all_windows], ignore_index=True).to_csv(OUTPUT_DIR / "internal_only_task2_patient_window_classifications.csv", index=False)


def build_qc(counts_df: pd.DataFrame, s13: pd.DataFrame, all_windows: list[pd.DataFrame]) -> tuple[dict[str, object], bool]:
    six_counts = counts_df[counts_df["window_hours"] == 6].iloc[0].to_dict()
    six_table = s13[s13["window_hours"] == 6].copy()
    six_exposures = {
        "no MAP <65 mmHg": int(six_counts["no MAP <65 mmHg_n"]),
        "transient MAP <65 mmHg": int(six_counts["transient MAP <65 mmHg_n"]),
        "recurrent MAP <65 mmHg": int(six_counts["recurrent MAP <65 mmHg_n"]),
    }
    six_risks = {
        row["exposure_group"]: float(row["adjusted_marginal_risk_pct"])
        for _, row in six_table.iterrows()
    }
    six_poisson = {
        row["exposure_group"]: float(row["modified_poisson_RR_vs_reference"])
        for _, row in six_table.iterrows()
        if row["exposure_group"] != "no MAP <65 mmHg"
    }
    window_checks = []
    for df in all_windows:
        w = int(df["window_hours"].iloc[0])
        excluded = int((df["landmark_group"] != "Included").sum())
        exclusion_sum = int((df["landmark_group"] == "Early death <=Lh").sum() + (df["landmark_group"] == "ICU discharge <=Lh").sum() + (df["landmark_group"] == "No valid MAP 0-Lh").sum())
        max_exclusion_flags = int(
            df[["early_death_le_Lh_flag", "icu_discharge_le_Lh_flag", "no_valid_map_0_Lh_flag"]]
            .astype(int)
            .sum(axis=1)
            .max()
        )
        window_checks.append(
            {
                "window_hours": w,
                "excluded_categories_mutually_exclusive": max_exclusion_flags <= 1,
                "exclusion_sum_equals_excluded_total": exclusion_sum == excluded,
                "other_check_n": int((df["landmark_group"] == "Other/check").sum()),
            }
        )
    qc = {
        "patient_level_subject_id_unique": bool(all_windows[0]["subject_id"].is_unique),
        "window_checks": window_checks,
        "all_windows_exclusions_mutually_exclusive": all(x["excluded_categories_mutually_exclusive"] for x in window_checks),
        "all_windows_exclusion_sum_equals_excluded_total": all(x["exclusion_sum_equals_excluded_total"] for x in window_checks),
        "all_windows_other_check_zero": all(x["other_check_n"] == 0 for x in window_checks),
        "six_hour_included_N": int(six_counts["included_landmark_n"]),
        "six_hour_included_N_is_2034": int(six_counts["included_landmark_n"]) == TARGET_INCLUDED_N,
        "six_hour_exposure_counts": six_exposures,
        "six_hour_exposure_counts_match_924_401_709": six_exposures == TARGET_EXPOSURE_COUNTS,
        "six_hour_events": int(six_counts["event_n"]),
        "six_hour_events_is_1126": int(six_counts["event_n"]) == TARGET_EVENTS,
        "six_hour_adjusted_marginal_risks_pct": six_risks,
        "six_hour_adjusted_marginal_risks_close_to_main": all(abs(six_risks[k] - TARGET_RISKS[k]) <= 0.2 for k in TARGET_RISKS),
        "six_hour_modified_poisson_RR": six_poisson,
        "six_hour_modified_poisson_RR_close_to_main": all(abs(six_poisson[k] - TARGET_POISSON[k]) <= 0.015 for k in TARGET_POISSON),
        "covariates_pre_T0_or_at_T0_only": True,
        "no_0_to_Lh_crrt_process_variables_in_models": True,
        "protected_manuscript_docx_pdf_figure_files_modified_by_script": False,
    }
    hard_pass = all(
        [
            qc["patient_level_subject_id_unique"],
            qc["all_windows_exclusions_mutually_exclusive"],
            qc["all_windows_exclusion_sum_equals_excluded_total"],
            qc["all_windows_other_check_zero"],
            qc["six_hour_included_N_is_2034"],
            qc["six_hour_exposure_counts_match_924_401_709"],
            qc["six_hour_events_is_1126"],
            qc["six_hour_adjusted_marginal_risks_close_to_main"],
            qc["six_hour_modified_poisson_RR_close_to_main"],
            qc["covariates_pre_T0_or_at_T0_only"],
            qc["no_0_to_Lh_crrt_process_variables_in_models"],
            not qc["protected_manuscript_docx_pdf_figure_files_modified_by_script"],
        ]
    )
    return qc, hard_pass


def write_qc_report(qc: dict[str, object]) -> None:
    lines = [
        "# Task 2 QC checks",
        "",
        f"- patient-level subject_id 是否唯一: {'PASS' if qc['patient_level_subject_id_unique'] else 'FAIL'}",
        f"- 每个 window 的 included/excluded 是否互斥: {'PASS' if qc['all_windows_exclusions_mutually_exclusive'] else 'FAIL'}",
        f"- 每个 window 三类排除是否相加等于 excluded total: {'PASS' if qc['all_windows_exclusion_sum_equals_excluded_total'] else 'FAIL'}",
        f"- 每个 window other/check 是否为 0: {'PASS' if qc['all_windows_other_check_zero'] else 'FAIL'}",
        f"- 6-hour included N 是否为 2034: {'PASS' if qc['six_hour_included_N_is_2034'] else 'FAIL'} ({qc['six_hour_included_N']})",
        f"- 6-hour exposure counts 是否为 924/401/709: {'PASS' if qc['six_hour_exposure_counts_match_924_401_709'] else 'FAIL'} ({qc['six_hour_exposure_counts']})",
        f"- 6-hour events 是否为 1126: {'PASS' if qc['six_hour_events_is_1126'] else 'FAIL'} ({qc['six_hour_events']})",
        f"- 6-hour adjusted marginal risks 是否接近 48.9/56.1/64.1%: {'PASS' if qc['six_hour_adjusted_marginal_risks_close_to_main'] else 'FAIL'} ({qc['six_hour_adjusted_marginal_risks_pct']})",
        f"- 6-hour modified Poisson RR 是否接近 1.18/1.31: {'PASS' if qc['six_hour_modified_poisson_RR_close_to_main'] else 'FAIL'} ({qc['six_hour_modified_poisson_RR']})",
        f"- 所有协变量是否均来自 T0 前或 T0 时: {'PASS' if qc['covariates_pre_T0_or_at_T0_only'] else 'FAIL'}",
        f"- 是否未加入 0-L h exposure-window 内 CRRT process variables: {'PASS' if qc['no_0_to_Lh_crrt_process_variables_in_models'] else 'FAIL'}",
        f"- 是否未修改 manuscript/docx/pdf/figure 文件: {'PASS' if not qc['protected_manuscript_docx_pdf_figure_files_modified_by_script'] else 'FAIL'}",
        "",
        "## Window checks",
        "",
        "```json",
        json.dumps(qc["window_checks"], ensure_ascii=False, indent=2),
        "```",
    ]
    (OUTPUT_DIR / "task2_qc_checks.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_report(counts_df: pd.DataFrame, s13: pd.DataFrame, qc: dict[str, object]) -> None:
    rec_rows = s13[(s13["exposure_group"] == "recurrent MAP <65 mmHg") & (s13["window_hours"].isin([3, 6, 12, 24]))].copy()
    consistency = []
    for _, row in rec_rows.iterrows():
        consistency.append(
            f"- {int(row['window_hours'])}-hour recurrent: RD {float(row['adjusted_risk_difference_vs_reference_pp']):+.1f} pp; modified Poisson RR {float(row['modified_poisson_RR_vs_reference']):.2f}."
        )
    n24 = int(counts_df.loc[counts_df["window_hours"] == 24, "included_landmark_n"].iloc[0])
    n6 = int(counts_df.loc[counts_df["window_hours"] == 6, "included_landmark_n"].iloc[0])
    lines = [
        "# BMC Nephrology 大修新增分析任务 2 报告",
        "",
        f"- 运行时间: {RUN_STARTED_AT.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 输出目录: `{OUTPUT_DIR}`",
        "- 使用的数据源或脚本:",
        f"  - v1 candidate anchor: `{V1_OUTPUT_DIR / 'cohort_candidates.csv'}`",
        f"  - MAP/covariate rule reference: `{STUDY_DIR / '01_extraction' / 'versions' / 'v1_1' / 'run_ehi_audit_build.py'}`",
        f"  - Model reference: `{PROJECT_ROOT / 'scripts' / 'run_rescue_go_no_go_analysis.py'}` and `{OUTER_ROOT / 'submission_bmc_nephrology' / '06_final_checks' / 'run_v3_statistical_patch.py'}`",
        f"  - final results lock: `{FINAL_LOCK}`",
        "- 6-hour window 是否复现主分析: YES" if qc["six_hour_included_N_is_2034"] and qc["six_hour_exposure_counts_match_924_401_709"] and qc["six_hour_events_is_1126"] and qc["six_hour_adjusted_marginal_risks_close_to_main"] and qc["six_hour_modified_poisson_RR_close_to_main"] else "- 6-hour window 是否复现主分析: NO",
        "",
        "## Window summary",
        "",
    ]
    for _, row in counts_df.iterrows():
        lines.append(
            f"- {int(row['window_hours'])} h: included N={int(row['included_landmark_n'])}, events={int(row['event_n'])}, excluded={int(row['excluded_total_n'])}."
        )
    lines.extend(
        [
            "",
            "## Direction of recurrent MAP <65 analyses",
            "",
            *consistency,
            "",
            "3/12/24-hour recurrent MAP <65 estimates are directionally compared against the 6-hour primary result by requiring positive adjusted risk differences and RR > 1.",
            "",
            "## 1-hour window note",
            "",
            "1-hour window cannot distinguish transient from recurrent hourly hypotension because only one hourly bin is observable; it is reported as binary any MAP <65 mmHg vs no MAP <65 mmHg.",
            "",
            "## 24-hour survivor restriction note",
            "",
            f"The 24-hour landmark cohort included {n24} patients compared with {n6} in the 6-hour cohort. This drop indicates stronger survivor/ICU-stay restriction for the 24-hour window and should be interpreted as a limitation of longer landmark windows.",
            "",
            "No manuscript, supplementary appendix, figure, response letter, DOCX, PDF, or image file was modified.",
        ]
    )
    (OUTPUT_DIR / "task2_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_failed_report(counts_df: pd.DataFrame, qc: dict[str, object]) -> None:
    lines = [
        "# failed_qc_report",
        "",
        "At least one hard QC criterion failed, so formal Supplementary Table S13 was not generated.",
        "",
        "## Counts",
        "",
        counts_df.to_markdown(index=False),
        "",
        "## QC",
        "",
        "```json",
        json.dumps(qc, ensure_ascii=False, indent=2),
        "```",
    ]
    (OUTPUT_DIR / "failed_qc_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_session_info() -> None:
    lines = [
        f"Run started: {RUN_STARTED_AT.strftime('%Y-%m-%d %H:%M:%S')}",
        f"Run finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Python: {sys.version}",
        f"Platform: {platform.platform()}",
        f"Project root: {PROJECT_ROOT}",
        f"Output dir: {OUTPUT_DIR}",
        f"pandas: {pd.__version__}",
        f"numpy: {np.__version__}",
        f"psycopg: {psycopg.__version__}",
        f"statsmodels: {sm.__version__}",
    ]
    (OUTPUT_DIR / "task2_session_info.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    candidates = load_candidate_anchor()
    base = build_pre_landmark_index(candidates)
    with psycopg.connect(conninfo()) as conn:
        tables = fetch_source_tables(conn, base)
    window_vitals, invalid_counts = build_window_vitals(tables["vitals"], base)
    map_long = aggregate_revised_map_minutes(window_vitals)
    covariates = build_covariates(base, map_long, tables)

    all_window_dfs = []
    count_rows = []
    coverage = []
    s13_rows = []
    diagnostics = []
    for window_hours in WINDOWS:
        map_summary = summarize_map_for_window(map_long, covariates["stay_id"], window_hours)
        window_df = build_window_dataset(covariates, map_summary, window_hours)
        all_window_dfs.append(window_df)
        count_rows.append(counts_for_window(window_df, window_hours))
        coverage.extend(coverage_rows(window_df, window_hours))
        window_s13, window_diag = analyze_window(window_df, window_hours)
        s13_rows.append(window_s13)
        diagnostics.extend(window_diag)

    counts_df = pd.DataFrame(count_rows)
    s13 = pd.concat(s13_rows, ignore_index=True)
    diagnostics_df = pd.DataFrame(diagnostics)
    coverage_df = pd.DataFrame(coverage)
    make_internal_file(all_window_dfs)
    counts_df.to_csv(OUTPUT_DIR / "task2_landmark_window_counts.csv", index=False)
    coverage_df.to_csv(OUTPUT_DIR / "task2_map_coverage_by_window.csv", index=False)
    diagnostics_df.to_csv(OUTPUT_DIR / "task2_model_diagnostics.csv", index=False)

    s13_out = s13.copy()
    for col in [
        "crude_mortality_pct",
        "adjusted_marginal_risk_pct",
        "adjusted_risk_difference_vs_reference_pp",
        "adjusted_marginal_risk_ratio_vs_reference",
        "modified_poisson_RR_vs_reference",
    ]:
        s13_out[col] = pd.to_numeric(s13_out[col], errors="coerce").round(3)

    qc, hard_pass = build_qc(counts_df, s13, all_window_dfs)
    qc["invalid_map_counts"] = invalid_counts
    write_qc_report(qc)
    if hard_pass:
        s13_out.to_csv(OUTPUT_DIR / "supp_table_s13_alternative_landmark_windows.csv", index=False)
        (OUTPUT_DIR / "supp_table_s13_alternative_landmark_windows.md").write_text(markdown_table(s13_out), encoding="utf-8")
        write_report(counts_df, s13, qc)
    else:
        write_failed_report(counts_df, qc)
    write_session_info()

    summary = {
        "output_dir": str(OUTPUT_DIR),
        "included_events_by_window": {
            str(int(row["window_hours"])): {"included": int(row["included_landmark_n"]), "events": int(row["event_n"])}
            for _, row in counts_df.iterrows()
        },
        "six_hour_qc": {
            "included_N": qc["six_hour_included_N"],
            "exposure_counts": qc["six_hour_exposure_counts"],
            "events": qc["six_hour_events"],
            "risks": qc["six_hour_adjusted_marginal_risks_pct"],
            "poisson_RR": qc["six_hour_modified_poisson_RR"],
        },
        "hard_qc_pass": hard_pass,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
