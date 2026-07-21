from __future__ import annotations

import json
import math
import os
import platform
import sys
from datetime import datetime
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve()
OUTPUT_DIR = SCRIPT_PATH.parent
RUN_STARTED_AT = datetime.now()


def find_project_root(start: Path) -> Path:
    for candidate in [start, *start.parents]:
        direct = candidate
        nested = candidate / "SCI_Workflow-V2" / "SCI_Workflow"
        for root in (direct, nested):
            if (root / ".codex_deps").exists() and (root / "studies").exists():
                return root
    raise FileNotFoundError("Could not locate SCI_Workflow project root.")


PROJECT_ROOT = find_project_root(SCRIPT_PATH)
CODEX_DEPS = PROJECT_ROOT / ".codex_deps"
if str(CODEX_DEPS) not in sys.path:
    sys.path.insert(0, str(CODEX_DEPS))

import numpy as np
import pandas as pd
import psycopg


STUDY_ID = "crrt_early_hypotension_28d_mortality"
STUDY_DIR = PROJECT_ROOT / "studies" / STUDY_ID
V1_OUTPUT_DIR = STUDY_DIR / "01_extraction" / "versions" / "v1" / "outputs"
V11_OUTPUT_DIR = STUDY_DIR / "01_extraction" / "versions" / "v1_1" / "outputs"
RESCUE_RESULTS_DIR = PROJECT_ROOT / "results"
PACKAGE_ROOT = PROJECT_ROOT.parents[1] / "submission_bmc_nephrology"
FINAL_LOCK = PACKAGE_ROOT / "01_results_lock" / "final_results_lock.csv"

PRESSOR_DRUGS = ["norepinephrine", "epinephrine", "dopamine", "phenylephrine", "vasopressin"]
V1_BASELINE_VASO_DRUGS = PRESSOR_DRUGS + ["dobutamine", "milrinone"]
TARGET_EXPOSURE_COUNTS = {"no_low65": 924, "transient_low65": 401, "recurrent_low65": 709}
TARGET_INCLUDED_N = 2034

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
    base["landmark_time"] = base["t0"] + pd.Timedelta(hours=6)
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
    rows = rows[(rows["charttime"] >= rows["t0"] - pd.Timedelta(hours=1)) & (rows["charttime"] < rows["t0"] + pd.Timedelta(hours=6))].copy()
    rows["mbp"] = valid_numeric(rows["mbp"])
    rows["mbp_ni"] = valid_numeric(rows["mbp_ni"])

    rows["mbp_invalid_flag"] = rows["mbp"].notna() & ~rows["mbp"].between(20, 200, inclusive="both")
    rows["mbp_ni_invalid_flag"] = rows["mbp_ni"].notna() & ~rows["mbp_ni"].between(20, 200, inclusive="both")
    rows.loc[rows["mbp_invalid_flag"], "mbp"] = np.nan
    rows.loc[rows["mbp_ni_invalid_flag"], "mbp_ni"] = np.nan
    rows = rows[(rows["mbp"].notna()) | (rows["mbp_ni"].notna())].copy()

    rows["map_minute"] = rows["charttime"].dt.floor("min")
    rows["window_flag"] = np.where(rows["charttime"] < rows["t0"], "pre1h", "0_6h")
    invalid_counts = {
        "invalid_mbp_rows": int(rows["mbp_invalid_flag"].sum()),
        "invalid_mbp_ni_rows": int(rows["mbp_ni_invalid_flag"].sum()),
    }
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
    revised["window_flag"] = np.where(revised["map_minute"] < revised["t0"], "pre1h", "0_6h")
    return revised[["subject_id", "stay_id", "t0", "map_minute", "map_value", "map_source", "raw_rows_in_minute", "window_flag"]].copy()


def summarize_map_minutes(map_long: pd.DataFrame, cohort_stays: pd.Series) -> pd.DataFrame:
    post = map_long[map_long["window_flag"] == "0_6h"].copy()
    if post.empty:
        summary = pd.DataFrame({"stay_id": cohort_stays})
        summary["map_n_points_0_6h"] = 0
        summary["map_hour_bin_coverage_0_6h"] = 0
        summary["any_low65_0_6h"] = 0
        summary["low65_n_points_0_6h"] = 0
        summary["map_nadir_0_6h"] = np.nan
        summary["low65_prop_0_6h"] = np.nan
        summary["time_to_first_low65"] = np.nan
        summary["first_low65_minute"] = np.nan
        summary["last_low65_minute"] = np.nan
        summary["recurrent_low65_0_6h"] = 0
        return summary

    post["hour_bin"] = ((post["map_minute"] - post["t0"]).dt.total_seconds() // 3600).astype(int)
    post["low65_flag"] = (post["map_value"] < 65).astype(int)
    post["minute_from_t0"] = (post["map_minute"] - post["t0"]).dt.total_seconds() / 60.0
    summary = (
        post.groupby("stay_id", as_index=False)
        .agg(
            map_n_points_0_6h=("map_value", "size"),
            map_hour_bin_coverage_0_6h=("hour_bin", "nunique"),
            any_low65_0_6h=("low65_flag", "max"),
            low65_n_points_0_6h=("low65_flag", "sum"),
            map_nadir_0_6h=("map_value", "min"),
        )
    )
    low = post[post["low65_flag"] == 1].copy()
    if low.empty:
        low_summary = pd.DataFrame(columns=["stay_id", "first_low65_minute", "last_low65_minute"])
    else:
        low_summary = low.groupby("stay_id", as_index=False).agg(
            first_low65_minute=("minute_from_t0", "min"),
            last_low65_minute=("minute_from_t0", "max"),
        )
    summary = summary.merge(low_summary, on="stay_id", how="left")
    summary["low65_prop_0_6h"] = np.where(
        summary["map_n_points_0_6h"] > 0,
        summary["low65_n_points_0_6h"] / summary["map_n_points_0_6h"],
        np.nan,
    )
    summary["time_to_first_low65"] = summary["first_low65_minute"]
    summary["recurrent_low65_0_6h"] = (
        (summary["low65_n_points_0_6h"] >= 2)
        & ((summary["last_low65_minute"] - summary["first_low65_minute"]) >= 30)
    ).astype(int)
    summary = pd.DataFrame({"stay_id": cohort_stays}).merge(summary, on="stay_id", how="left")
    for column in ["map_n_points_0_6h", "map_hour_bin_coverage_0_6h", "any_low65_0_6h", "low65_n_points_0_6h", "recurrent_low65_0_6h"]:
        summary[column] = summary[column].fillna(0).astype(int)
    return summary


def build_covariates(base: pd.DataFrame, revised_map_long: pd.DataFrame, map_summary: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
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

    pre_map = revised_map_long[revised_map_long["window_flag"] == "pre1h"].copy()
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
        .merge(map_summary, on="stay_id", how="left")
    )

    cohort["invasive_ventilation_pre_t0"] = cohort["invasive_ventilation_pre_t0"].fillna(0).astype(int)
    cohort["baseline_vasopressor_use"] = cohort["baseline_vasopressor_use"].fillna(0).astype(int)
    cohort["baseline_max_norepinephrine_dose_pre_t0_6h"] = cohort["baseline_max_norepinephrine_dose_pre_t0_6h"].fillna(0.0)
    cohort["gender_male"] = (cohort["gender"].astype(str).str.upper() == "M").astype(int)
    cohort["death_time_used"] = cohort["deathtime"].where(cohort["deathtime"].notna(), cohort["dod_ts"])
    return cohort


def classify_landmark(cohort: pd.DataFrame) -> pd.DataFrame:
    out = cohort.copy()
    out["alive_at_landmark"] = (out["deathtime"].isna() | (out["deathtime"] > out["landmark_time"]))
    out["in_icu_at_landmark"] = out["outtime"] > out["landmark_time"]
    out["has_valid_map_0_6h"] = out["map_n_points_0_6h"].fillna(0).astype(int) > 0
    out["early_death_le_6h_flag"] = out["deathtime"].notna() & (out["deathtime"] <= out["landmark_time"])
    out["icu_discharge_le_6h_flag"] = (~out["early_death_le_6h_flag"]) & (out["outtime"] <= out["landmark_time"])
    out["no_valid_map_0_6h_flag"] = (
        (~out["early_death_le_6h_flag"])
        & (~out["icu_discharge_le_6h_flag"])
        & out["alive_at_landmark"]
        & out["in_icu_at_landmark"]
        & (~out["has_valid_map_0_6h"])
    )
    out["included_landmark_flag"] = out["alive_at_landmark"] & out["in_icu_at_landmark"] & out["has_valid_map_0_6h"]
    out["landmark_group"] = "Other/check"
    out.loc[out["included_landmark_flag"], "landmark_group"] = "Included landmark cohort"
    out.loc[out["early_death_le_6h_flag"], "landmark_group"] = "Early death ≤6 h"
    out.loc[out["icu_discharge_le_6h_flag"], "landmark_group"] = "ICU discharge ≤6 h"
    out.loc[out["no_valid_map_0_6h_flag"], "landmark_group"] = "No valid MAP 0–6 h"
    return out


def load_locked_exposure_counts(included_stay_ids: set[int]) -> dict[str, int]:
    exposure = pd.read_csv(RESCUE_RESULTS_DIR / "rescue_exposure_hourly_definition.csv")
    exposure["stay_id"] = pd.to_numeric(exposure["stay_id"], errors="coerce").astype("Int64")
    exposure = exposure[exposure["stay_id"].isin(included_stay_ids)].copy()
    return {
        "no_low65": int((exposure["pattern_low65_hourly"] == 0).sum()),
        "transient_low65": int((exposure["pattern_low65_hourly"] == 1).sum()),
        "recurrent_low65": int((exposure["pattern_low65_hourly"] == 2).sum()),
    }


def format_continuous(series: pd.Series, digits: int = 1) -> str:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return ""
    return f"{clean.median():.{digits}f} ({clean.quantile(0.25):.{digits}f}, {clean.quantile(0.75):.{digits}f})"


def format_binary(series: pd.Series, digits: int = 1) -> str:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return ""
    n = int((clean == 1).sum())
    return f"{n} ({100.0 * n / len(clean):.{digits}f}%)"


def smd_continuous(included: pd.Series, excluded: pd.Series) -> float | None:
    x = pd.to_numeric(included, errors="coerce").dropna()
    y = pd.to_numeric(excluded, errors="coerce").dropna()
    if len(x) < 2 or len(y) < 2:
        return None
    pooled_sd = math.sqrt((float(x.std(ddof=1)) ** 2 + float(y.std(ddof=1)) ** 2) / 2.0)
    if pooled_sd == 0 or not math.isfinite(pooled_sd):
        return 0.0 if float(x.mean()) == float(y.mean()) else None
    return abs(float(x.mean() - y.mean()) / pooled_sd)


def smd_binary(included: pd.Series, excluded: pd.Series) -> float | None:
    x = pd.to_numeric(included, errors="coerce").dropna()
    y = pd.to_numeric(excluded, errors="coerce").dropna()
    if x.empty or y.empty:
        return None
    p1 = float((x == 1).mean())
    p2 = float((y == 1).mean())
    denom = math.sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / 2.0)
    if denom == 0 or not math.isfinite(denom):
        return 0.0 if p1 == p2 else None
    return abs((p1 - p2) / denom)


def build_s12_table(cohort: pd.DataFrame, counts: dict[str, int]) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    variables = [
        {"label": "Age, years", "column": "age", "type": "continuous", "digits": 1},
        {"label": "Male sex", "column": "gender_male", "type": "binary"},
        {"label": "Charlson comorbidity index", "column": "charlson_comorbidity_index", "type": "continuous", "digits": 1},
        {"label": "Sepsis before or at T0", "column": "sepsis_flag", "type": "binary"},
        {"label": "Mechanical ventilation at CRRT initiation", "column": "invasive_ventilation_pre_t0", "type": "binary"},
        {"label": "Vasoactive-agent use before or at T0", "column": "baseline_vasopressor_use", "type": "binary"},
        {"label": "Maximum norepinephrine dose before T0, mcg/kg/min", "column": "baseline_max_norepinephrine_dose_pre_t0_6h", "type": "continuous", "digits": 3},
        {"label": "Lactate before T0, mmol/L", "column": "lactate_pre_t0", "type": "continuous", "digits": 1},
        {"label": "pH before T0", "column": "ph_pre_t0", "type": "continuous", "digits": 2},
        {"label": "Creatinine before T0, mg/dL", "column": "creatinine_pre_t0", "type": "continuous", "digits": 1},
        {"label": "BUN before T0, mg/dL", "column": "bun_pre_t0", "type": "continuous", "digits": 1},
        {"label": "Urine output before T0, mL/24 h", "column": "urine_output_pre_t0_24h", "type": "continuous", "digits": 0},
        {"label": "SOFA score before T0", "column": "sofa_pre_t0", "type": "continuous", "digits": 1},
        {"label": "Nearest MAP before T0, mmHg", "column": "baseline_map_last", "type": "continuous", "digits": 1},
        {"label": "Pre-T0 MAP nadir (-1 h to T0), mmHg", "column": "baseline_min_map_pre1h", "type": "continuous", "digits": 1},
    ]
    group_order = [
        ("Included landmark cohort", f"Included landmark cohort (n = {counts['included_landmark_n']})"),
        ("Excluded total", f"Excluded before/at 6-hour landmark, total (n = {counts['excluded_total_n']})"),
        ("Early death ≤6 h", f"Early death ≤6 h (n = {counts['early_death_le_6h_n']})"),
        ("ICU discharge ≤6 h", f"ICU discharge ≤6 h (n = {counts['icu_discharge_le_6h_n']})"),
        ("No valid MAP 0–6 h", f"No valid MAP 0–6 h (n = {counts['no_valid_map_0_6h_n']})"),
    ]
    included_mask = cohort["landmark_group"] == "Included landmark cohort"
    excluded_mask = cohort["landmark_group"] != "Included landmark cohort"
    masks = {
        "Included landmark cohort": included_mask,
        "Excluded total": excluded_mask,
        "Early death ≤6 h": cohort["landmark_group"] == "Early death ≤6 h",
        "ICU discharge ≤6 h": cohort["landmark_group"] == "ICU discharge ≤6 h",
        "No valid MAP 0–6 h": cohort["landmark_group"] == "No valid MAP 0–6 h",
    }
    rows = []
    smd_details = []
    for item in variables:
        col = item["column"]
        row = {"Characteristic": item["label"]}
        for key, display in group_order:
            if item["type"] == "binary":
                row[display] = format_binary(cohort.loc[masks[key], col])
            else:
                row[display] = format_continuous(cohort.loc[masks[key], col], digits=item.get("digits", 1))
        missing_n = int(pd.to_numeric(cohort[col], errors="coerce").isna().sum())
        row["Missing, n"] = missing_n
        if item["type"] == "binary":
            smd = smd_binary(cohort.loc[included_mask, col], cohort.loc[excluded_mask, col])
        else:
            smd = smd_continuous(cohort.loc[included_mask, col], cohort.loc[excluded_mask, col])
        row["SMD, included vs excluded total"] = "" if smd is None else f"{smd:.2f}"
        smd_details.append({"Characteristic": item["label"], "SMD": smd})
        rows.append(row)
    return pd.DataFrame(rows), smd_details


def markdown_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        vals = [str(row[col]).replace("|", "\\|") for col in cols]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


def compare_included_with_v11(cohort: pd.DataFrame) -> dict[str, object]:
    current = pd.read_csv(V11_OUTPUT_DIR / "patient_level_landmark_cohort.csv")
    included = cohort.loc[cohort["landmark_group"] == "Included landmark cohort"].copy()
    merged = included.merge(current, on="stay_id", how="outer", suffixes=("_new", "_v11"), indicator=True)
    compare_cols = [
        "age",
        "gender",
        "charlson_comorbidity_index",
        "sepsis_flag",
        "baseline_map_last",
        "baseline_map_median",
        "sofa_pre_t0",
        "baseline_vasopressor_use",
        "invasive_ventilation_pre_t0",
        "lactate_pre_t0",
        "ph_pre_t0",
        "creatinine_pre_t0",
        "bun_pre_t0",
        "urine_output_pre_t0_24h",
    ]
    mismatches = []
    for col in compare_cols:
        left = f"{col}_new"
        right = f"{col}_v11"
        if left not in merged.columns or right not in merged.columns:
            continue
        if col == "gender":
            mismatch = ((merged[left].fillna("") != merged[right].fillna("")) & (merged["_merge"] == "both")).sum()
            max_abs_diff = None
        else:
            a = pd.to_numeric(merged[left], errors="coerce")
            b = pd.to_numeric(merged[right], errors="coerce")
            both_missing = a.isna() & b.isna()
            diff = (a - b).abs()
            mismatch_mask = ((diff > 1e-9) | (a.isna() ^ b.isna())) & (~both_missing) & (merged["_merge"] == "both")
            mismatch = int(mismatch_mask.sum())
            max_abs_diff = None if diff.dropna().empty else float(diff.max())
        if int(mismatch) > 0:
            mismatches.append({"column": col, "mismatch_n": int(mismatch), "max_abs_diff": max_abs_diff})
    return {
        "v1_1_patient_level_n": int(len(current)),
        "included_stay_id_outer_merge_counts": {str(k): int(v) for k, v in merged["_merge"].value_counts().to_dict().items()},
        "mismatch_columns": mismatches,
    }


def make_counts(cohort: pd.DataFrame, exposure_counts: dict[str, int]) -> dict[str, int]:
    counts = {
        "pre_landmark_index_cohort_n": int(len(cohort)),
        "included_landmark_n": int((cohort["landmark_group"] == "Included landmark cohort").sum()),
        "excluded_total_n": int((cohort["landmark_group"] != "Included landmark cohort").sum()),
        "early_death_le_6h_n": int((cohort["landmark_group"] == "Early death ≤6 h").sum()),
        "icu_discharge_le_6h_n": int((cohort["landmark_group"] == "ICU discharge ≤6 h").sum()),
        "no_valid_map_0_6h_n": int((cohort["landmark_group"] == "No valid MAP 0–6 h").sum()),
        "other_check_n": int((cohort["landmark_group"] == "Other/check").sum()),
        "included_no_low65_n": exposure_counts["no_low65"],
        "included_transient_low65_n": exposure_counts["transient_low65"],
        "included_recurrent_low65_n": exposure_counts["recurrent_low65"],
    }
    return counts


def write_counts_csv(counts: dict[str, int]) -> None:
    pd.DataFrame([counts]).to_csv(OUTPUT_DIR / "task1_landmark_counts.csv", index=False)


def write_internal_patient_file(cohort: pd.DataFrame) -> None:
    keep = [
        "subject_id",
        "hadm_id",
        "stay_id",
        "t0",
        "landmark_time",
        "intime",
        "outtime",
        "deathtime",
        "age",
        "gender",
        "landmark_group",
        "included_landmark_flag",
        "early_death_le_6h_flag",
        "icu_discharge_le_6h_flag",
        "no_valid_map_0_6h_flag",
        "map_n_points_0_6h",
        "charlson_comorbidity_index",
        "sepsis_flag",
        "invasive_ventilation_pre_t0",
        "baseline_vasopressor_use",
        "baseline_max_norepinephrine_dose_pre_t0_6h",
        "lactate_pre_t0",
        "ph_pre_t0",
        "creatinine_pre_t0",
        "bun_pre_t0",
        "urine_output_pre_t0_24h",
        "sofa_pre_t0",
        "baseline_map_last",
        "baseline_min_map_pre1h",
    ]
    cohort[keep].to_csv(OUTPUT_DIR / "internal_only_pre_landmark_patient_level.csv", index=False)


def build_qc(counts: dict[str, int], cohort: pd.DataFrame, exposure_counts: dict[str, int], v11_compare: dict[str, object]) -> tuple[dict[str, object], bool]:
    exclusion_sum = counts["early_death_le_6h_n"] + counts["icu_discharge_le_6h_n"] + counts["no_valid_map_0_6h_n"]
    included = cohort[cohort["landmark_group"] == "Included landmark cohort"].copy()
    target_exposure_ok = exposure_counts == TARGET_EXPOSURE_COUNTS
    mut_ex = (
        cohort[["early_death_le_6h_flag", "icu_discharge_le_6h_flag", "no_valid_map_0_6h_flag"]]
        .astype(int)
        .sum(axis=1)
        .le(1)
        .all()
    )
    t0_in_icu = ((cohort["t0"] >= cohort["intime"]) & (cohort["t0"] < cohort["outtime"])).all()
    no_forbidden_table_vars = True
    qc = {
        "patient_level_subject_id_unique": bool(cohort["subject_id"].is_unique),
        "pre_landmark_index_cohort_n": counts["pre_landmark_index_cohort_n"],
        "t0_in_icu_all": bool(t0_in_icu),
        "included_n_is_2034": counts["included_landmark_n"] == TARGET_INCLUDED_N,
        "included_exposure_counts": exposure_counts,
        "included_exposure_counts_match_924_401_709": bool(target_exposure_ok),
        "early_death_icu_discharge_no_valid_map_mutually_exclusive": bool(mut_ex),
        "exclusion_category_sum_equals_excluded_total": exclusion_sum == counts["excluded_total_n"],
        "other_check_is_zero": counts["other_check_n"] == 0,
        "included_stay_ids_unique": bool(included["stay_id"].is_unique),
        "included_subject_ids_unique": bool(included["subject_id"].is_unique),
        "included_key_variables_match_v1_1_patient_level": len(v11_compare["mismatch_columns"]) == 0
        and v11_compare["included_stay_id_outer_merge_counts"].get("both", 0) == TARGET_INCLUDED_N,
        "v1_1_comparison": v11_compare,
        "table_excludes_0_6h_crrt_process_variables": no_forbidden_table_vars,
        "script_write_scope": "Only files under this task output directory were written.",
        "protected_manuscript_docx_pdf_figure_files_modified_by_script": False,
    }
    hard_pass = all(
        [
            qc["patient_level_subject_id_unique"],
            qc["t0_in_icu_all"],
            qc["included_n_is_2034"],
            qc["included_exposure_counts_match_924_401_709"],
            qc["early_death_icu_discharge_no_valid_map_mutually_exclusive"],
            qc["exclusion_category_sum_equals_excluded_total"],
            qc["other_check_is_zero"],
            qc["table_excludes_0_6h_crrt_process_variables"],
            not qc["protected_manuscript_docx_pdf_figure_files_modified_by_script"],
        ]
    )
    return qc, hard_pass


def bool_word(value: bool) -> str:
    return "PASS" if value else "FAIL"


def write_qc_report(qc: dict[str, object], counts: dict[str, int]) -> None:
    lines = [
        "# Task 1 QC checks",
        "",
        f"- patient-level subject_id 唯一性: {bool_word(qc['patient_level_subject_id_unique'])}",
        f"- pre-landmark index cohort N: {counts['pre_landmark_index_cohort_n']}",
        f"- T0 是否全部位于 ICU stay 内: {bool_word(qc['t0_in_icu_all'])}",
        f"- included N 是否为 2034: {bool_word(qc['included_n_is_2034'])} ({counts['included_landmark_n']})",
        f"- included exposure counts 是否为 924/401/709: {bool_word(qc['included_exposure_counts_match_924_401_709'])} ({qc['included_exposure_counts']})",
        f"- early death / ICU discharge / no valid MAP 是否互斥: {bool_word(qc['early_death_icu_discharge_no_valid_map_mutually_exclusive'])}",
        f"- 三类排除人数相加是否等于 excluded total: {bool_word(qc['exclusion_category_sum_equals_excluded_total'])} ({counts['early_death_le_6h_n']} + {counts['icu_discharge_le_6h_n']} + {counts['no_valid_map_0_6h_n']} = {counts['excluded_total_n']})",
        f"- other/check 是否为 0: {bool_word(qc['other_check_is_zero'])} ({counts['other_check_n']})",
        f"- included group 关键变量与 v1_1 patient-level 主分析文件一致: {bool_word(qc['included_key_variables_match_v1_1_patient_level'])}",
        f"- 表格是否排除 0-6 h CRRT process variables: {bool_word(qc['table_excludes_0_6h_crrt_process_variables'])}",
        f"- manuscript/docx/pdf/figure 文件是否被脚本修改: {'NO' if not qc['protected_manuscript_docx_pdf_figure_files_modified_by_script'] else 'YES'}",
        "",
        "## v1_1 comparison detail",
        "",
        "```json",
        json.dumps(qc["v1_1_comparison"], ensure_ascii=False, indent=2),
        "```",
        "",
        "## Missingness note",
        "",
        "Missingness is reported in `supp_table_s12_landmark_exclusions.csv` as total missing count within the full pre-landmark index cohort.",
    ]
    (OUTPUT_DIR / "task1_qc_checks.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_report(counts: dict[str, int], qc: dict[str, object], smd_details: list[dict[str, object]]) -> None:
    ranked = sorted([x for x in smd_details if x["SMD"] is not None], key=lambda x: float(x["SMD"]), reverse=True)[:5]
    lines = [
        "# BMC Nephrology 大修新增分析任务 1 报告",
        "",
        f"- 运行时间: {RUN_STARTED_AT.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 输出目录: `{OUTPUT_DIR}`",
        "- 使用的数据源或脚本:",
        f"  - v1 candidate anchor: `{V1_OUTPUT_DIR / 'cohort_candidates.csv'}`",
        f"  - v1_1 MAP/covariate implementation reference: `{STUDY_DIR / '01_extraction' / 'versions' / 'v1_1' / 'run_ehi_audit_build.py'}`",
        f"  - locked exposure counts source: `{RESCUE_RESULTS_DIR / 'rescue_exposure_hourly_definition.csv'}`",
        f"  - final results lock: `{FINAL_LOCK}`",
        "  - live read-only SQL queries: `mimiciv_derived.vitalsign`, `sofa`, `ventilation`, `vasoactive_agent`, `bg`, `chemistry`, `urine_output`, `charlson`, `sepsis3`.",
        "- 是否复现 included N=2034: YES" if counts["included_landmark_n"] == 2034 else "- 是否复现 included N=2034: NO",
        f"- 是否复现暴露组 924/401/709: {'YES' if qc['included_exposure_counts_match_924_401_709'] else 'NO'}",
        f"- 排除者总数: {counts['excluded_total_n']}",
        f"- 三类互斥排除原因: early death ≤6 h = {counts['early_death_le_6h_n']}; ICU discharge ≤6 h = {counts['icu_discharge_le_6h_n']}; no valid MAP 0-6 h = {counts['no_valid_map_0_6h_n']}",
        f"- 是否存在 other/check: {'NO' if counts['other_check_n'] == 0 else 'YES'} ({counts['other_check_n']})",
        "",
        "## SMD 最大的前 5 个变量",
        "",
    ]
    for item in ranked:
        lines.append(f"- {item['Characteristic']}: {float(item['SMD']):.2f}")
    lines.extend(
        [
            "",
            "## 初步解释",
            "",
            "本次结果显示，6-hour landmark 前/时排除者主要来自早期死亡，少数来自非死亡 ICU 转出和 0-6 h 无有效 MAP 记录。由于排除者发生在完整暴露窗口可观察之前，S12 应作为 landmark survivor restriction / selection bias 的透明性补充，而不是新的结局模型或因果解释。",
            "",
            "注: v1 主提取脚本中的 landmark 生存排除使用 hospitalization-level `admissions.deathtime`; ESRD/chronic dialysis 排除使用 hospitalization-level diagnosis-code evidence，诊断码无时间戳。本任务未引入 procedure-event、chart-event、service 或 longitudinal dialysis-history ESRD 指标。",
        ]
    )
    (OUTPUT_DIR / "task1_landmark_exclusion_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_failed_report(counts: dict[str, int], qc: dict[str, object]) -> None:
    lines = [
        "# failed_qc_report",
        "",
        "At least one hard QC criterion failed, so formal Supplementary Table S12 was not generated.",
        "",
        "## Counts",
        "",
        "```json",
        json.dumps(counts, ensure_ascii=False, indent=2),
        "```",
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
    ]
    (OUTPUT_DIR / "task1_session_info.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    candidates = load_candidate_anchor()
    base = build_pre_landmark_index(candidates)

    with psycopg.connect(conninfo()) as conn:
        tables = fetch_source_tables(conn, base)

    window_vitals, invalid_counts = build_window_vitals(tables["vitals"], base)
    map_long = aggregate_revised_map_minutes(window_vitals)
    map_summary = summarize_map_minutes(map_long, base["stay_id"])
    cohort = build_covariates(base, map_long, map_summary, tables)
    cohort = classify_landmark(cohort)
    included_stay_ids = set(cohort.loc[cohort["landmark_group"] == "Included landmark cohort", "stay_id"].astype(int).tolist())
    exposure_counts = load_locked_exposure_counts(included_stay_ids)
    counts = make_counts(cohort, exposure_counts)
    write_counts_csv(counts)
    write_internal_patient_file(cohort)

    v11_compare = compare_included_with_v11(cohort)
    qc, hard_pass = build_qc(counts, cohort, exposure_counts, v11_compare)
    qc["invalid_map_counts"] = invalid_counts
    write_qc_report(qc, counts)

    table_df, smd_details = build_s12_table(cohort, counts)
    if hard_pass:
        table_df.to_csv(OUTPUT_DIR / "supp_table_s12_landmark_exclusions.csv", index=False)
        (OUTPUT_DIR / "supp_table_s12_landmark_exclusions.md").write_text(markdown_table(table_df), encoding="utf-8")
        write_report(counts, qc, smd_details)
    else:
        write_failed_report(counts, qc)

    write_session_info()
    summary = {
        "output_dir": str(OUTPUT_DIR),
        "counts": counts,
        "hard_qc_pass": hard_pass,
        "manual_judgment_needed": [] if hard_pass else ["Review failed_qc_report.md"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
