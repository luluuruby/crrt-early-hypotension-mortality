from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path


def _find_project_root(start: Path) -> Path:
    for candidate in [start, *start.parents]:
        if (candidate / ".codex_deps").exists() and (candidate / "studies").exists():
            return candidate
    raise FileNotFoundError("Could not locate the project root from the extraction script path.")


SCRIPT_FILE = Path(__file__).resolve()
PROJECT_ROOT = _find_project_root(SCRIPT_FILE)
CODEX_DEPS = PROJECT_ROOT / ".codex_deps"
if str(CODEX_DEPS) not in sys.path:
    sys.path.insert(0, str(CODEX_DEPS))

import numpy as np
import pandas as pd
import psycopg


STUDY_ID = "crrt_early_hypotension_28d_mortality"
STUDY_DIR = PROJECT_ROOT / "studies" / STUDY_ID
VERSION_DIR = SCRIPT_FILE.parent
OUTPUT_DIR = VERSION_DIR / "outputs"
V1_OUTPUT_DIR = STUDY_DIR / "01_extraction" / "versions" / "v1" / "outputs"

PRESSOR_DRUGS = [
    "norepinephrine",
    "epinephrine",
    "dopamine",
    "phenylephrine",
    "vasopressin",
]
V1_BASELINE_VASO_DRUGS = PRESSOR_DRUGS + ["dobutamine", "milrinone"]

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
    ]
    for column in numeric_cols:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")
    return df


def build_strict_landmark_base(candidates: pd.DataFrame) -> pd.DataFrame:
    base = candidates.copy()
    base = base[(base["adult_flag"] == 1) & (base["invalid_t0_flag"] == 0) & (~base["esrd_flag_strict"])].copy()
    base = base.sort_values(["subject_id", "t0", "stay_id"])
    base["first_subject_rank"] = base.groupby("subject_id").cumcount() + 1
    base = base[base["first_subject_rank"] == 1].copy()
    base["landmark_time"] = base["t0"] + pd.Timedelta(hours=6)
    base["icu_past_6h"] = (base["outtime"] > base["landmark_time"]).astype(int)
    base["alive_past_6h"] = (
        base["deathtime"].isna() | (base["deathtime"] > base["landmark_time"])
    ).astype(int)
    base = base[(base["icu_past_6h"] == 1) & (base["alive_past_6h"] == 1)].copy()
    return base


def last_before(df: pd.DataFrame, id_col: str, time_col: str, value_col: str, out_name: str) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=[id_col, out_name])
    temp = df.sort_values([id_col, time_col]).groupby(id_col).tail(1)
    return temp[[id_col, value_col]].rename(columns={value_col: out_name})


def median_before(df: pd.DataFrame, id_col: str, value_col: str, out_name: str) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=[id_col, out_name])
    return (
        df.groupby(id_col, as_index=False)[value_col]
        .median()
        .rename(columns={value_col: out_name})
    )


def valid_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def median_iqr(series: pd.Series, digits: int = 2) -> str:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return ""
    return f"{clean.median():.{digits}f} ({clean.quantile(0.25):.{digits}f}, {clean.quantile(0.75):.{digits}f})"


def rate_to_python(value):
    if pd.isna(value):
        return None
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        if math.isnan(float(value)):
            return None
        return float(value)
    return value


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


def aggregate_old_map_minutes(window_vitals: pd.DataFrame) -> pd.DataFrame:
    old_rows = window_vitals[window_vitals["mbp"].notna()].copy()
    if old_rows.empty:
        return pd.DataFrame(
            columns=[
                "subject_id",
                "stay_id",
                "t0",
                "map_minute",
                "map_value",
                "map_source",
                "raw_rows_in_minute",
                "window_flag",
            ]
        )

    grouped = (
        old_rows.groupby(["subject_id", "stay_id", "t0", "map_minute"], as_index=False)
        .agg(
            map_value=("mbp", "median"),
            raw_rows_in_minute=("mbp", "size"),
        )
    )
    grouped["map_source"] = "invasive"
    grouped["window_flag"] = np.where(grouped["map_minute"] < grouped["t0"], "pre1h", "0_6h")
    return grouped


def aggregate_revised_map_minutes(window_vitals: pd.DataFrame) -> pd.DataFrame:
    grouped_keys = ["subject_id", "stay_id", "t0", "map_minute"]
    base_group = (
        window_vitals.groupby(grouped_keys, as_index=False)
        .agg(raw_rows_in_minute=("stay_id", "size"))
    )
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
    revised = revised[
        ["subject_id", "stay_id", "t0", "map_minute", "map_value", "map_source", "raw_rows_in_minute", "window_flag"]
    ].copy()
    return revised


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
    post["minute_from_t0"] = ((post["map_minute"] - post["t0"]).dt.total_seconds() / 60.0)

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
        low_summary = (
            low.groupby("stay_id", as_index=False)
            .agg(
                first_low65_minute=("minute_from_t0", "min"),
                last_low65_minute=("minute_from_t0", "max"),
            )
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
    fill_zero_cols = [
        "map_n_points_0_6h",
        "map_hour_bin_coverage_0_6h",
        "any_low65_0_6h",
        "low65_n_points_0_6h",
        "recurrent_low65_0_6h",
    ]
    for column in fill_zero_cols:
        summary[column] = summary[column].fillna(0).astype(int)
    return summary


def build_map_source_audit(window_vitals: pd.DataFrame, base: pd.DataFrame) -> dict:
    coverage = pd.DataFrame({"stay_id": base["stay_id"]})
    any_mbp = (
        window_vitals.assign(any_mbp=window_vitals["mbp"].notna().astype(int))
        .groupby("stay_id", as_index=False)["any_mbp"]
        .max()
    )
    any_mbp_ni = (
        window_vitals.assign(any_mbp_ni=window_vitals["mbp_ni"].notna().astype(int))
        .groupby("stay_id", as_index=False)["any_mbp_ni"]
        .max()
    )
    coverage = coverage.merge(any_mbp, on="stay_id", how="left").merge(any_mbp_ni, on="stay_id", how="left")
    coverage[["any_mbp", "any_mbp_ni"]] = coverage[["any_mbp", "any_mbp_ni"]].fillna(0).astype(int)

    total = len(coverage)
    return {
        "landmark_base_n": total,
        "mbp_any_n": int(coverage["any_mbp"].sum()),
        "mbp_any_pct": round(100.0 * coverage["any_mbp"].mean(), 2),
        "mbp_ni_any_n": int(coverage["any_mbp_ni"].sum()),
        "mbp_ni_any_pct": round(100.0 * coverage["any_mbp_ni"].mean(), 2),
        "both_any_n": int(((coverage["any_mbp"] == 1) & (coverage["any_mbp_ni"] == 1)).sum()),
        "mbp_only_n": int(((coverage["any_mbp"] == 1) & (coverage["any_mbp_ni"] == 0)).sum()),
        "mbp_ni_only_n": int(((coverage["any_mbp"] == 0) & (coverage["any_mbp_ni"] == 1)).sum()),
        "neither_n": int(((coverage["any_mbp"] == 0) & (coverage["any_mbp_ni"] == 0)).sum()),
    }


def compare_old_revised(
    old_summary: pd.DataFrame,
    revised_summary: pd.DataFrame,
    current_frozen_n: int,
) -> tuple[dict, pd.DataFrame]:
    merged = old_summary.merge(
        revised_summary,
        on="stay_id",
        how="outer",
        suffixes=("_old", "_revised"),
    )

    old_assessable = old_summary[old_summary["map_n_points_0_6h"] > 0].copy()
    revised_assessable = revised_summary[revised_summary["map_n_points_0_6h"] > 0].copy()

    metrics = {
        "current_frozen_strict_cohort_n": int(current_frozen_n),
        "old_map_definition_assessable_n": int(len(old_assessable)),
        "revised_map_definition_assessable_n": int(len(revised_assessable)),
        "old_any_low65_n": int(old_assessable["any_low65_0_6h"].sum()),
        "old_any_low65_pct": round(100.0 * old_assessable["any_low65_0_6h"].mean(), 2),
        "revised_any_low65_n": int(revised_assessable["any_low65_0_6h"].sum()),
        "revised_any_low65_pct": round(100.0 * revised_assessable["any_low65_0_6h"].mean(), 2),
        "old_map_nadir_median_iqr": median_iqr(old_assessable["map_nadir_0_6h"], digits=1),
        "revised_map_nadir_median_iqr": median_iqr(revised_assessable["map_nadir_0_6h"], digits=1),
        "old_map_n_points_median_iqr": median_iqr(old_assessable["map_n_points_0_6h"], digits=1),
        "revised_map_n_points_median_iqr": median_iqr(revised_assessable["map_n_points_0_6h"], digits=1),
        "assessability_changed_stays_n": int(
            (
                (merged["map_n_points_0_6h_old"].fillna(0) > 0)
                != (merged["map_n_points_0_6h_revised"].fillna(0) > 0)
            ).sum()
        ),
        "map_point_count_changed_stays_n": int(
            (
                merged["map_n_points_0_6h_old"].fillna(-1)
                != merged["map_n_points_0_6h_revised"].fillna(-1)
            ).sum()
        ),
        "any_low65_changed_stays_n": int(
            (
                merged["any_low65_0_6h_old"].fillna(-1)
                != merged["any_low65_0_6h_revised"].fillna(-1)
            ).sum()
        ),
        "map_nadir_changed_stays_n": int(
            (
                merged["map_nadir_0_6h_old"].notna()
                & merged["map_nadir_0_6h_revised"].notna()
                & (merged["map_nadir_0_6h_old"].round(6) != merged["map_nadir_0_6h_revised"].round(6))
            ).sum()
        ),
        "final_n_drift_from_2034_flag": int(len(revised_assessable) != 2034),
    }
    return metrics, merged


def build_covariates(
    base: pd.DataFrame,
    revised_map_long: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    cohort = base.copy()

    charlson = tables["charlson"].drop_duplicates("hadm_id").copy()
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
    cohort = cohort.merge(charlson, on="hadm_id", how="left").merge(sepsis_pre_t0, on="stay_id", how="left")
    cohort["charlson_comorbidity_index"] = valid_numeric(cohort["charlson_comorbidity_index"]).fillna(0).astype(int)
    cohort["sepsis_flag"] = cohort["sepsis_flag"].fillna(0).astype(int)

    pre_map = revised_map_long[revised_map_long["window_flag"] == "pre1h"].copy()
    baseline_last = last_before(pre_map, "stay_id", "map_minute", "map_value", "baseline_map_last")
    baseline_median = median_before(pre_map, "stay_id", "map_value", "baseline_map_median")

    sofa = tables["sofa"].merge(cohort[["stay_id", "t0"]], on="stay_id", how="inner")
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
    vaso = vaso[(vaso["starttime"] < vaso["t0"]) & (vaso["endtime_filled"] > vaso["t0"] - pd.Timedelta(hours=6)) & vaso["any_vaso"]]
    vaso_flag = vaso[["stay_id"]].drop_duplicates().assign(baseline_vasopressor_use=1)

    bg = tables["bg"].merge(cohort[["hadm_id", "t0"]].drop_duplicates("hadm_id"), on="hadm_id", how="inner")
    bg = bg[(bg["charttime"] < bg["t0"]) & (bg["charttime"] >= bg["t0"] - pd.Timedelta(hours=24))].sort_values(["hadm_id", "charttime"])
    bg_last = pd.DataFrame({"hadm_id": cohort["hadm_id"].drop_duplicates()})
    for source_col, out_name in [
        ("lactate", "lactate_pre_t0"),
        ("ph", "ph_pre_t0"),
        ("bicarbonate", "bicarbonate_pre_t0"),
    ]:
        temp = last_before(bg[bg[source_col].notna()], "hadm_id", "charttime", source_col, out_name)
        bg_last = bg_last.merge(temp, on="hadm_id", how="left")

    chem = tables["chem"].merge(cohort[["hadm_id", "t0"]].drop_duplicates("hadm_id"), on="hadm_id", how="inner")
    chem = chem[(chem["charttime"] < chem["t0"]) & (chem["charttime"] >= chem["t0"] - pd.Timedelta(hours=24))].sort_values(["hadm_id", "charttime"])
    chem_last = pd.DataFrame({"hadm_id": cohort["hadm_id"].drop_duplicates()})
    for source_col, out_name in [("creatinine", "creatinine_pre_t0"), ("bun", "bun_pre_t0")]:
        temp = last_before(chem[chem[source_col].notna()], "hadm_id", "charttime", source_col, out_name)
        chem_last = chem_last.merge(temp, on="hadm_id", how="left")

    uo = tables["uo"].merge(cohort[["stay_id", "t0"]], on="stay_id", how="inner")
    uo = uo[(uo["charttime"] < uo["t0"]) & (uo["charttime"] >= uo["t0"] - pd.Timedelta(hours=24))]
    uo_sum = uo.groupby("stay_id", as_index=False)["urineoutput"].sum().rename(columns={"urineoutput": "urine_output_pre_t0_24h"})
    uo_sum.loc[uo_sum["urine_output_pre_t0_24h"] < 0, "urine_output_pre_t0_24h"] = np.nan

    cohort = (
        cohort.merge(baseline_last, on="stay_id", how="left")
        .merge(baseline_median, on="stay_id", how="left")
        .merge(sofa_last, on="stay_id", how="left")
        .merge(vent_flag, on="stay_id", how="left")
        .merge(vaso_flag, on="stay_id", how="left")
        .merge(bg_last, on="hadm_id", how="left")
        .merge(chem_last, on="hadm_id", how="left")
        .merge(uo_sum, on="stay_id", how="left")
    )

    cohort["invasive_ventilation_pre_t0"] = cohort["invasive_ventilation_pre_t0"].fillna(0).astype(int)
    cohort["baseline_vasopressor_use"] = cohort["baseline_vasopressor_use"].fillna(0).astype(int)
    cohort["in_hospital_mortality"] = cohort["hospital_expire_flag"].fillna(0).astype(int)
    cohort["death_time_used"] = cohort["deathtime"].where(cohort["deathtime"].notna(), cohort["dod_ts"])
    cohort["day_28_mortality"] = (
        cohort["death_time_used"].notna()
        & (cohort["death_time_used"] < cohort["t0"] + pd.Timedelta(days=28))
    ).astype(int)
    return cohort


def build_pressor_long(vaso: pd.DataFrame, cohort: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    anchor = cohort[["stay_id", "t0"]].drop_duplicates("stay_id")
    work = vaso.merge(anchor, on="stay_id", how="inner").copy()
    for drug in PRESSOR_DRUGS:
        work[drug] = valid_numeric(work[drug])

    work["endtime_effective"] = work["endtime"].fillna(work["t0"] + pd.Timedelta(hours=6))
    long = work.melt(
        id_vars=["stay_id", "t0", "starttime", "endtime", "endtime_effective"],
        value_vars=PRESSOR_DRUGS,
        var_name="drug_name",
        value_name="rate",
    )
    long["rate"] = valid_numeric(long["rate"])
    long["interval_invalid_flag"] = long["starttime"].isna() | (
        long["endtime"].notna() & (long["endtime"] < long["starttime"])
    )
    long["rate_abnormal_flag"] = long["rate"].notna() & (~np.isfinite(long["rate"]) | (long["rate"] < 0))
    long["pre1h_overlap_flag"] = (
        ~long["interval_invalid_flag"]
        & (long["starttime"] < long["t0"])
        & (long["endtime_effective"] > long["t0"] - pd.Timedelta(hours=1))
    )
    long["post6h_overlap_flag"] = (
        ~long["interval_invalid_flag"]
        & (long["starttime"] < long["t0"] + pd.Timedelta(hours=6))
        & (long["endtime_effective"] > long["t0"])
    )
    audit_rows = long[long["pre1h_overlap_flag"] | long["post6h_overlap_flag"]].copy()

    valid = audit_rows[
        (~audit_rows["interval_invalid_flag"])
        & (~audit_rows["rate_abnormal_flag"])
        & audit_rows["rate"].notna()
        & (audit_rows["rate"] > 0)
    ].copy()

    valid = (
        valid.groupby(["stay_id", "t0", "drug_name", "starttime", "endtime"], as_index=False)
        .agg(
            rate=("rate", "median"),
            pre1h_overlap_flag=("pre1h_overlap_flag", "max"),
            post6h_overlap_flag=("post6h_overlap_flag", "max"),
        )
    )
    return valid, audit_rows, long


def build_stay_drug_summary(pressor_long: pd.DataFrame, cohort: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    t0_map = cohort.set_index("stay_id")["t0"].to_dict()

    grouped = {}
    if not pressor_long.empty:
        for (stay_id, drug_name), group in pressor_long.groupby(["stay_id", "drug_name"]):
            grouped[(int(stay_id), str(drug_name))] = group.sort_values(["starttime", "endtime"])

    for stay_id, t0 in cohort[["stay_id", "t0"]].itertuples(index=False):
        stay_id = int(stay_id)
        t0 = pd.Timestamp(t0)
        post_window_end = t0 + pd.Timedelta(hours=6)
        for drug_name in PRESSOR_DRUGS:
            group = grouped.get((stay_id, drug_name))
            if group is None:
                rows.append(
                    {
                        "stay_id": stay_id,
                        "drug_name": drug_name,
                        "pre1h_any_use": 0,
                        "baseline_rate": np.nan,
                        "post0_6h_any_use": 0,
                        "post0_6h_max_rate": np.nan,
                        "new_agent": 0,
                        "rate_up20": 0,
                        "trigger_type": "",
                    }
                )
                continue

            work = group.copy()
            work["endtime_effective"] = work["endtime"].fillna(post_window_end)
            pre = work[work["pre1h_overlap_flag"] == 1].copy()
            post = work[work["post6h_overlap_flag"] == 1].copy()

            baseline_rate = np.nan
            if not pre.empty:
                running = pre[(pre["starttime"] < t0) & (pre["endtime_effective"] > t0)].copy()
                if not running.empty:
                    baseline_rate = running.sort_values(["starttime", "endtime_effective", "rate"]).iloc[-1]["rate"]
                else:
                    baseline_rate = pre.sort_values(["endtime_effective", "starttime", "rate"]).iloc[-1]["rate"]

            pre_any = int(not pre.empty)
            post_any = int(not post.empty)
            post_max = post["rate"].max() if post_any else np.nan
            new_agent = int((pre_any == 0) and (post_any == 1))
            rate_up20 = int(
                (pre_any == 1)
                and pd.notna(baseline_rate)
                and (baseline_rate > 0)
                and (post_any == 1)
                and (post_max >= baseline_rate * 1.2)
            )
            trigger_type = "new_agent" if new_agent else "rate_up20" if rate_up20 else ""

            rows.append(
                {
                    "stay_id": stay_id,
                    "drug_name": drug_name,
                    "pre1h_any_use": pre_any,
                    "baseline_rate": baseline_rate,
                    "post0_6h_any_use": post_any,
                    "post0_6h_max_rate": post_max,
                    "new_agent": new_agent,
                    "rate_up20": rate_up20,
                    "trigger_type": trigger_type,
                }
            )

    return pd.DataFrame(rows)


def build_pressor_audit(stay_drug_summary: pd.DataFrame, audit_rows: pd.DataFrame) -> list[dict]:
    rows: list[dict] = []
    for drug_name in PRESSOR_DRUGS:
        summary = stay_drug_summary[stay_drug_summary["drug_name"] == drug_name].copy()
        audit = audit_rows[audit_rows["drug_name"] == drug_name].copy()
        abnormal_rate_n = int((audit["rate_abnormal_flag"] | audit["interval_invalid_flag"]).sum())
        rows.append(
            {
                "drug_name": drug_name,
                "pre1h_any_use_n": int(summary["pre1h_any_use"].sum()),
                "post0_6h_any_use_n": int(summary["post0_6h_any_use"].sum()),
                "baseline_rate_median_iqr": median_iqr(summary.loc[summary["pre1h_any_use"] == 1, "baseline_rate"], digits=3),
                "post0_6h_max_rate_median_iqr": median_iqr(summary.loc[summary["post0_6h_any_use"] == 1, "post0_6h_max_rate"], digits=3),
                "rate_up20_n": int(summary["rate_up20"].sum()),
                "new_agent_n": int(summary["new_agent"].sum()),
                "abnormal_rate_n": abnormal_rate_n,
            }
        )
    return rows


def build_exposure_analytic(
    cohort: pd.DataFrame,
    map_summary: pd.DataFrame,
    stay_drug_summary: pd.DataFrame,
) -> pd.DataFrame:
    drug_rollup = (
        stay_drug_summary.groupby("stay_id", as_index=False)
        .agg(
            vaso_new_agent_0_6h=("new_agent", "max"),
            vaso_rate_up20_0_6h=("rate_up20", "max"),
        )
    )

    trigger_rows = stay_drug_summary[stay_drug_summary["trigger_type"] != ""].copy()
    if trigger_rows.empty:
        trigger_summary = pd.DataFrame(columns=["stay_id", "escalation_trigger_drugs"])
    else:
        trigger_rows["trigger_label"] = trigger_rows["drug_name"] + ":" + trigger_rows["trigger_type"]
        trigger_summary = (
            trigger_rows.groupby("stay_id")["trigger_label"]
            .apply(lambda values: ";".join(sorted(set(values))))
            .reset_index(name="escalation_trigger_drugs")
        )

    analytic = cohort[["stay_id"]].merge(map_summary, on="stay_id", how="left").merge(drug_rollup, on="stay_id", how="left").merge(trigger_summary, on="stay_id", how="left")
    analytic["vaso_new_agent_0_6h"] = analytic["vaso_new_agent_0_6h"].fillna(0).astype(int)
    analytic["vaso_rate_up20_0_6h"] = analytic["vaso_rate_up20_0_6h"].fillna(0).astype(int)
    analytic["vaso_escalation_0_6h"] = (
        (analytic["vaso_new_agent_0_6h"] == 1) | (analytic["vaso_rate_up20_0_6h"] == 1)
    ).astype(int)
    analytic["escalation_trigger_drugs"] = analytic["escalation_trigger_drugs"].fillna("")

    analytic["ehi_3level"] = np.select(
        [
            (analytic["any_low65_0_6h"] == 0) & (analytic["vaso_escalation_0_6h"] == 0),
            (analytic["any_low65_0_6h"] == 1)
            & (analytic["recurrent_low65_0_6h"] == 0)
            & (analytic["vaso_escalation_0_6h"] == 0),
            (analytic["recurrent_low65_0_6h"] == 1) | (analytic["vaso_escalation_0_6h"] == 1),
        ],
        [0, 1, 2],
        default=np.nan,
    )
    analytic["ehi_3level"] = pd.to_numeric(analytic["ehi_3level"], errors="coerce")
    return analytic


def build_descriptive_qc(
    patient_level: pd.DataFrame,
    exposure_analytic: pd.DataFrame,
    stay_drug_summary: pd.DataFrame,
) -> dict:
    merged = patient_level.merge(exposure_analytic, on="stay_id", how="inner")
    coverage = (
        merged["map_hour_bin_coverage_0_6h"]
        .value_counts(dropna=False)
        .sort_index()
        .to_dict()
    )
    ehi_counts = (
        merged["ehi_3level"].value_counts(dropna=False).sort_index().to_dict()
    )
    ehi_rates = (
        merged.groupby("ehi_3level", dropna=False)["day_28_mortality"]
        .agg(["sum", "count"])
        .reset_index()
    )
    recurrent_vaso_cross = pd.crosstab(
        merged["recurrent_low65_0_6h"],
        merged["vaso_escalation_0_6h"],
        dropna=False,
    )
    anylow_ehi_cross = pd.crosstab(
        merged["any_low65_0_6h"],
        merged["ehi_3level"],
        dropna=False,
    )

    trigger_counts = []
    for drug_name in PRESSOR_DRUGS:
        temp = stay_drug_summary[stay_drug_summary["drug_name"] == drug_name]
        trigger_counts.append(
            {
                "drug_name": drug_name,
                "new_agent_n": int(temp["new_agent"].sum()),
                "rate_up20_n": int(temp["rate_up20"].sum()),
            }
        )

    qc = {
        "patient_level_landmark_cohort_n": int(len(patient_level)),
        "map_n_points_0_6h_median_iqr": median_iqr(merged["map_n_points_0_6h"], digits=1),
        "map_hour_bin_coverage_distribution": {str(key): int(value) for key, value in coverage.items()},
        "map_n_points_lt3_n": int((merged["map_n_points_0_6h"] < 3).sum()),
        "map_n_points_lt3_pct": round(100.0 * (merged["map_n_points_0_6h"] < 3).mean(), 2),
        "any_low65_n": int(merged["any_low65_0_6h"].sum()),
        "any_low65_pct": round(100.0 * merged["any_low65_0_6h"].mean(), 2),
        "recurrent_low65_n": int(merged["recurrent_low65_0_6h"].sum()),
        "recurrent_low65_pct": round(100.0 * merged["recurrent_low65_0_6h"].mean(), 2),
        "vaso_escalation_n": int(merged["vaso_escalation_0_6h"].sum()),
        "vaso_escalation_pct": round(100.0 * merged["vaso_escalation_0_6h"].mean(), 2),
        "ehi_3level_counts": {str(int(key)) if pd.notna(key) else "nan": int(value) for key, value in ehi_counts.items()},
        "ehi_3level_28d_mortality": [
            {
                "ehi_3level": rate_to_python(row["ehi_3level"]),
                "deaths": int(row["sum"]),
                "n": int(row["count"]),
                "crude_rate_pct": round(100.0 * row["sum"] / row["count"], 2) if row["count"] else None,
            }
            for row in ehi_rates.to_dict(orient="records")
        ],
        "recurrent_low65_x_vaso_escalation": recurrent_vaso_cross.astype(int).to_dict(),
        "any_low65_x_ehi_3level": anylow_ehi_cross.astype(int).to_dict(),
        "drug_trigger_counts": trigger_counts,
    }
    return qc


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    current_frozen_main = pd.read_csv(V1_OUTPUT_DIR / "cohort_main.csv")
    current_frozen_n = int(len(current_frozen_main))
    current_frozen_actual_metrics = {
        "current_frozen_old_actual_any_low65_n": int(current_frozen_main["early_hypotension"].sum()),
        "current_frozen_old_actual_any_low65_pct": round(100.0 * current_frozen_main["early_hypotension"].mean(), 2),
        "current_frozen_old_actual_map_nadir_median_iqr": median_iqr(current_frozen_main["min_map_0_6h"], digits=1),
    }

    candidates = load_candidate_anchor()
    strict_landmark_base = build_strict_landmark_base(candidates)

    with psycopg.connect(conninfo()) as conn:
        tables = fetch_source_tables(conn, strict_landmark_base)

    window_vitals, invalid_map_counts = build_window_vitals(tables["vitals"], strict_landmark_base)
    map_source_audit = build_map_source_audit(window_vitals, strict_landmark_base)

    old_map_long = aggregate_old_map_minutes(window_vitals)
    revised_map_long_all = aggregate_revised_map_minutes(window_vitals)
    old_map_summary = summarize_map_minutes(old_map_long, strict_landmark_base["stay_id"])
    revised_map_summary = summarize_map_minutes(revised_map_long_all, strict_landmark_base["stay_id"])
    map_definition_audit, map_compare_detail = compare_old_revised(old_map_summary, revised_map_summary, current_frozen_n)

    revised_assessable_stays = revised_map_summary.loc[revised_map_summary["map_n_points_0_6h"] > 0, "stay_id"]
    patient_level = build_covariates(strict_landmark_base, revised_map_long_all, tables)
    patient_level = patient_level[patient_level["stay_id"].isin(revised_assessable_stays)].copy()

    revised_map_long = revised_map_long_all[revised_map_long_all["stay_id"].isin(patient_level["stay_id"])].copy()
    revised_map_summary = revised_map_summary[revised_map_summary["stay_id"].isin(patient_level["stay_id"])].copy()
    revised_map_source_counts = {
        "overall": {str(key): int(value) for key, value in revised_map_long["map_source"].value_counts().to_dict().items()},
        "post0_6h": {
            str(key): int(value)
            for key, value in revised_map_long.loc[revised_map_long["window_flag"] == "0_6h", "map_source"].value_counts().to_dict().items()
        },
        "pre1h": {
            str(key): int(value)
            for key, value in revised_map_long.loc[revised_map_long["window_flag"] == "pre1h", "map_source"].value_counts().to_dict().items()
        },
    }

    pressor_long, pressor_audit_rows, _ = build_pressor_long(tables["vaso"], patient_level)
    stay_drug_summary = build_stay_drug_summary(pressor_long, patient_level)
    pressor_audit = build_pressor_audit(stay_drug_summary, pressor_audit_rows)

    exposure_analytic = build_exposure_analytic(patient_level, revised_map_summary, stay_drug_summary)
    duplicate_stay_ids = int(exposure_analytic["stay_id"].duplicated().sum())
    unclassified_ehi_n = int(exposure_analytic["ehi_3level"].isna().sum())

    patient_level_out = patient_level[
        [
            "subject_id",
            "hadm_id",
            "stay_id",
            "pe_t0",
            "dr_t0",
            "t0_current_rule",
            "t0_earliest",
            "t0",
            "landmark_time",
            "t0_discordance_minutes",
            "t0_abs_discordance_minutes",
            "t0_reconciled_source",
            "t0_reconciliation_rule",
            "t0_discordance_gt_60m_flag",
            "derived_mode_hint",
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
            "bicarbonate_pre_t0",
            "creatinine_pre_t0",
            "bun_pre_t0",
            "urine_output_pre_t0_24h",
            "in_hospital_mortality",
            "day_28_mortality",
            "death_time_used",
        ]
    ].copy()

    patient_level_out.to_csv(OUTPUT_DIR / "patient_level_landmark_cohort.csv", index=False)
    revised_map_long.to_csv(OUTPUT_DIR / "map_long_pre1h_post6h.csv", index=False)
    pressor_long.to_csv(OUTPUT_DIR / "vasopressor_long_pre1h_post6h.csv", index=False)
    exposure_analytic.to_csv(OUTPUT_DIR / "exposure_analytic_0_6h.csv", index=False)

    descriptive_qc = build_descriptive_qc(patient_level_out, exposure_analytic, stay_drug_summary)
    stop_flags = {
        "final_n_drift_from_2034_flag": int(len(patient_level_out) != 2034),
        "exposure_analytic_duplicate_stay_id_flag": int(duplicate_stay_ids > 0),
        "ehi_unclassified_flag": int(unclassified_ehi_n > 0),
    }

    summary = {
        "source_audit_summary": {
            "current_old_analysis_map_field": "mimiciv_derived.vitalsign.mbp",
            "revised_map_rule": "mbp if available, otherwise mbp_ni",
            **map_source_audit,
            **invalid_map_counts,
            "revised_map_source_counts": revised_map_source_counts,
        },
        "map_definition_audit": {
            **map_definition_audit,
            **current_frozen_actual_metrics,
        },
        "vasopressor_audit": pressor_audit,
        "generated_intermediate_datasets": {
            "patient_level_landmark_cohort": str(OUTPUT_DIR / "patient_level_landmark_cohort.csv"),
            "map_long_pre1h_post6h": str(OUTPUT_DIR / "map_long_pre1h_post6h.csv"),
            "vasopressor_long_pre1h_post6h": str(OUTPUT_DIR / "vasopressor_long_pre1h_post6h.csv"),
            "exposure_analytic_0_6h": str(OUTPUT_DIR / "exposure_analytic_0_6h.csv"),
        },
        "ehi_descriptive_qc": descriptive_qc,
        "stop_flags": stop_flags,
    }

    print(json.dumps(summary, ensure_ascii=False, indent=2, default=rate_to_python))


if __name__ == "__main__":
    main()
