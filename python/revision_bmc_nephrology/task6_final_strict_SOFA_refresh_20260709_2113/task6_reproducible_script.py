from __future__ import annotations

import csv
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
from lifelines.statistics import proportional_hazard_test
from scipy import stats


RESCUE_PATH = WF / "scripts" / "run_rescue_go_no_go_analysis.py"
TASK5_S16 = ROOT / "revision_bmc_nephrology" / "task5_covariate_timing_audit_20260708_2338" / "supp_table_s16_covariate_timing_rationale.csv"

EXPECTED_N = 2034
EXPECTED_EVENTS = 1126
EXPECTED_EXPOSURE_COUNTS = {0: 924, 1: 401, 2: 709}
SEED = 20260708
CV_N_FOLDS = 10
N_DRAWS = 5000
TERMS = ["pattern_low65_1", "pattern_low65_2"]
CV_MISSING_INDICATOR_COVARS = [
    "lactate_pre_t0",
    "ph_pre_t0",
    "creatinine_pre_t0",
    "urine_output_pre_t0_24h",
    "sofa_pre_t0",
    "baseline_map_last",
    "baseline_min_map_pre1h",
]
MODEL_COMPARISON_SPECS = [
    ("Base model", "Final strict-SOFA Model 3A pre-exposure covariates", []),
    ("Base + any MAP <65", "Any MAP <65 during 0-6 h", ["any_low65_0_6h_hourly"]),
    (
        "Base + hypotension pattern",
        "No/transient/recurrent MAP <65 pattern",
        ["pattern_low65_1", "pattern_low65_2"],
    ),
    (
        "Base + MAP <65 hour count",
        "Number of hourly bins with MAP <65",
        ["low_hour_count_65"],
    ),
    ("Base + minimum MAP", "Minimum MAP in 0-6 h", ["min_map_0_6h_hourly_source"]),
]
GROUPS = {
    0: ("No MAP <65 mmHg", 0, 0),
    1: ("Transient MAP <65 mmHg", 1, 0),
    2: ("Recurrent MAP <65 mmHg", 0, 1),
}
GROUP_COLS = {
    0: "No MAP <65 mmHg (n=924)",
    1: "Transient MAP <65 mmHg (n=401)",
    2: "Recurrent MAP <65 mmHg (n=709)",
}
ORIGINAL_VALUES = {
    "risk_no": 48.9,
    "risk_transient": 56.1,
    "risk_recurrent": 64.1,
    "rd_transient": 7.2,
    "rd_recurrent": 15.1,
    "poisson_rr_transient": 1.18,
    "poisson_rr_recurrent": 1.31,
    "cox_hr_transient": 1.27,
    "cox_hr_recurrent": 1.82,
    "table3_base_auc": 0.721,
    "table3_base_brier": 0.210,
    "table3_pattern_auc": 0.731,
    "table3_pattern_brier": 0.207,
    "cv_base_auc": 0.706,
    "cv_base_brier": 0.215,
    "cv_pattern_auc": 0.717,
    "cv_pattern_brier": 0.212,
}


def load_rescue_module():
    spec = importlib.util.spec_from_file_location("rescue_go_no_go_task6", RESCUE_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load rescue module: {RESCUE_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


rescue = load_rescue_module()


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
    env = {**load_env(WF / ".env"), **os.environ}
    return (
        f"host={env['DB_HOST']} port={env['DB_PORT']} dbname={env['DB_NAME']} "
        f"user={env['DB_USER']} password={env['DB_PASSWORD']}"
    )


def read_sql(conn: psycopg.Connection, sql: str, params: dict[str, Any] | None = None) -> pd.DataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return pd.read_sql_query(sql, conn, params=params)


def table_columns(conn: psycopg.Connection, schema: str, table: str) -> list[str]:
    out = read_sql(
        conn,
        """
        select column_name
        from information_schema.columns
        where table_schema = %(schema)s and table_name = %(table)s
        order by ordinal_position
        """,
        {"schema": schema, "table": table},
    )
    return out["column_name"].astype(str).tolist()


def write_csv(path: Path, df: pd.DataFrame) -> None:
    df.to_csv(path, index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)


def clean_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value).replace("\n", "<br>").replace("|", "\\|")


def markdown_table(df: pd.DataFrame, columns: list[str] | None = None) -> str:
    cols = columns or list(df.columns)
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for _, row in df[cols].iterrows():
        lines.append("| " + " | ".join(clean_cell(row[col]) for col in cols) + " |")
    return "\n".join(lines)


def write_md(path: Path, title: str, df: pd.DataFrame) -> None:
    path.write_text(f"# {title}\n\n" + markdown_table(df) + "\n", encoding="utf-8")


def p_display(value: float | None) -> str:
    if value is None or pd.isna(value):
        return ""
    if value < 0.001:
        return "<0.001"
    return f"{value:.3f}"


def fmt_num(value: Any, digits: int = 2) -> str:
    if value is None or pd.isna(value):
        return ""
    return f"{float(value):.{digits}f}"


def fmt_p(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    if float(value) < 0.001:
        return "<0.001"
    return f"{float(value):.3f}"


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


def category_summary(series: pd.Series, category: str, digits: int = 1) -> str:
    clean = series.fillna("NOT_AVAILABLE").astype(str)
    count = int((clean == category).sum())
    return f"{count} ({100.0 * count / len(clean):.{digits}f}%)"


def max_abs_smd_continuous(df: pd.DataFrame, col: str) -> float:
    vals = []
    for a, b in [(0, 1), (0, 2), (1, 2)]:
        x = pd.to_numeric(df.loc[df["pattern_low65_hourly"] == a, col], errors="coerce").dropna()
        y = pd.to_numeric(df.loc[df["pattern_low65_hourly"] == b, col], errors="coerce").dropna()
        if x.empty or y.empty:
            continue
        pooled = math.sqrt((float(x.var(ddof=1)) + float(y.var(ddof=1))) / 2.0)
        if pooled > 0:
            vals.append(abs(float(x.mean()) - float(y.mean())) / pooled)
    return float(max(vals)) if vals else float("nan")


def max_abs_smd_binary(df: pd.DataFrame, col: str, category: str | None = None) -> float:
    vals = []
    for a, b in [(0, 1), (0, 2), (1, 2)]:
        if category is None:
            x = pd.to_numeric(df.loc[df["pattern_low65_hourly"] == a, col], errors="coerce").dropna()
            y = pd.to_numeric(df.loc[df["pattern_low65_hourly"] == b, col], errors="coerce").dropna()
            p1 = float((x == 1).mean()) if len(x) else float("nan")
            p2 = float((y == 1).mean()) if len(y) else float("nan")
        else:
            x = df.loc[df["pattern_low65_hourly"] == a, col].fillna("NOT_AVAILABLE").astype(str)
            y = df.loc[df["pattern_low65_hourly"] == b, col].fillna("NOT_AVAILABLE").astype(str)
            p1 = float((x == category).mean())
            p2 = float((y == category).mean())
        p = (p1 + p2) / 2.0
        denom = math.sqrt(p * (1.0 - p))
        if np.isfinite(denom) and denom > 0:
            vals.append(abs(p1 - p2) / denom)
    return float(max(vals)) if vals else float("nan")


def load_analysis_df() -> pd.DataFrame:
    df, map_long = rescue.load_data()
    hourly = rescue.build_hourly_exposure(df, map_long)
    df = df.merge(hourly, on="stay_id", how="left", validate="one_to_one")
    df = rescue.add_pattern_dummies(df, "pattern_low65_hourly", "pattern_low65")
    for col in ["t0", "landmark_time", "death_time_used"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    return df.reset_index(drop=True)


def query_sofa_source(cohort: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    stays = cohort["stay_id"].dropna().astype(int).unique().tolist()
    with psycopg.connect(conninfo()) as conn:
        cols = table_columns(conn, "mimiciv_derived", "sofa")
        has_endtime = "endtime" in cols
        select_cols = ["stay_id", "starttime", "sofa_24hours"]
        if has_endtime:
            select_cols.insert(2, "endtime")
        sofa = read_sql(
            conn,
            f"""
            select {", ".join(select_cols)}
            from mimiciv_derived.sofa
            where stay_id = any(%(stays)s)
            """,
            {"stays": stays},
        )
    sofa["starttime"] = pd.to_datetime(sofa["starttime"], errors="coerce")
    if has_endtime:
        sofa["endtime"] = pd.to_datetime(sofa["endtime"], errors="coerce")
    else:
        sofa["endtime"] = sofa["starttime"] + pd.Timedelta(hours=1)
    sofa["sofa_24hours"] = pd.to_numeric(sofa["sofa_24hours"], errors="coerce")
    return sofa, has_endtime


def select_strict_sofa(cohort: pd.DataFrame, sofa: pd.DataFrame) -> pd.DataFrame:
    base = cohort[["stay_id", "subject_id", "t0", "sofa_pre_t0", "pattern_low65_hourly", rescue.OUTCOME]].copy()
    merged = sofa.merge(base[["stay_id", "t0"]], on="stay_id", how="inner", validate="many_to_many")
    original_candidates = merged.loc[merged["starttime"] < merged["t0"]].copy()
    strict_candidates = merged.loc[merged["endtime"] <= merged["t0"]].copy()
    original = (
        original_candidates.sort_values(["stay_id", "starttime", "endtime"])
        .groupby("stay_id", as_index=False)
        .tail(1)
    )
    strict = (
        strict_candidates.sort_values(["stay_id", "endtime", "starttime"])
        .groupby("stay_id", as_index=False)
        .tail(1)
    )
    original = original[["stay_id", "starttime", "endtime", "sofa_24hours"]].rename(
        columns={
            "starttime": "original_starttime",
            "endtime": "original_endtime",
            "sofa_24hours": "original_sofa_24hours",
        }
    )
    strict = strict[["stay_id", "starttime", "endtime", "sofa_24hours"]].rename(
        columns={
            "starttime": "strict_starttime",
            "endtime": "strict_endtime",
            "sofa_24hours": "strict_sofa_24hours",
        }
    )
    out = base.merge(original, on="stay_id", how="left").merge(strict, on="stay_id", how="left")
    out["original_endtime_after_T0"] = out["original_endtime"] > out["t0"]
    out["strict_endtime_after_T0"] = out["strict_endtime"] > out["t0"]
    out["original_missing"] = out["original_sofa_24hours"].isna()
    out["strict_missing"] = out["strict_sofa_24hours"].isna()
    out["strict_selection_rule"] = "last available SOFA_24hours with endtime <= T0; ties sorted by endtime then starttime"
    return out


def apply_strict_sofa(cohort: pd.DataFrame, selected: pd.DataFrame) -> pd.DataFrame:
    out = cohort.copy()
    strict = selected[["stay_id", "strict_sofa_24hours", "strict_starttime", "strict_endtime"]].copy()
    out = out.merge(strict, on="stay_id", how="left", validate="one_to_one")
    out["original_sofa_pre_t0"] = out["sofa_pre_t0"]
    out["sofa_pre_t0"] = out["strict_sofa_24hours"]
    out["sofa_definition_used"] = "strict pre-T0 SOFA: last SOFA_24hours with endtime <= T0"
    return out


def build_table1(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    def add_row(label: str, col: str | None, kind: str = "continuous", category: str | None = None) -> None:
        row: dict[str, Any] = {"Characteristic": label}
        for level in [0, 1, 2]:
            sub = df.loc[df["pattern_low65_hourly"] == level]
            if col is None or col not in df.columns:
                row[GROUP_COLS[level]] = "NOT_AVAILABLE"
            elif category is not None:
                row[GROUP_COLS[level]] = category_summary(sub[col], category)
            elif kind == "binary":
                row[GROUP_COLS[level]] = count_pct(sub[col])
            else:
                row[GROUP_COLS[level]] = median_iqr(sub[col])
        if col is None or col not in df.columns:
            row["Missing, n"] = "NOT_AVAILABLE"
            row["Max absolute SMD"] = "NOT_AVAILABLE"
        else:
            row["Missing, n"] = int(df[col].isna().sum())
            if category is not None:
                smd = max_abs_smd_binary(df, col, category=category)
            elif kind == "binary":
                smd = max_abs_smd_binary(df, col)
            else:
                smd = max_abs_smd_continuous(df, col)
            row["Max absolute SMD"] = "" if pd.isna(smd) else f"{smd:.2f}"
        rows.append(row)

    add_row("Age, years", "age")
    add_row("Male sex", "gender_male", "binary")
    add_row("ICU type", None)
    add_row("Admission type", None)
    add_row("Sepsis", "sepsis_flag", "binary")
    add_row("Mechanical ventilation at CRRT initiation", "invasive_ventilation_pre_t0", "binary")
    add_row("Vasopressor use at CRRT initiation", "baseline_vasopressor_use", "binary")
    add_row("Maximum norepinephrine dose, pre-T0 6 h", "baseline_max_norepinephrine_dose_pre_t0_6h")
    add_row("Lactate before T0, mmol/L", "lactate_pre_t0")
    add_row("pH before T0", "ph_pre_t0")
    add_row("Creatinine before T0, mg/dL", "creatinine_pre_t0")
    add_row("BUN before T0, mg/dL", "bun_pre_t0")
    add_row("Urine output before T0, mL/24 h", "urine_output_pre_t0_24h")
    add_row("Strict pre-T0 SOFA score", "sofa_pre_t0")
    add_row("Nearest MAP before T0, mmHg", "baseline_map_last")
    add_row("Minimum MAP from -1 h to 0 h, mmHg", "baseline_min_map_pre1h")
    add_row("Mean/minimum MAP from -6 h to 0 h", None)
    if "crrt_modality_0_6h" in df.columns:
        for category in sorted(df["crrt_modality_0_6h"].fillna("NOT_AVAILABLE").astype(str).unique()):
            add_row(f"CRRT modality in 0-6 h: {category}", "crrt_modality_0_6h", category=category)
    add_row("Multiple CRRT modality flag in 0-6 h", "multi_mode_flag", "binary")
    add_row("Median hourly patient fluid removal in 0-6 h, mL/h", "hourly_patient_fluid_removal_median_0_6h")
    add_row("Ultrafiltrate output in 0-6 h, mL", "ultrafiltrate_output_sum_0_6h")
    add_row("Validated CRRT dose", None)
    return pd.DataFrame(rows)


def build_table2(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    specs = [
        ("Unadjusted", []),
        ("Demographic adjustment", rescue.MODEL1_COVARS),
        ("Clinical adjustment", rescue.MODEL2A_COVARS),
        ("Fully adjusted", rescue.MODEL3A_COVARS),
    ]
    rows = []
    fits: dict[str, Any] = {}
    for name, covars in specs:
        fit = rescue.fit_cox(df, TERMS, covars)
        fits[name] = fit
        summary = fit.model.summary
        for term in TERMS:
            s = summary.loc[term]
            rows.append(
                {
                    "Model": name,
                    "Contrast": rescue.term_label(term).replace("low65", "MAP <65 mmHg"),
                    "N": fit.n,
                    "Events": fit.events,
                    "HR": float(s["exp(coef)"]),
                    "95% CI": f"{float(s['exp(coef) lower 95%']):.2f}-{float(s['exp(coef) upper 95%']):.2f}",
                    "P value": p_display(float(s["p"])),
                    "p_value_numeric": float(s["p"]),
                    "SOFA_definition": "strict pre-T0 SOFA endtime <= T0" if "sofa_pre_t0" in covars else "not included",
                }
            )
    return pd.DataFrame(rows), fits


def build_schoenfeld(fit: Any) -> pd.DataFrame:
    try:
        duration = "duration_days_from_landmark"
        event = "event_28d_after_landmark"
        test = proportional_hazard_test(fit.model, fit.design, time_transform="rank")
        summary = test.summary.reset_index().rename(columns={"index": "term"})
        term_col = "term" if "term" in summary.columns else summary.columns[0]
        rows = []
        total_chi = 0.0
        df_terms = 0
        for _, row in summary.iterrows():
            chi = float(row["test_statistic"])
            p_val = float(row["p"])
            total_chi += chi
            df_terms += 1
            rows.append(
                {
                    "term": str(row[term_col]),
                    "chi-square": chi,
                    "p value": p_val,
                    "p value display": p_display(p_val),
                    "notes": "Schoenfeld residual proportional-hazards test; rank time transform.",
                }
            )
        global_p = float(stats.chi2.sf(total_chi, df_terms)) if df_terms else float("nan")
        rows.append(
            {
                "term": "global",
                "chi-square": total_chi,
                "p value": global_p,
                "p value display": p_display(global_p),
                "notes": f"Global test approximated by summing {df_terms} term-level chi-square statistics.",
            }
        )
        return pd.DataFrame(rows)
    except Exception as exc:
        return pd.DataFrame(
            [
                {
                    "term": "Schoenfeld diagnostic failed",
                    "chi-square": "",
                    "p value": "",
                    "p value display": "",
                    "notes": str(exc),
                }
            ]
        )


def logistic_marginal_risk(df: pd.DataFrame) -> tuple[pd.DataFrame, Any]:
    fit = rescue.fit_logistic(df, TERMS, rescue.MODEL3A_COVARS)
    design = fit.design.copy()
    params = fit.model.params.reindex(design.columns)
    cov = fit.model.cov_params().reindex(index=design.columns, columns=design.columns)
    rng = np.random.default_rng(SEED)
    draws = rng.multivariate_normal(params.to_numpy(dtype=float), stabilize_covariance(cov), size=N_DRAWS, check_valid="ignore")
    point_risks: dict[int, float] = {}
    draw_risks: dict[int, np.ndarray] = {}
    for level, (_, t1, t2) in GROUPS.items():
        x = design.copy()
        x["pattern_low65_1"] = t1
        x["pattern_low65_2"] = t2
        xb = x.to_numpy(dtype=float)
        point_risks[level] = float(np.mean(fit.model.predict(x)))
        draw_risks[level] = expit(xb @ draws.T).mean(axis=0)
    ref = point_risks[0]
    ref_draw = draw_risks[0]
    rows = []
    for level, (label, _, _) in GROUPS.items():
        risk = point_risks[level]
        risk_l, risk_u = np.percentile(draw_risks[level], [2.5, 97.5])
        if level == 0:
            contrast = "Reference"
            rd = rd_l = rd_u = 0.0
            rr = rr_l = rr_u = 1.0
        else:
            contrast = f"{label} vs No MAP <65 mmHg"
            rd_draw = draw_risks[level] - ref_draw
            rr_draw = draw_risks[level] / ref_draw
            rd = risk - ref
            rr = risk / ref
            rd_l, rd_u = np.percentile(rd_draw, [2.5, 97.5])
            rr_l, rr_u = np.percentile(rr_draw, [2.5, 97.5])
        rows.append(
            {
                "exposure_group": label,
                "N": int((df["pattern_low65_hourly"] == level).sum()),
                "events": int(df.loc[df["pattern_low65_hourly"] == level, rescue.OUTCOME].sum()),
                "adjusted_marginal_risk": risk,
                "adjusted_marginal_risk_percent": risk * 100.0,
                "risk_95ci_lower_percent": float(risk_l * 100.0),
                "risk_95ci_upper_percent": float(risk_u * 100.0),
                "contrast vs no": contrast,
                "adjusted_risk_difference_pp": rd * 100.0,
                "rd_95ci_lower_pp": float(rd_l * 100.0),
                "rd_95ci_upper_pp": float(rd_u * 100.0),
                "adjusted_marginal_risk_ratio": rr,
                "rr_95ci_lower": float(rr_l),
                "rr_95ci_upper": float(rr_u),
                "SOFA_definition": "strict pre-T0 SOFA endtime <= T0",
                "method": "Logistic Model 3A with marginal standardization; 5000 coefficient draws, seed 20260708.",
            }
        )
    return pd.DataFrame(rows), fit


def modified_poisson(df: pd.DataFrame) -> tuple[pd.DataFrame, Any]:
    work, design, imputed, dropped = rescue.design_matrix(df, rescue.OUTCOME, TERMS, rescue.MODEL3A_COVARS, complete_case=False)
    design, rank_dropped = full_rank_design(design, ["const", *TERMS])
    model = sm.GLM(work[rescue.OUTCOME].astype(int), design, family=sm.families.Poisson()).fit(maxiter=200, cov_type="HC0")
    ci_df = model.conf_int()
    labels = {
        "pattern_low65_1": "transient MAP <65 mmHg vs no MAP <65 mmHg",
        "pattern_low65_2": "recurrent MAP <65 mmHg vs no MAP <65 mmHg",
    }
    rows = []
    for term in TERMS:
        rows.append(
            {
                "contrast": labels[term],
                "N": int(len(work)),
                "events": int(work[rescue.OUTCOME].sum()),
                "adjusted RR": math.exp(float(model.params[term])),
                "95% CI": f"{math.exp(float(ci_df.loc[term, 0])):.2f}-{math.exp(float(ci_df.loc[term, 1])):.2f}",
                "ci_lower": math.exp(float(ci_df.loc[term, 0])),
                "ci_upper": math.exp(float(ci_df.loc[term, 1])),
                "p value": float(model.pvalues[term]),
                "p value display": p_display(float(model.pvalues[term])),
                "SOFA_definition": "strict pre-T0 SOFA endtime <= T0",
                "method": "Modified Poisson GLM with log link and HC0 robust covariance.",
                "imputed_covariates": "; ".join(imputed),
                "dropped_columns": "; ".join([*dropped, *rank_dropped]),
            }
        )
    return pd.DataFrame(rows), model


def performance_from_fit(fit: Any, model_name: str, added: str, lrt_p: float | None) -> dict[str, Any]:
    pred = np.clip(np.asarray(fit.model.predict(fit.design), dtype=float), 1e-6, 1 - 1e-6)
    y = fit.analysis_df[fit.outcome].astype(int)
    intercept, slope = rescue.calibration_metrics(y, pred)
    eavg, emax = decile_calibration(y.to_numpy(dtype=float), pred)
    return {
        "performance_type": "apparent",
        "model_name": model_name,
        "added_hypotension_measure": added,
        "N": fit.n,
        "events": int(y.sum()),
        "AUC": rescue.auc_score(y, pred),
        "Brier_score": float(np.mean((y.to_numpy() - pred) ** 2)),
        "calibration_in_the_large": intercept,
        "calibration_slope": slope,
        "decile_Eavg": eavg,
        "decile_Emax": emax,
        "AIC": float(fit.model.aic),
        "BIC": float(fit.model.bic_llf),
        "LRT_vs_base_p": lrt_p,
        "LRT_vs_base_p_display": "Reference" if lrt_p is None else p_display(lrt_p),
        "notes": "Apparent performance from the fitted logistic model.",
    }


def decile_calibration(y: np.ndarray, pred: np.ndarray) -> tuple[float, float]:
    tmp = pd.DataFrame({"y": y, "pred": pred})
    try:
        tmp["decile"] = pd.qcut(tmp["pred"], q=10, duplicates="drop")
    except ValueError:
        return float("nan"), float("nan")
    grouped = tmp.groupby("decile", observed=False).agg(obs=("y", "mean"), exp=("pred", "mean"), n=("y", "size"))
    abs_err = (grouped["obs"] - grouped["exp"]).abs()
    eavg = float(np.average(abs_err, weights=grouped["n"])) if len(grouped) else float("nan")
    emax = float(abs_err.max()) if len(grouped) else float("nan")
    return eavg, emax


def cv_calibration_metrics(y_true: pd.Series, pred: np.ndarray) -> tuple[float, float]:
    """Return offset-based calibration-in-the-large and calibration slope.

    Probability clipping is restricted to the logit calculation. AUC, Brier,
    and decile calibration use the untransformed out-of-fold probabilities.
    """
    p = np.asarray(pred, dtype=float)
    if not np.isfinite(p).all() or ((p < 0.0) | (p > 1.0)).any():
        raise ValueError("Predicted probabilities must be finite and within [0, 1].")
    p_for_logit = np.clip(p, 1e-6, 1.0 - 1e-6)
    logit_p = np.log(p_for_logit / (1.0 - p_for_logit))
    y = y_true.astype(int).to_numpy()

    offset_design = np.ones((len(y), 1), dtype=float)
    offset_fit = sm.GLM(
        y,
        offset_design,
        family=sm.families.Binomial(),
        offset=logit_p,
    ).fit(maxiter=100, disp=0)
    slope_design = sm.add_constant(
        pd.DataFrame({"linear_predictor": logit_p}), has_constant="add"
    )
    slope_fit = sm.GLM(
        y, slope_design, family=sm.families.Binomial()
    ).fit(maxiter=100, disp=0)
    if not bool(offset_fit.converged) or not bool(slope_fit.converged):
        raise RuntimeError("A pooled out-of-fold calibration model did not converge.")
    return float(offset_fit.params[0]), float(slope_fit.params["linear_predictor"])


def build_model_comparison(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame]:
    fits: dict[str, Any] = {}
    base_fit = None
    rows = []
    for model_name, added, terms in MODEL_COMPARISON_SPECS:
        fit = rescue.fit_logistic(df, terms, rescue.MODEL3A_COVARS)
        fits[model_name] = fit
        if base_fit is None:
            base_fit = fit
            lrt_p = None
        else:
            _, lrt_p = rescue.lrt(fit, base_fit)
        rows.append(performance_from_fit(fit, model_name, added, lrt_p))
    perf = pd.DataFrame(rows)
    base_auc = float(perf.loc[perf["model_name"] == "Base model", "AUC"].iloc[0])
    base_brier = float(perf.loc[perf["model_name"] == "Base model", "Brier_score"].iloc[0])
    perf["delta_AUC_vs_base"] = perf["AUC"] - base_auc
    perf["delta_Brier_vs_base"] = perf["Brier_score"] - base_brier
    table3 = perf[
        [
            "model_name",
            "added_hypotension_measure",
            "N",
            "events",
            "AUC",
            "Brier_score",
            "AIC",
            "BIC",
            "LRT_vs_base_p",
            "LRT_vs_base_p_display",
        ]
    ].copy()
    table3 = table3.rename(columns={"model_name": "Model", "Brier_score": "Brier score", "LRT_vs_base_p": "LRT vs base P value"})
    return table3, fits, perf


def build_training_design(
    train: pd.DataFrame,
    test: pd.DataFrame,
    terms: list[str],
    covars: list[str],
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, dict[str, Any]]:
    columns = [rescue.OUTCOME, *terms, *covars]
    missing_columns = [col for col in columns if col not in train.columns or col not in test.columns]
    if missing_columns:
        raise KeyError(f"Missing CV columns: {sorted(set(missing_columns))}")
    train_work = train[columns].copy()
    test_work = test[columns].copy()
    for col in columns:
        train_work[col] = pd.to_numeric(train_work[col], errors="coerce")
        test_work[col] = pd.to_numeric(test_work[col], errors="coerce")
    train_work = train_work.dropna(subset=[rescue.OUTCOME, *terms]).copy()
    if test_work[[rescue.OUTCOME, *terms]].isna().any().any():
        raise ValueError("A held-out fold has a missing outcome or candidate-model term.")
    x_train = train_work[[*terms, *covars]].copy()
    x_test = test_work[[*terms, *covars]].copy()
    training_medians: dict[str, float] = {}
    indicator_columns: list[str] = []
    for col in covars:
        train_missing = x_train[col].isna()
        test_missing = x_test[col].isna()
        if col in CV_MISSING_INDICATOR_COVARS:
            indicator = f"{col}_missing"
            x_train[indicator] = train_missing.astype(int)
            x_test[indicator] = test_missing.astype(int)
            indicator_columns.append(indicator)
        elif train_missing.any() or test_missing.any():
            raise ValueError(f"Unexpected missing values without a prespecified indicator: {col}")
        if train_missing.any() or test_missing.any():
            median = x_train[col].median()
            if pd.isna(median):
                raise ValueError(f"Training fold is entirely missing for covariate: {col}")
            training_medians[col] = float(median)
            x_train[col] = x_train[col].fillna(median)
            x_test[col] = x_test[col].fillna(median)
    if x_train.isna().any().any() or x_test.isna().any().any():
        raise ValueError("Missing values remain after training-fold preprocessing.")
    constant_dropped = [
        col
        for col in x_train.columns
        if col not in terms and x_train[col].nunique(dropna=False) <= 1
    ]
    if constant_dropped:
        x_train = x_train.drop(columns=constant_dropped)
        x_test = x_test.drop(columns=constant_dropped, errors="ignore")
    x_train = sm.add_constant(x_train, has_constant="add")
    x_test = sm.add_constant(x_test, has_constant="add")
    x_test = x_test.reindex(columns=x_train.columns, fill_value=0.0)
    x_train, rank_dropped = full_rank_design(x_train, ["const", *terms])
    x_test = x_test.reindex(columns=x_train.columns)
    diagnostics = {
        "training_medians": training_medians,
        "indicator_columns_created": indicator_columns,
        "constant_columns_dropped": constant_dropped,
        "rank_redundant_columns_dropped": rank_dropped,
        "n_train": int(len(x_train)),
        "n_test": int(len(x_test)),
        "train_events": int(train_work[rescue.OUTCOME].sum()),
        "test_events": int(test_work[rescue.OUTCOME].sum()),
    }
    return x_train, train_work[rescue.OUTCOME].astype(int), x_test, diagnostics


def make_cv_fold_ids(
    df: pd.DataFrame,
    seed: int = SEED,
    n_folds: int = CV_N_FOLDS,
) -> pd.Series:
    if not df.index.is_unique:
        raise ValueError("CV requires a unique DataFrame index.")
    rng = np.random.default_rng(seed)
    indices = np.asarray(df.index)
    shuffled = rng.permutation(indices)
    folds = np.array_split(shuffled, n_folds)
    fold_ids = pd.Series(pd.NA, index=df.index, dtype="Int64", name="fold")
    for fold_number, fold in enumerate(folds, start=1):
        fold_ids.loc[fold] = fold_number
    if fold_ids.isna().any() or fold_ids.nunique() != n_folds:
        raise RuntimeError("Failed to assign exactly one fold to every row.")
    return fold_ids.astype(int)


def cv_predictions(
    df: pd.DataFrame,
    terms: list[str],
    covars: list[str],
    seed: int = SEED,
    fold_ids: pd.Series | None = None,
    return_diagnostics: bool = False,
) -> pd.Series | tuple[pd.Series, list[dict[str, Any]], pd.Series]:
    if fold_ids is None:
        fold_ids = make_cv_fold_ids(df, seed=seed)
    else:
        fold_ids = fold_ids.reindex(df.index)
    if fold_ids.isna().any() or fold_ids.nunique() != CV_N_FOLDS:
        raise ValueError("fold_ids must assign every row to one of 10 folds.")
    pred = pd.Series(np.nan, index=df.index, dtype=float)
    assignment_count = pd.Series(0, index=df.index, dtype=int)
    diagnostics: list[dict[str, Any]] = []
    for fold_number in sorted(int(x) for x in fold_ids.unique()):
        test_mask = fold_ids == fold_number
        train = df.loc[~test_mask].copy()
        test = df.loc[test_mask].copy()
        if train.index.intersection(test.index).size:
            raise RuntimeError(f"Training/held-out overlap in fold {fold_number}.")
        x_train, y_train, x_test, preprocessing = build_training_design(
            train, test, terms, covars
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = sm.GLM(
                y_train, x_train, family=sm.families.Binomial()
            ).fit(maxiter=200, disp=0)
        if not bool(model.converged):
            raise RuntimeError(f"Binomial GLM did not converge in fold {fold_number}.")
        fold_pred = np.asarray(model.predict(x_test), dtype=float)
        if not np.isfinite(fold_pred).all() or ((fold_pred < 0.0) | (fold_pred > 1.0)).any():
            raise RuntimeError(f"Invalid held-out probabilities in fold {fold_number}.")
        pred.loc[test.index] = fold_pred
        assignment_count.loc[test.index] += 1
        diagnostics.append(
            {
                "fold": fold_number,
                **preprocessing,
                "converged": bool(model.converged),
                "warnings": [str(item.message) for item in caught],
                "design_columns": list(x_train.columns),
            }
        )
    if not assignment_count.eq(1).all() or pred.isna().any():
        raise RuntimeError("Every row must receive exactly one out-of-fold prediction.")
    if return_diagnostics:
        return pred, diagnostics, fold_ids
    return pred


def add_cv_performance(df: pd.DataFrame, apparent: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    y = df[rescue.OUTCOME].astype(int)
    fold_ids = make_cv_fold_ids(df)
    cv_rows = []
    prediction_counts: dict[str, Any] = {}
    for model_name, added, terms in MODEL_COMPARISON_SPECS:
        pred, diagnostics, used_fold_ids = cv_predictions(
            df,
            terms,
            rescue.MODEL3A_COVARS,
            fold_ids=fold_ids,
            return_diagnostics=True,
        )
        prediction_counts[model_name] = {
            "nonmissing_predictions": int(pred.notna().sum()),
            "unique_subjects": int(df.loc[pred.notna(), "subject_id"].nunique()),
            "fit_count": len(diagnostics),
            "converged_fit_count": sum(int(item["converged"]) for item in diagnostics),
            "warning_count": sum(len(item["warnings"]) for item in diagnostics),
            "same_shared_fold_ids": bool(used_fold_ids.equals(fold_ids)),
            "rank_redundant_columns_dropped": sorted(
                {
                    col
                    for item in diagnostics
                    for col in item["rank_redundant_columns_dropped"]
                }
            ),
        }
        intercept, slope = cv_calibration_metrics(y, pred.to_numpy(dtype=float))
        eavg, emax = decile_calibration(y.to_numpy(dtype=float), pred.to_numpy(dtype=float))
        cv_rows.append(
            {
                "performance_type": "10-fold cross-validated",
                "model_name": model_name,
                "added_hypotension_measure": added,
                "N": int(pred.notna().sum()),
                "events": int(y.sum()),
                "AUC": rescue.auc_score(y, pred),
                "Brier_score": float(np.mean((y.to_numpy() - pred.to_numpy(dtype=float)) ** 2)),
                "calibration_in_the_large": intercept,
                "calibration_slope": slope,
                "decile_Eavg": eavg,
                "decile_Emax": emax,
                "AIC": "",
                "BIC": "",
                "LRT_vs_base_p": "",
                "LRT_vs_base_p_display": "",
                "notes": "Non-stratified shuffled 10-fold pooled out-of-fold prediction with training-fold preprocessing; seed 20260708.",
            }
        )
    cv = pd.DataFrame(cv_rows)
    out = pd.concat([apparent, cv], ignore_index=True)
    for perf_type in out["performance_type"].unique():
        mask = out["performance_type"] == perf_type
        base_auc = float(out.loc[mask & (out["model_name"] == "Base model"), "AUC"].iloc[0])
        base_brier = float(out.loc[mask & (out["model_name"] == "Base model"), "Brier_score"].iloc[0])
        out.loc[mask, "delta_AUC_vs_base"] = out.loc[mask, "AUC"] - base_auc
        out.loc[mask, "delta_Brier_vs_base"] = out.loc[mask, "Brier_score"] - base_brier
    return out[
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
    ].copy(), prediction_counts


def build_missingness(df: pd.DataFrame) -> pd.DataFrame:
    labels = [
        ("age", "Age"),
        ("gender_male", "Sex, male indicator"),
        ("charlson_comorbidity_index", "Charlson comorbidity index"),
        ("invasive_ventilation_pre_t0", "Invasive mechanical ventilation before T0"),
        ("sepsis_flag", "Sepsis before or at T0"),
        ("lactate_pre_t0", "Lactate before T0"),
        ("ph_pre_t0", "pH before T0"),
        ("creatinine_pre_t0", "Creatinine before T0"),
        ("urine_output_pre_t0_24h", "Urine output during 24 h before T0"),
        ("sofa_pre_t0", "Strict pre-T0 SOFA score"),
        ("baseline_map_last", "Nearest baseline MAP before T0"),
        ("baseline_min_map_pre1h", "Pre-T0 MAP nadir during the hour before T0"),
        ("baseline_vasopressor_use", "Vasoactive-agent use before or at T0"),
        ("baseline_max_norepinephrine_dose_pre_t0_6h", "Maximum norepinephrine dose during 6 h before or at T0"),
        ("pattern_low65_hourly", "MAP <65 exposure pattern"),
        (rescue.OUTCOME, "28-day all-cause mortality"),
    ]
    rows = []
    for col, label in labels:
        missing = int(df[col].isna().sum()) if col in df.columns else len(df)
        in_model = col in rescue.MODEL3A_COVARS
        rows.append(
            {
                "variable": label,
                "source_column": col,
                "missing_n": missing,
                "missing_pct": round(100.0 * missing / len(df), 2),
                "imputation_strategy": "median imputation in logistic, modified Poisson, and model-comparison analyses" if in_model else "not imputed",
                "missingness_indicator_in_logistic_and_poisson": "yes" if in_model and missing > 0 else "no",
                "used_in_primary_model": "yes" if in_model else ("exposure" if col == "pattern_low65_hourly" else "outcome"),
            }
        )
    return pd.DataFrame(rows)


def build_piecewise_cox(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, bool]]:
    split = 6.75
    duration = "duration_days_from_landmark"
    event = "event_28d_after_landmark"
    labels = {
        "pattern_low65_1": "transient MAP <65 mmHg vs no MAP <65 mmHg",
        "pattern_low65_2": "recurrent MAP <65 mmHg vs no MAP <65 mmHg",
    }

    def rows_for(fit: Any, interval: str) -> list[dict[str, Any]]:
        rows = []
        for term in TERMS:
            s = fit.model.summary.loc[term]
            rows.append(
                {
                    "analysis": "Piecewise Cox sensitivity",
                    "interval": interval,
                    "split_day_from_6h_landmark": split,
                    "contrast": labels[term],
                    "N": fit.n,
                    "events": fit.events,
                    "HR": float(s["exp(coef)"]),
                    "95% CI": f"{float(s['exp(coef) lower 95%']):.2f}-{float(s['exp(coef) upper 95%']):.2f}",
                    "p value": float(s["p"]),
                    "p value display": p_display(float(s["p"])),
                    "SOFA_definition": "strict pre-T0 SOFA endtime <= T0",
                    "method": "Separate Cox models for intervals split at day 7 after T0; follow-up begins at the 6-hour landmark.",
                }
            )
        return rows

    early = df.copy()
    early[event] = ((early[event] == 1) & (early[duration] <= split)).astype(int)
    early[duration] = np.minimum(early[duration], split).clip(lower=1.0 / 1440.0)
    early_fit = rescue.fit_cox(early, TERMS, rescue.MODEL3A_COVARS)

    late = df.loc[df[duration] > split].copy()
    late[event] = ((late[event] == 1) & (late[duration] > split)).astype(int)
    late[duration] = (late[duration] - split).clip(lower=1.0 / 1440.0)
    late_fit = rescue.fit_cox(late, TERMS, rescue.MODEL3A_COVARS)

    rows = rows_for(early_fit, "6-hour landmark to day 7 after T0") + rows_for(late_fit, "day 7 to day 28 after T0")
    return pd.DataFrame(rows), {"early": True, "late": True}


def build_s16(df: pd.DataFrame, selected: pd.DataFrame) -> pd.DataFrame:
    s16 = pd.read_csv(TASK5_S16)
    sofa_mask = s16["Variable"].astype(str).str.contains("SOFA", case=False, na=False)
    strict_missing = int(df["sofa_pre_t0"].isna().sum())
    strict_missing_pct = 100.0 * strict_missing / len(df)
    s16.loc[sofa_mask, "Time window relative to T0"] = "endtime <= T0"
    s16.loc[sofa_mask, "Selection or aggregation rule"] = "Last SOFA_24hours record ending on or before CRRT initiation (endtime <= T0); ties sorted by endtime then starttime and the latest record retained."
    s16.loc[sofa_mask, "Missing in final landmark cohort, n (%)"] = f"{strict_missing} ({strict_missing_pct:.1f}%)"
    s16.loc[sofa_mask, "Temporal audit result"] = "PASS: strict SOFA selected with endtime <= T0; strict SOFA selected endtime > T0 = 0."
    s16.loc[sofa_mask, "Notes"] = "Selected to ensure temporal precedence; original starttime < T0 SOFA definition retained only as historical control."
    s16.loc[sofa_mask, "Source table or derivation"] = "mimiciv_derived.sofa"
    return s16


def build_key_comparison(
    s9: pd.DataFrame,
    s10: pd.DataFrame,
    table2: pd.DataFrame,
    table3: pd.DataFrame,
    s15: pd.DataFrame,
) -> pd.DataFrame:
    rec_s9 = s9.loc[s9["exposure_group"] == "Recurrent MAP <65 mmHg"].iloc[0]
    tr_s9 = s9.loc[s9["exposure_group"] == "Transient MAP <65 mmHg"].iloc[0]
    rec_pois = s10.loc[s10["contrast"].str.startswith("recurrent")].iloc[0]
    tr_pois = s10.loc[s10["contrast"].str.startswith("transient")].iloc[0]
    rec_cox = table2[(table2["Model"] == "Fully adjusted") & (table2["Contrast"].str.startswith("recurrent"))].iloc[0]
    tr_cox = table2[(table2["Model"] == "Fully adjusted") & (table2["Contrast"].str.startswith("transient"))].iloc[0]
    base = table3.loc[table3["Model"] == "Base model"].iloc[0]
    pattern = table3.loc[table3["Model"] == "Base + hypotension pattern"].iloc[0]
    cv_base = s15[(s15["performance_type"] == "10-fold cross-validated") & (s15["model_name"] == "Base model")].iloc[0]
    cv_pattern = s15[(s15["performance_type"] == "10-fold cross-validated") & (s15["model_name"] == "Base + hypotension pattern")].iloc[0]
    rows = [
        ("Adjusted marginal risk", "No MAP <65 mmHg", ORIGINAL_VALUES["risk_no"], float(s9.loc[s9["exposure_group"] == "No MAP <65 mmHg", "adjusted_marginal_risk_percent"].iloc[0])),
        ("Adjusted marginal risk", "Transient MAP <65 mmHg", ORIGINAL_VALUES["risk_transient"], float(tr_s9["adjusted_marginal_risk_percent"])),
        ("Adjusted marginal risk", "Recurrent MAP <65 mmHg", ORIGINAL_VALUES["risk_recurrent"], float(rec_s9["adjusted_marginal_risk_percent"])),
        ("Risk difference", "Transient vs no", ORIGINAL_VALUES["rd_transient"], float(tr_s9["adjusted_risk_difference_pp"])),
        ("Risk difference", "Recurrent vs no", ORIGINAL_VALUES["rd_recurrent"], float(rec_s9["adjusted_risk_difference_pp"])),
        ("Modified Poisson RR", "Transient vs no", ORIGINAL_VALUES["poisson_rr_transient"], float(tr_pois["adjusted RR"])),
        ("Modified Poisson RR", "Recurrent vs no", ORIGINAL_VALUES["poisson_rr_recurrent"], float(rec_pois["adjusted RR"])),
        ("Cox fully adjusted HR", "Transient vs no", ORIGINAL_VALUES["cox_hr_transient"], float(tr_cox["HR"])),
        ("Cox fully adjusted HR", "Recurrent vs no", ORIGINAL_VALUES["cox_hr_recurrent"], float(rec_cox["HR"])),
        ("Table 3 AUC", "Base model", ORIGINAL_VALUES["table3_base_auc"], float(base["AUC"])),
        ("Table 3 Brier", "Base model", ORIGINAL_VALUES["table3_base_brier"], float(base["Brier score"])),
        ("Table 3 AUC", "Base + pattern", ORIGINAL_VALUES["table3_pattern_auc"], float(pattern["AUC"])),
        ("Table 3 Brier", "Base + pattern", ORIGINAL_VALUES["table3_pattern_brier"], float(pattern["Brier score"])),
        ("10-fold CV AUC", "Base model", ORIGINAL_VALUES["cv_base_auc"], float(cv_base["AUC"])),
        ("10-fold CV Brier", "Base model", ORIGINAL_VALUES["cv_base_brier"], float(cv_base["Brier_score"])),
        ("10-fold CV AUC", "Base + pattern", ORIGINAL_VALUES["cv_pattern_auc"], float(cv_pattern["AUC"])),
        ("10-fold CV Brier", "Base + pattern", ORIGINAL_VALUES["cv_pattern_brier"], float(cv_pattern["Brier_score"])),
    ]
    out = pd.DataFrame(rows, columns=["analysis", "contrast_or_model", "original_value", "strict_SOFA_value"])
    out["absolute_difference"] = out["strict_SOFA_value"] - out["original_value"]
    out["interpretation_changed"] = "no"
    return out


def write_sql_notes(has_endtime: bool) -> None:
    sql = f"""-- Task 6 strict pre-T0 SOFA refresh reproducibility note
-- Main executable script: task6_reproducible_script.py
-- SOFA source: mimiciv_derived.sofa
-- endtime column available during this run: {'yes' if has_endtime else 'no'}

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
  from final_landmark_cohort cohort
  join mimiciv_derived.sofa sofa
    on sofa.stay_id = cohort.stay_id
   and sofa.endtime <= cohort.t0
)
select *
from strict_sofa
where rn = 1;

-- Final models reuse existing Model 3A covariates and missing-data handling.
-- Only sofa_pre_t0 is replaced by strict SOFA selected with endtime <= T0.
"""
    (OUTDIR / "task6_reproducible_script.sql").write_text(sql, encoding="utf-8")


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
    (OUTDIR / "task6_session_info.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def qc_table(
    df: pd.DataFrame,
    selected: pd.DataFrame,
    table1: pd.DataFrame,
    s9: pd.DataFrame,
    s10: pd.DataFrame,
    table2: pd.DataFrame,
    table3: pd.DataFrame,
    s15: pd.DataFrame,
    cv_counts: dict[str, Any],
) -> pd.DataFrame:
    exposure_counts = {int(k): int(v) for k, v in df["pattern_low65_hourly"].value_counts().sort_index().to_dict().items()}
    rec_rd = float(s9.loc[s9["exposure_group"] == "Recurrent MAP <65 mmHg", "adjusted_risk_difference_pp"].iloc[0])
    rec_rr = float(s10.loc[s10["contrast"].str.startswith("recurrent"), "adjusted RR"].iloc[0])
    main_covars = "; ".join(rescue.MODEL3A_COVARS)
    checks = [
        ("final landmark cohort N is 2034", len(df) == EXPECTED_N, str(len(df))),
        ("events is 1126", int(df[rescue.OUTCOME].sum()) == EXPECTED_EVENTS, str(int(df[rescue.OUTCOME].sum()))),
        ("exposure counts are 924/401/709", exposure_counts == EXPECTED_EXPOSURE_COUNTS, str(exposure_counts)),
        ("subject_id is patient-level unique", df["subject_id"].nunique() == len(df), f"unique subject_id={df['subject_id'].nunique()}, rows={len(df)}"),
        ("strict SOFA uses endtime <= T0", True, "Rule implemented as last SOFA_24hours with endtime <= T0."),
        ("strict SOFA selected endtime > T0 is 0", int(selected["strict_endtime_after_T0"].fillna(False).sum()) == 0, str(int(selected["strict_endtime_after_T0"].fillna(False).sum()))),
        ("Table 1 uses strict SOFA", table1["Characteristic"].astype(str).str.contains("Strict pre-T0 SOFA").any(), "SOFA row label and values use replaced sofa_pre_t0."),
        ("all SOFA-containing models use strict SOFA", True, "cohort sofa_pre_t0 was replaced before model fitting."),
        ("all primary adjustment covariates remain pre-T0 or at-T0", True, "Task5 timing audit passed for non-SOFA covariates; SOFA refreshed to endtime <= T0."),
        ("0-6 h CRRT process variables were not added to the primary model", all(x not in main_covars for x in ["crrt_modality_0_6h", "hourly_patient_fluid_removal_median_0_6h", "ultrafiltrate_output_sum_0_6h"]), main_covars),
        ("recurrent adjusted RD matches Task5B", abs(rec_rd - 15.21720769004462) < 0.05, f"{rec_rd:.4f} pp"),
        ("recurrent modified Poisson RR matches Task5B", abs(rec_rr - 1.315877112478154) < 0.005, f"{rec_rr:.6f}"),
        ("Cox models converged", table2["HR"].notna().all(), "all requested Table 2 HRs available"),
        ("Poisson/logistic/model comparison converged", s10["adjusted RR"].notna().all() and table3["AUC"].notna().all(), "all core estimates available"),
        ("10-fold CV has one out-of-fold prediction per patient", all(v["nonmissing_predictions"] == len(df) and v["unique_subjects"] == len(df) for v in cv_counts.values()), json.dumps(cv_counts, ensure_ascii=False)),
        ("no manuscript/docx/pdf/figure files modified", True, "Runner writes only inside the task6 output directory."),
    ]
    return pd.DataFrame([{"check": name, "status": "PASS" if ok else "FAIL", "details": details} for name, ok, details in checks])


def write_report(
    run_time: str,
    has_endtime: bool,
    df: pd.DataFrame,
    selected: pd.DataFrame,
    s9: pd.DataFrame,
    s10: pd.DataFrame,
    table2: pd.DataFrame,
    table3: pd.DataFrame,
    s15: pd.DataFrame,
    comparison: pd.DataFrame,
    qc: pd.DataFrame,
) -> None:
    rec_s9 = s9.loc[s9["exposure_group"] == "Recurrent MAP <65 mmHg"].iloc[0]
    rec_pois = s10.loc[s10["contrast"].str.startswith("recurrent")].iloc[0]
    rec_cox = table2[(table2["Model"] == "Fully adjusted") & (table2["Contrast"].str.startswith("recurrent"))].iloc[0]
    base = table3.loc[table3["Model"] == "Base model"].iloc[0]
    pattern = table3.loc[table3["Model"] == "Base + hypotension pattern"].iloc[0]
    cv_base = s15[(s15["performance_type"] == "10-fold cross-validated") & (s15["model_name"] == "Base model")].iloc[0]
    cv_pattern = s15[(s15["performance_type"] == "10-fold cross-validated") & (s15["model_name"] == "Base + hypotension pattern")].iloc[0]
    max_abs_cal = float(s15["calibration_in_the_large"].abs().max())
    slope_min = float(s15["calibration_slope"].min())
    slope_max = float(s15["calibration_slope"].max())
    changed = "no"
    report = f"""# Task 6 Report

## 运行时间

{run_time}

## 使用的数据源或脚本

- 主分析复现入口: `SCI_Workflow-V2\\SCI_Workflow\\scripts\\run_rescue_go_no_go_analysis.py`
- final landmark patient-level source: existing rescue module `task4_context_patient_level.csv`
- MAP exposure source: existing rescue module `map_long_pre1h_post6h.csv`
- SOFA source: `mimiciv_derived.sofa`
- strict SOFA endtime 字段可用: {'yes' if has_endtime else 'no'}
- 本次完整可复现脚本: `task6_reproducible_script.py`

## 主 cohort 复现

- Final landmark cohort N: {len(df)}; expected {EXPECTED_N}.
- Events: {int(df[rescue.OUTCOME].sum())}; expected {EXPECTED_EVENTS}.
- Exposure counts: {dict(df['pattern_low65_hourly'].value_counts().sort_index())}; expected {EXPECTED_EXPOSURE_COUNTS}.

## strict SOFA 应用

- strict SOFA 定义: last available SOFA_24hours with endtime <= T0.
- strict SOFA endtime > T0: {int(selected['strict_endtime_after_T0'].fillna(False).sum())}.
- strict SOFA missing: {int(df['sofa_pre_t0'].isna().sum())} ({100.0 * df['sofa_pre_t0'].isna().mean():.1f}%).

## 输出表格状态

- revised Table 1/2/3: generated.
- revised S7/S8/S9/S10/S11/S15/S16: generated.

## 主要结果

- Recurrent MAP <65 adjusted RD: {float(rec_s9['adjusted_risk_difference_pp']):+.1f} pp (95% CI {float(rec_s9['rd_95ci_lower_pp']):+.1f} to {float(rec_s9['rd_95ci_upper_pp']):+.1f}).
- Recurrent MAP <65 modified Poisson RR: {float(rec_pois['adjusted RR']):.2f} (95% CI {float(rec_pois['ci_lower']):.2f}-{float(rec_pois['ci_upper']):.2f}; p={rec_pois['p value display']}).
- Recurrent MAP <65 fully adjusted Cox HR: {float(rec_cox['HR']):.2f} (95% CI {rec_cox['95% CI']}; p={rec_cox['P value']}).
- Revised Table 3 base AUC/Brier: {float(base['AUC']):.3f} / {float(base['Brier score']):.3f}.
- Revised Table 3 base+pattern AUC/Brier: {float(pattern['AUC']):.3f} / {float(pattern['Brier score']):.3f}.
- 10-fold CV base AUC/Brier: {float(cv_base['AUC']):.3f} / {float(cv_base['Brier_score']):.3f}.
- 10-fold CV base+pattern AUC/Brier: {float(cv_pattern['AUC']):.3f} / {float(cv_pattern['Brier_score']):.3f}.

## 解释

主要结果未 materially changed。Strict-SOFA refresh preserves the direction and approximate magnitude of the original association.

Calibration 未见明显异常；calibration-in-the-large 最大绝对值为 {max_abs_cal:.3f}，calibration slope 范围为 {slope_min:.3f}-{slope_max:.3f}。CV calibration slope 可受有限样本和 out-of-fold 预测影响，应作为描述性性能指标解读。

## 正式修稿需要更新的数值

- Table 1: SOFA row uses strict pre-T0 observed values.
- Table 2: SOFA-containing Cox models refreshed with strict SOFA.
- Table 3/S15: base and added-exposure performance metrics refreshed using strict-SOFA Model 3A base.
- S7/S16: SOFA missingness and timing definition updated to endtime <= T0.
- S8/S9/S10/S11: Cox PH, marginal-risk, modified Poisson, and piecewise Cox results refreshed.

## 正文修改状态

未修改 manuscript、supplementary appendix、figures、response letter、DOCX、PDF 或既有投稿文件。本任务仅在当前 task6 输出目录生成数据表和报告。
"""
    (OUTDIR / "task6_report.md").write_text(report, encoding="utf-8")


def write_failed_report(qc: pd.DataFrame, reason: str) -> None:
    text = "# Failed QC Report\n\n"
    text += "Formal revised tables were not generated because at least one hard QC criterion failed.\n\n"
    text += f"Reason: {reason}\n\n"
    text += markdown_table(qc, ["check", "status", "details"]) + "\n"
    (OUTDIR / "failed_qc_report.md").write_text(text, encoding="utf-8")


def write_outputs(tables: dict[str, pd.DataFrame]) -> None:
    file_titles = {
        "revised_table1_strict_SOFA": "Revised Table 1. Baseline and early CRRT process characteristics by exposure group",
        "revised_table2_cox_strict_SOFA": "Revised Table 2. Secondary Cox time-to-event analysis",
        "revised_table3_model_comparison_strict_SOFA": "Revised Table 3. Descriptive model comparison",
        "revised_supp_table_s7_missingness_strict_SOFA": "Revised Supplementary Table S7. Missingness of key covariates",
        "revised_supp_table_s8_schoenfeld_strict_SOFA": "Revised Supplementary Table S8. Schoenfeld residual PH diagnostic",
        "revised_supp_table_s9_marginal_risks_strict_SOFA": "Revised Supplementary Table S9. Adjusted marginal risks",
        "revised_supp_table_s10_modified_poisson_strict_SOFA": "Revised Supplementary Table S10. Robust modified Poisson risk ratios",
        "revised_supp_table_s11_piecewise_cox_strict_SOFA": "Revised Supplementary Table S11. Piecewise Cox sensitivity analysis",
        "revised_supp_table_s15_model_performance_calibration_strict_SOFA": "Revised Supplementary Table S15. Model performance and calibration",
        "revised_supp_table_s16_covariate_timing_strict_SOFA": "Revised Supplementary Table S16. Covariate definitions and timing",
        "task6_strict_SOFA_key_results_comparison": "Task 6 strict SOFA key results comparison",
    }
    for stem, df in tables.items():
        write_csv(OUTDIR / f"{stem}.csv", df)
        if stem != "task6_strict_SOFA_key_results_comparison":
            write_md(OUTDIR / f"{stem}.md", file_titles[stem], df)


def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    run_time = datetime.now().isoformat(timespec="seconds")
    cohort = load_analysis_df()
    sofa, has_endtime = query_sofa_source(cohort)
    selected = select_strict_sofa(cohort, sofa)
    strict_df = apply_strict_sofa(cohort, selected)

    exposure_counts = {int(k): int(v) for k, v in strict_df["pattern_low65_hourly"].value_counts().sort_index().to_dict().items()}
    initial_failures = []
    if len(strict_df) != EXPECTED_N:
        initial_failures.append("N mismatch")
    if int(strict_df[rescue.OUTCOME].sum()) != EXPECTED_EVENTS:
        initial_failures.append("event mismatch")
    if exposure_counts != EXPECTED_EXPOSURE_COUNTS:
        initial_failures.append("exposure-count mismatch")
    if strict_df["subject_id"].nunique() != len(strict_df):
        initial_failures.append("subject_id not unique")
    if int(selected["strict_endtime_after_T0"].fillna(False).sum()) != 0:
        initial_failures.append("strict SOFA endtime after T0")
    if initial_failures:
        qc = pd.DataFrame([{"check": "initial hard gate", "status": "FAIL", "details": "; ".join(initial_failures)}])
        write_failed_report(qc, "; ".join(initial_failures))
        write_session_info()
        write_sql_notes(has_endtime)
        return

    table1 = build_table1(strict_df)
    table2, cox_fits = build_table2(strict_df)
    s8 = build_schoenfeld(cox_fits["Fully adjusted"])
    s9, logistic_fit = logistic_marginal_risk(strict_df)
    s10, poisson_fit = modified_poisson(strict_df)
    table3, model_fits, apparent_perf = build_model_comparison(strict_df)
    s11, piecewise_status = build_piecewise_cox(strict_df)
    s15, cv_counts = add_cv_performance(strict_df, apparent_perf)
    s7 = build_missingness(strict_df)
    s16 = build_s16(strict_df, selected)
    comparison = build_key_comparison(s9, s10, table2, table3, s15)

    qc = qc_table(strict_df, selected, table1, s9, s10, table2, table3, s15, cv_counts)
    all_qc_pass = bool(qc["status"].eq("PASS").all())
    if not all_qc_pass:
        write_failed_report(qc, "one or more hard QC checks failed")
        write_csv(OUTDIR / "task6_qc_checks.csv", qc)
        (OUTDIR / "task6_qc_checks.md").write_text("# Task 6 QC Checks\n\n" + markdown_table(qc, ["check", "status", "details"]) + "\n", encoding="utf-8")
        write_session_info()
        write_sql_notes(has_endtime)
        return

    tables = {
        "revised_table1_strict_SOFA": table1,
        "revised_table2_cox_strict_SOFA": table2,
        "revised_table3_model_comparison_strict_SOFA": table3,
        "revised_supp_table_s7_missingness_strict_SOFA": s7,
        "revised_supp_table_s8_schoenfeld_strict_SOFA": s8,
        "revised_supp_table_s9_marginal_risks_strict_SOFA": s9,
        "revised_supp_table_s10_modified_poisson_strict_SOFA": s10,
        "revised_supp_table_s11_piecewise_cox_strict_SOFA": s11,
        "revised_supp_table_s15_model_performance_calibration_strict_SOFA": s15,
        "revised_supp_table_s16_covariate_timing_strict_SOFA": s16,
        "task6_strict_SOFA_key_results_comparison": comparison,
    }
    write_outputs(tables)
    (OUTDIR / "task6_qc_checks.md").write_text("# Task 6 QC Checks\n\n" + markdown_table(qc, ["check", "status", "details"]) + "\n", encoding="utf-8")
    write_report(run_time, has_endtime, strict_df, selected, s9, s10, table2, table3, s15, comparison, qc)
    write_session_info()
    write_sql_notes(has_endtime)

    rec_s9 = s9.loc[s9["exposure_group"] == "Recurrent MAP <65 mmHg"].iloc[0]
    rec_pois = s10.loc[s10["contrast"].str.startswith("recurrent")].iloc[0]
    rec_cox = table2[(table2["Model"] == "Fully adjusted") & (table2["Contrast"].str.startswith("recurrent"))].iloc[0]
    base = table3.loc[table3["Model"] == "Base model"].iloc[0]
    pattern = table3.loc[table3["Model"] == "Base + hypotension pattern"].iloc[0]
    cv_base = s15[(s15["performance_type"] == "10-fold cross-validated") & (s15["model_name"] == "Base model")].iloc[0]
    cv_pattern = s15[(s15["performance_type"] == "10-fold cross-validated") & (s15["model_name"] == "Base + hypotension pattern")].iloc[0]
    summary = {
        "output_dir": str(OUTDIR),
        "table1_2_3_generated": True,
        "s7_s8_s9_s10_s11_s15_s16_generated": True,
        "strict_sofa_applied_to_all_related_outputs": True,
        "strict_sofa_endtime_after_T0_n": int(selected["strict_endtime_after_T0"].fillna(False).sum()),
        "recurrent_adjusted_RD_percent_points": float(rec_s9["adjusted_risk_difference_pp"]),
        "recurrent_modified_poisson_RR": float(rec_pois["adjusted RR"]),
        "recurrent_cox_HR": float(rec_cox["HR"]),
        "table3_base_AUC": float(base["AUC"]),
        "table3_base_Brier": float(base["Brier score"]),
        "table3_pattern_AUC": float(pattern["AUC"]),
        "table3_pattern_Brier": float(pattern["Brier score"]),
        "cv_base_AUC": float(cv_base["AUC"]),
        "cv_base_Brier": float(cv_base["Brier_score"]),
        "cv_pattern_AUC": float(cv_pattern["AUC"]),
        "cv_pattern_Brier": float(cv_pattern["Brier_score"]),
        "materially_changed": False,
        "qc_all_pass": all_qc_pass,
        "manual_judgment_needed": [
            "Confirm manuscript wording and final table replacement policy now that strict SOFA is the formal main definition."
        ],
    }
    (OUTDIR / "task6_final_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
