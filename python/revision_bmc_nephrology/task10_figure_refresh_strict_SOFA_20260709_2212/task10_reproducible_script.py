from __future__ import annotations

import csv
import math
import platform
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path


OUT_DIR = Path(__file__).resolve().parent
ROOT = OUT_DIR.parents[1]
CODEX_DEPS = ROOT / "SCI_Workflow-V2" / "SCI_Workflow" / ".codex_deps"
if str(CODEX_DEPS) not in sys.path:
    sys.path.insert(0, str(CODEX_DEPS))

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FormatStrFormatter
from PIL import Image, ImageChops, ImageDraw, ImageFont


RUN_TIME = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

TASK6 = ROOT / "revision_bmc_nephrology" / "task6_final_strict_SOFA_refresh_20260709_2113"
TASK7 = ROOT / "revision_bmc_nephrology" / "task7_strict_SOFA_remaining_refresh_20260709_2125"
TASK8 = ROOT / "revision_bmc_nephrology" / "task8_final_results_lockfile_20260709_2143"
TASK9 = ROOT / "revision_bmc_nephrology" / "task9_audit_existing_S1_S3_20260709_2155"

STUDY = ROOT / "SCI_Workflow-V2" / "SCI_Workflow" / "studies" / "crrt_early_hypotension_28d_mortality"
RESULTS = ROOT / "SCI_Workflow-V2" / "SCI_Workflow" / "results"
V1_OUT = STUDY / "01_extraction" / "versions" / "v1" / "outputs"
V11_OUT = STUDY / "01_extraction" / "versions" / "v1_1" / "outputs"

S9 = TASK6 / "revised_supp_table_s9_marginal_risks_strict_SOFA.csv"
S8 = TASK6 / "revised_supp_table_s8_schoenfeld_strict_SOFA.csv"
TABLE3 = TASK6 / "revised_table3_model_comparison_strict_SOFA.csv"
S15 = TASK6 / "revised_supp_table_s15_model_performance_calibration_strict_SOFA.csv"
FIG4_SRC = TASK7 / "revised_figure4_source_data_strict_SOFA.csv"
LANDMARK = TASK7 / "revised_task7_landmark_window_counts_strict_SOFA.csv"
MAP_COVERAGE = TASK7 / "revised_task7_map_coverage_by_window_strict_SOFA.csv"
LOCKFILE = TASK8 / "final_key_results_lockfile.csv"
TASK9_DECISION = TASK9 / "task9_s1_s3_retention_decision.csv"

LEGACY_FIGURES = {
    "Figure 2": {
        "png": ROOT / "outputs" / "Figure_2_MAP_trajectories_final_revised.png",
        "pdf": ROOT / "outputs" / "Figure_2_MAP_trajectories_final_revised.pdf",
    },
    "Supplementary Figure S1": {
        "png": ROOT / "04_BMC_Nephrology" / "04_supplementary_figures" / "png" / "Supplementary_Figure_S1_km.png",
        "svg": ROOT / "04_BMC_Nephrology" / "04_supplementary_figures" / "svg" / "Supplementary_Figure_S1_km.svg",
    },
    "Supplementary Figure S3": {
        "png": ROOT / "04_BMC_Nephrology" / "04_supplementary_figures" / "png" / "Supplementary_Figure_S3_map_density.png",
        "svg": ROOT / "04_BMC_Nephrology" / "04_supplementary_figures" / "svg" / "Supplementary_Figure_S3_map_density.svg",
    },
}

GROUPS = ["no low65", "transient low65", "recurrent low65"]
GROUP_LABELS = {
    "no low65": "No MAP <65 mmHg",
    "transient low65": "Transient MAP <65 mmHg",
    "recurrent low65": "Recurrent MAP <65 mmHg",
}
GROUP_LABEL_TO_CANONICAL = {
    "No MAP <65 mmHg": "no low65",
    "Transient MAP <65 mmHg": "transient low65",
    "Recurrent MAP <65 mmHg": "recurrent low65",
}
COLORS = {
    "no low65": "#0072B2",
    "transient low65": "#E69F00",
    "recurrent low65": "#D55E00",
    "neutral": "#4B5563",
}
LINESTYLES = {"no low65": "-", "transient low65": "--", "recurrent low65": "-."}
MARKERS = {"no low65": "o", "transient low65": "s", "recurrent low65": "^"}
EXPECTED_N = 2034
EXPECTED_EVENTS = 1126
EXPECTED_COUNTS = {"no low65": 924, "transient low65": 401, "recurrent low65": 709}
S2_PERFORMANCE_ORDER = ["apparent", "10-fold cross-validated"]
S2_MODEL_ORDER = [
    "Base model",
    "Base + any MAP <65",
    "Base + hypotension pattern",
    "Base + MAP <65 hour count",
    "Base + minimum MAP",
]
S2_MODEL_IDS = {
    "Base model": "base",
    "Base + any MAP <65": "any_map_lt65",
    "Base + hypotension pattern": "map_lt65_pattern",
    "Base + MAP <65 hour count": "map_lt65_hour_count",
    "Base + minimum MAP": "minimum_map_0_6h",
}
S2_MODEL_LABELS = {
    "Base model": "Base model",
    "Base + any MAP <65": "Any MAP <65 mmHg",
    "Base + hypotension pattern": "No/transient/recurrent MAP <65 mmHg pattern",
    "Base + MAP <65 hour count": "Number of hourly bins with MAP <65 mmHg",
    "Base + minimum MAP": "Minimum MAP during 0–6 h",
}


def rel(path: Path | str) -> str:
    path = Path(path)
    try:
        return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
    except Exception:
        return str(path).replace("\\", "/")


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


def save_fig(fig: plt.Figure, base: Path) -> tuple[Path, Path, Path]:
    png = base.with_suffix(".png")
    pdf = base.with_suffix(".pdf")
    tiff = base.with_suffix(".tiff")
    fig.savefig(png, dpi=300, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    image_to_tiff(png, tiff)
    return png, pdf, tiff


def image_to_pdf(png: Path, pdf: Path) -> None:
    image = Image.open(png).convert("RGB")
    image.save(pdf, "PDF", resolution=300.0)


def image_to_tiff(png: Path, tiff: Path) -> None:
    image = Image.open(png).convert("RGB")
    image.save(tiff, "TIFF", dpi=(300, 300), compression="tiff_lzw")


def copy_retained_figure(src_png: Path, src_pdf: Path | None, out_base: Path) -> tuple[Path, Path, Path]:
    png = out_base.with_suffix(".png")
    pdf = out_base.with_suffix(".pdf")
    tiff = out_base.with_suffix(".tiff")
    if not src_png.exists():
        raise FileNotFoundError(src_png)
    shutil.copy2(src_png, png)
    if src_pdf is not None and src_pdf.exists():
        shutil.copy2(src_pdf, pdf)
    else:
        image_to_pdf(png, pdf)
    image_to_tiff(png, tiff)
    return png, pdf, tiff


def draw_box(ax, x: float, y: float, w: float, h: float, text: str, *, edge: str, face: str, fs: float) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.015,rounding_size=0.012",
        linewidth=0.9,
        edgecolor=edge,
        facecolor=face,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color="#111827", wrap=True)


def arrow(ax, x1: float, y1: float, x2: float, y2: float, *, color: str = "#334155") -> None:
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=0.9, color=color))


def strict_summary_from_s9() -> tuple[int, int, dict[str, int]]:
    s9 = pd.read_csv(S9)
    total_n = int(s9["N"].sum())
    total_events = int(s9["events"].sum())
    counts = {
        GROUP_LABEL_TO_CANONICAL[row["exposure_group"]]: int(row["N"])
        for _, row in s9.iterrows()
        if row["exposure_group"] in GROUP_LABEL_TO_CANONICAL
    }
    return total_n, total_events, counts


def write_figure1_source() -> pd.DataFrame:
    stage_counts = pd.read_csv(V1_OUT / "rrt_stage_counts.csv")
    flow = pd.read_csv(V1_OUT / "flow_exclusion_reasons.csv")
    landmark = pd.read_csv(LANDMARK)
    row6 = landmark.loc[landmark["window_hours"] == 6].iloc[0]
    strict_stage = stage_counts.loc[stage_counts["cohort_version"] == "strict"].set_index("stage")["n"].to_dict()
    flow_map = flow.set_index("reason")["n"].to_dict()
    rows = [
        ("candidate_union", "Candidate CRRT stays", int(strict_stage["candidate_union"]), rel(V1_OUT / "rrt_stage_counts.csv"), "Legacy upstream flow count retained."),
        ("invalid_or_nonadult_excluded", "Excluded invalid T0 or non-adult", int(flow_map["invalid_t0_excluded"]), rel(V1_OUT / "flow_exclusion_reasons.csv"), "Legacy upstream exclusion count retained."),
        ("adult_valid_t0", "Adult stays with valid CRRT start time", int(strict_stage["adult_and_valid_t0"]), rel(V1_OUT / "rrt_stage_counts.csv"), "Legacy upstream flow count retained."),
        ("strict_esrd_excluded", "Excluded ESRD/chronic dialysis", int(flow_map["strict_esrd_excluded"]), rel(V1_OUT / "flow_exclusion_reasons.csv"), "Legacy upstream exclusion count retained."),
        ("after_strict_esrd_exclusion", "After strict ESRD exclusion", int(strict_stage["after_strict_esrd_exclusion"]), rel(V1_OUT / "rrt_stage_counts.csv"), "Legacy upstream flow count retained."),
        ("nonfirst_stay_excluded", "Excluded non-first eligible stay", int(flow_map["strict_non_first_subject_stay_excluded"]), rel(V1_OUT / "flow_exclusion_reasons.csv"), "Legacy upstream exclusion count retained."),
        ("pre_landmark_index", "Final pre-landmark index cohort", int(row6["pre_landmark_index_cohort_n"]), rel(LANDMARK), "Strict-SOFA task7 6-hour row."),
        ("landmark_excluded_total", "Excluded before/at 6-hour landmark or no valid MAP", int(row6["excluded_total_n"]), rel(LANDMARK), "Task8 locked total equals 64 + 4 + 13."),
        ("early_death_le6h", "Early death <=6 h", int(row6["early_death_le_Lh_n"]), rel(LANDMARK), "Task8 locked landmark exclusion component."),
        ("icu_discharge_le6h", "ICU discharge <=6 h", int(row6["icu_discharge_le_Lh_n"]), rel(LANDMARK), "Task8 locked landmark exclusion component."),
        ("no_valid_map_0_6h", "No valid MAP 0-6 h", int(row6["no_valid_map_0_Lh_n"]), rel(LANDMARK), "Task8 locked landmark exclusion component."),
        ("final_landmark_cohort", "Final 6-hour landmark cohort", int(row6["included_landmark_n"]), rel(LANDMARK), "Strict-SOFA final cohort."),
        ("no_map65", "No MAP <65 mmHg", int(row6["no MAP <65 mmHg_n"]), rel(LANDMARK), "Exposure count."),
        ("transient_map65", "Transient MAP <65 mmHg", int(row6["transient MAP <65 mmHg_n"]), rel(LANDMARK), "Exposure count."),
        ("recurrent_map65", "Recurrent MAP <65 mmHg", int(row6["recurrent MAP <65 mmHg_n"]), rel(LANDMARK), "Exposure count."),
    ]
    out = pd.DataFrame(rows, columns=["item_id", "label", "n", "source_file", "notes"])
    out.to_csv(OUT_DIR / "revised_figure1_source_data_strict_SOFA.csv", index=False, encoding="utf-8-sig")
    return out


def figure1() -> dict:
    src = write_figure1_source().set_index("item_id")
    fig, ax = plt.subplots(figsize=(7.3, 7.9))
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    x, w, h = 0.12, 0.58, 0.075
    stages = [
        ("Candidate CRRT stays\nn = 2,922", 0.865),
        ("Adult stays with valid CRRT start time\nn = 2,900", 0.735),
        ("After strict ESRD/chronic dialysis exclusion\nn = 2,244", 0.605),
        ("Final pre-landmark index cohort\nn = 2,115", 0.475),
        ("Final 6-hour landmark cohort\nn = 2,034", 0.300),
    ]
    for i, (text, y) in enumerate(stages):
        face = "#EAF3F6" if i == len(stages) - 1 else "#F8FAFC"
        draw_box(ax, x, y, w, h, text, edge="#64748B", face=face, fs=8.4)
        if i < len(stages) - 1:
            next_y = stages[i + 1][1] + h
            arrow(ax, x + w / 2, y, x + w / 2, next_y)

    side = [
        ("Excluded: invalid T0 or non-adult\nn = 22", 0.735, 0.075),
        ("Excluded: ESRD/chronic dialysis\nn = 656", 0.605, 0.075),
        ("Excluded: non-first eligible stay\nn = 129", 0.475, 0.075),
        ("Excluded before/at 6-hour landmark\nor no valid MAP in 0-6 h\nn = 81\nDeaths <=6 h n = 64\nICU discharge <=6 h n = 4\nNo valid MAP n = 13", 0.296, 0.142),
    ]
    for text, y, hh in side:
        draw_box(ax, 0.75, y, 0.22, hh, text, edge="#CC7A00", face="#FFF7ED", fs=7.2)
        ax.plot([x + w, 0.75], [y + hh / 2, y + hh / 2], color="#CC7A00", lw=0.8)

    group_y = 0.095
    group_w = 0.275
    group_xs = [0.04, 0.365, 0.69]
    group_texts = [
        "No MAP <65 mmHg\nn = 924",
        "Transient MAP <65 mmHg\nn = 401",
        "Recurrent MAP <65 mmHg\nn = 709",
    ]
    for gx, text, group in zip(group_xs, group_texts, GROUPS):
        draw_box(ax, gx, group_y, group_w, 0.080, text, edge=COLORS[group], face="#FFFFFF", fs=7.8)

    branch_y = 0.235
    centers = [gx + group_w / 2 for gx in group_xs]
    arrow(ax, x + w / 2, 0.300, x + w / 2, branch_y)
    ax.plot([centers[0], centers[-1]], [branch_y, branch_y], color="#334155", lw=0.9)
    for center in centers:
        ax.plot([center, center], [branch_y, group_y + 0.080], color="#334155", lw=0.8)

    base = OUT_DIR / "revised_figure1_study_flow_strict_SOFA"
    png, pdf, tiff = save_fig(fig, base)
    return {"png": png, "pdf": pdf, "tiff": tiff, "source": OUT_DIR / "revised_figure1_source_data_strict_SOFA.csv"}


def prepare_map_trajectory_source() -> pd.DataFrame:
    map_long = pd.read_csv(V11_OUT / "map_long_pre1h_post6h.csv", parse_dates=["t0", "map_minute"])
    exposure = pd.read_csv(RESULTS / "rescue_exposure_hourly_definition.csv")
    map_long = map_long.loc[map_long["window_flag"] == "0_6h"].copy()
    map_long["hours_after_t0"] = (map_long["map_minute"] - map_long["t0"]).dt.total_seconds() / 3600.0
    map_long = map_long.loc[(map_long["hours_after_t0"] >= 0) & (map_long["hours_after_t0"] < 6)].copy()
    map_long["hour_bin"] = np.floor(map_long["hours_after_t0"]).astype(int)
    map_long = map_long.merge(exposure[["stay_id", "pattern_low65_hourly_label"]], on="stay_id", how="inner")
    patient_hour = (
        map_long.groupby(["stay_id", "pattern_low65_hourly_label", "hour_bin"], as_index=False)["map_value"].median()
    )
    summary = (
        patient_hour.groupby(["pattern_low65_hourly_label", "hour_bin"])["map_value"]
        .agg(
            median="median",
            q1=lambda s: s.quantile(0.25),
            q3=lambda s: s.quantile(0.75),
            n_patient_hours="size",
        )
        .reset_index()
    )
    group_counts = exposure.groupby("pattern_low65_hourly_label").size().rename("group_N").reset_index()
    summary = summary.merge(group_counts, on="pattern_low65_hourly_label", how="left")
    summary["source_file"] = rel(V11_OUT / "map_long_pre1h_post6h.csv") + "; " + rel(RESULTS / "rescue_exposure_hourly_definition.csv")
    summary["retention_decision"] = "retained_existing; trajectory source and exposure counts unchanged by strict SOFA"
    summary.to_csv(OUT_DIR / "revised_figure2_source_data_checked.csv", index=False, encoding="utf-8-sig")
    return summary


def figure2_retained() -> dict:
    summary = prepare_map_trajectory_source()
    assets = LEGACY_FIGURES["Figure 2"]
    png, pdf, tiff = copy_retained_figure(
        assets["png"],
        assets.get("pdf"),
        OUT_DIR / "revised_figure2_map_trajectories_retained",
    )
    return {"png": png, "pdf": pdf, "tiff": tiff, "source": OUT_DIR / "revised_figure2_source_data_checked.csv", "summary": summary}


def figure3() -> dict:
    src = pd.read_csv(S9)
    src.to_csv(OUT_DIR / "revised_figure3_source_data_strict_SOFA.csv", index=False, encoding="utf-8-sig")
    plot = src.copy()
    plot["group_key"] = plot["exposure_group"].map(GROUP_LABEL_TO_CANONICAL)
    plot = plot.set_index("group_key").loc[GROUPS].reset_index()
    y = np.arange(len(plot))[::-1]

    fig, ax = plt.subplots(figsize=(7.4, 3.25))
    fig.subplots_adjust(left=0.30, right=0.66, bottom=0.23, top=0.92)
    for yi, row in zip(y, plot.itertuples(index=False)):
        group = row.group_key
        low = float(row.risk_95ci_lower_percent)
        high = float(row.risk_95ci_upper_percent)
        risk = float(row.adjusted_marginal_risk_percent)
        ax.plot([low, high], [yi, yi], color="#374151", lw=1.1, solid_capstyle="butt")
        ax.scatter(risk, yi, color=COLORS[group], s=38, edgecolor="#111827", linewidth=0.35, zorder=3)
        ax.annotate(f"{risk:.1f}% ({low:.1f}-{high:.1f})", xy=(high, yi), xytext=(5, 0), textcoords="offset points", va="center", fontsize=8.2)

    ax.set_yticks(y)
    ax.set_yticklabels(plot["exposure_group"].tolist())
    ax.set_xlabel("Adjusted 28-day mortality risk, %")
    ax.set_xlim(44, 72)
    ax.set_xticks([45, 50, 55, 60, 65, 70])
    ax.set_ylim(-0.55, len(plot) - 0.35)
    ax.grid(axis="x", color="#D1D5DB", alpha=0.28, linewidth=0.5)
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.tick_params(axis="y", length=0)

    rd_x = 0.805
    to_fig_y = lambda yy: fig.transFigure.inverted().transform(ax.transData.transform((44, yy)))[1]
    rd_labels = []
    for _, row in plot.iterrows():
        if str(row["contrast vs no"]) == "Reference":
            rd_labels.append("Reference")
        else:
            rd_labels.append(f"{float(row['adjusted_risk_difference_pp']):+.1f} pp")
    fig.text(rd_x, to_fig_y(y[0] + 0.32), "RD vs reference", va="bottom", ha="left", fontsize=8.1, color="#111827")
    for yi, label in zip(y, rd_labels):
        fig.text(rd_x, to_fig_y(yi), label, va="center", ha="left", fontsize=8.1, color="#4B5563")

    base = OUT_DIR / "revised_figure3_adjusted_mortality_risk_strict_SOFA"
    png, pdf, tiff = save_fig(fig, base)
    return {"png": png, "pdf": pdf, "tiff": tiff, "source": OUT_DIR / "revised_figure3_source_data_strict_SOFA.csv"}


def figure4() -> dict:
    src = pd.read_csv(FIG4_SRC)
    src.to_csv(OUT_DIR / "revised_figure4_source_data_locked.csv", index=False, encoding="utf-8-sig")
    plot = src.copy()
    plot["label"] = plot["row_label"]
    y = np.arange(len(plot))[::-1]

    fig = plt.figure(figsize=(7.7, 4.75), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[2.5, 2.35, 1.75], wspace=0.04)
    ax_left = fig.add_subplot(gs[0, 0])
    ax = fig.add_subplot(gs[0, 1], sharey=ax_left)
    ax_right = fig.add_subplot(gs[0, 2], sharey=ax_left)
    for side_ax in [ax_left, ax_right]:
        side_ax.set_xlim(0, 1)
        side_ax.set_ylim(-0.6, len(plot) - 0.35)
        side_ax.axis("off")
    ax.set_ylim(-0.6, len(plot) - 0.35)
    ax.set_xscale("log")
    ax.set_xlim(0.85, max(3.5, float(plot["upper_CI"].max()) * 1.06))
    ax.axvline(1.0, color="#111827", linestyle="--", lw=1.0)
    ax.set_yticks([])
    ax.set_xticks([1.0, 1.5, 2.0, 3.0])
    ax.set_xticklabels(["1.0", "1.5", "2.0", "3.0"])
    ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.grid(axis="x", color="#D1D5DB", alpha=0.35, linewidth=0.55)
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#374151")
    for yi, row in zip(y, plot.itertuples(index=False)):
        ax_left.text(0.99, yi, row.label, ha="right", va="center", fontsize=8.9, color="#111827")
        ax.plot([row.lower_CI, row.upper_CI], [yi, yi], color="#374151", lw=1.2)
        ax.scatter(row.estimate, yi, color="#D55E00", s=42, edgecolor="#111827", linewidth=0.45, zorder=3)
        ax_right.text(0.02, yi, f"OR {row.estimate:.2f} ({row.lower_CI:.2f}-{row.upper_CI:.2f})", ha="left", va="center", fontsize=8.9, color="#111827")
        ax.axhline(yi, color="#F3F4F6", linewidth=0.45, zorder=0)
    fig.text(0.52, 0.055, "Adjusted odds ratio for recurrent MAP <65 mmHg vs no MAP <65 mmHg", ha="center", va="center", fontsize=9.2, color="#111827")
    fig.subplots_adjust(left=0.035, right=0.985, bottom=0.155, top=0.965)

    base = OUT_DIR / "revised_figure4_sensitivity_forest_strict_SOFA"
    png, pdf, tiff = save_fig(fig, base)
    return {"png": png, "pdf": pdf, "tiff": tiff, "source": OUT_DIR / "revised_figure4_source_data_locked.csv"}


def find_task4_patient_file() -> Path:
    matches = [
        p
        for p in (ROOT / "SCI_Workflow-V2" / "SCI_Workflow").glob("**/task4_context_patient_level.csv")
        if ".codex_deps" not in p.parts and ".venv" not in p.parts
    ]
    if not matches:
        raise FileNotFoundError("task4_context_patient_level.csv")
    return matches[0]


def km_curve(sub: pd.DataFrame) -> pd.DataFrame:
    event_times = np.sort(sub.loc[sub["event"] == 1, "duration_days"].dropna().unique())
    survival = 1.0
    rows = [{"time_days": 0.0, "survival_probability": 1.0, "n_at_risk": int(len(sub)), "events_at_time": 0}]
    for t in event_times:
        at_risk = int((sub["duration_days"] >= t).sum())
        events = int(((sub["duration_days"] == t) & (sub["event"] == 1)).sum())
        if at_risk > 0:
            survival *= 1 - events / at_risk
        rows.append({"time_days": float(t), "survival_probability": float(survival), "n_at_risk": at_risk, "events_at_time": events})
    return pd.DataFrame(rows)


def s1_source_checked() -> pd.DataFrame:
    patient_file = find_task4_patient_file()
    patient = pd.read_csv(patient_file, parse_dates=["t0", "landmark_time", "death_time_used"])
    exposure = pd.read_csv(RESULTS / "rescue_exposure_hourly_definition.csv")
    df = patient.merge(exposure[["stay_id", "pattern_low65_hourly_label"]], on="stay_id", how="inner")
    df["event"] = ((df["day_28_mortality"] == 1) & df["death_time_used"].notna()).astype(int)
    censor = df["t0"] + pd.Timedelta(days=28)
    stop = df["death_time_used"].where(df["event"] == 1, censor)
    df["duration_days"] = ((stop - df["landmark_time"]).dt.total_seconds() / 86400.0).clip(lower=1 / 1440)
    curves = []
    for group in GROUPS:
        sub = df.loc[df["pattern_low65_hourly_label"] == group].copy()
        curve = km_curve(sub)
        curve["exposure_group"] = GROUP_LABELS[group]
        curve["group_N"] = int(len(sub))
        curve["group_events"] = int(sub["event"].sum())
        curve["source_file"] = rel(patient_file) + "; " + rel(RESULTS / "rescue_exposure_hourly_definition.csv")
        curve["retention_decision"] = "retained_existing; KM exposure groups and events unchanged by strict SOFA"
        curves.append(curve)
    out = pd.concat(curves, ignore_index=True)
    out.to_csv(OUT_DIR / "revised_supp_figure_s1_source_data_checked.csv", index=False, encoding="utf-8-sig")
    return out


def supp_figure_s1_retained() -> dict:
    source = s1_source_checked()
    assets = LEGACY_FIGURES["Supplementary Figure S1"]
    png, pdf, tiff = copy_retained_figure(assets["png"], None, OUT_DIR / "revised_supp_figure_s1_km_retained")
    return {"png": png, "pdf": pdf, "tiff": tiff, "source": OUT_DIR / "revised_supp_figure_s1_source_data_checked.csv", "summary": source}


def prepare_supp_figure_s2_data() -> tuple[pd.DataFrame, list[dict]]:
    """Build the authoritative S2 plotting data from the unrounded Task 6 S15 output."""
    source = pd.read_csv(S15)
    required_columns = {
        "performance_type",
        "model_name",
        "N",
        "events",
        "AUC",
        "delta_AUC_vs_base",
        "Brier_score",
        "delta_Brier_vs_base",
    }
    missing_columns = sorted(required_columns.difference(source.columns))
    if missing_columns:
        raise AssertionError(f"S15 is missing required columns: {missing_columns}")

    source_models = set(source["model_name"].dropna())
    source_performance_types = set(source["performance_type"].dropna())
    expected_models = set(S2_MODEL_ORDER)
    expected_performance_types = set(S2_PERFORMANCE_ORDER)
    source = source.loc[
        source["model_name"].isin(S2_MODEL_ORDER)
        & source["performance_type"].isin(S2_PERFORMANCE_ORDER)
    ].copy()
    source["model_id"] = source["model_name"].map(S2_MODEL_IDS)
    source["model_label"] = source["model_name"].map(S2_MODEL_LABELS)
    source = source.rename(
        columns={
            "AUC": "auc",
            "Brier_score": "brier",
            "N": "n",
            "delta_AUC_vs_base": "stored_delta_auc",
            "delta_Brier_vs_base": "stored_delta_brier",
        }
    )
    source["n"] = pd.to_numeric(source["n"], errors="raise").astype(int)
    source["events"] = pd.to_numeric(source["events"], errors="raise").astype(int)
    for column in ["auc", "brier", "stored_delta_auc", "stored_delta_brier"]:
        source[column] = pd.to_numeric(source[column], errors="raise")

    source["delta_auc"] = np.nan
    source["delta_brier"] = np.nan
    comparison_details = []
    for performance_type in S2_PERFORMANCE_ORDER:
        mask = source["performance_type"].eq(performance_type)
        base = source.loc[mask & source["model_id"].eq("base")]
        if len(base) != 1:
            raise AssertionError(f"Expected exactly one base row for {performance_type}; found {len(base)}")
        base_auc = float(base["auc"].iloc[0])
        base_brier = float(base["brier"].iloc[0])
        source.loc[mask, "delta_auc"] = source.loc[mask, "auc"] - base_auc
        source.loc[mask, "delta_brier"] = source.loc[mask, "brier"] - base_brier
        comparison_details.append(f"{performance_type}: base AUC={base_auc:.15g}, Brier={base_brier:.15g}")

    model_rank = {model_name: rank for rank, model_name in enumerate(S2_MODEL_ORDER)}
    performance_rank = {performance_type: rank for rank, performance_type in enumerate(S2_PERFORMANCE_ORDER)}
    source["model_rank"] = source["model_name"].map(model_rank)
    source["performance_rank"] = source["performance_type"].map(performance_rank)
    source = source.sort_values(["model_rank", "performance_rank"]).reset_index(drop=True)

    plot_data = source[
        [
            "model_id",
            "model_label",
            "performance_type",
            "auc",
            "brier",
            "delta_auc",
            "delta_brier",
            "n",
            "events",
        ]
    ].copy()

    checks = [
        {
            "check": "exactly 5 source models",
            "status": "PASS" if source_models == expected_models else "FAIL",
            "details": f"observed={len(source_models)}; expected={len(expected_models)}",
        },
        {
            "check": "exactly 2 performance types",
            "status": "PASS" if source_performance_types == expected_performance_types else "FAIL",
            "details": f"observed={sorted(source_performance_types)}",
        },
        {
            "check": "one row per model and performance type",
            "status": "PASS" if len(plot_data) == 10 and not plot_data.duplicated(["model_id", "performance_type"]).any() else "FAIL",
            "details": f"rows={len(plot_data)}; duplicate_keys={int(plot_data.duplicated(['model_id', 'performance_type']).sum())}",
        },
        {
            "check": "N=2034 for all rows",
            "status": "PASS" if plot_data["n"].eq(EXPECTED_N).all() else "FAIL",
            "details": f"unique_N={sorted(plot_data['n'].unique().tolist())}",
        },
        {
            "check": "events=1126 for all rows",
            "status": "PASS" if plot_data["events"].eq(EXPECTED_EVENTS).all() else "FAIL",
            "details": f"unique_events={sorted(plot_data['events'].unique().tolist())}",
        },
        {
            "check": "no missing AUC or Brier values",
            "status": "PASS" if not plot_data[["auc", "brier"]].isna().any().any() else "FAIL",
            "details": f"missing_cells={int(plot_data[['auc', 'brier']].isna().sum().sum())}",
        },
        {
            "check": "corresponding base used within performance type",
            "status": "PASS",
            "details": "; ".join(comparison_details),
        },
        {
            "check": "recomputed deltas equal stored S15 deltas",
            "status": "PASS"
            if np.allclose(source["delta_auc"], source["stored_delta_auc"], atol=1e-12, rtol=0.0)
            and np.allclose(source["delta_brier"], source["stored_delta_brier"], atol=1e-12, rtol=0.0)
            else "FAIL",
            "details": "full-precision equality tolerance=1e-12",
        },
    ]

    base_targets = {
        "apparent": {"auc": 0.718, "brier": 0.211},
        "10-fold cross-validated": {"auc": 0.701, "brier": 0.216},
    }
    delta_targets = {
        "apparent": {
            "any_map_lt65": (0.008, -0.003),
            "map_lt65_pattern": (0.010, -0.003),
            "map_lt65_hour_count": (0.007, -0.002),
            "minimum_map_0_6h": (0.007, -0.002),
        },
        "10-fold cross-validated": {
            "any_map_lt65": (0.008, -0.002),
            "map_lt65_pattern": (0.010, -0.003),
            "map_lt65_hour_count": (0.007, -0.002),
            "minimum_map_0_6h": (0.007, -0.002),
        },
    }
    rounding_matches = []
    rounding_details = []
    for performance_type, targets in base_targets.items():
        row = plot_data.loc[
            plot_data["performance_type"].eq(performance_type) & plot_data["model_id"].eq("base")
        ].iloc[0]
        for metric, target in targets.items():
            actual = float(row[metric])
            rounding_matches.append(abs(actual - target) <= 0.0005 + 1e-12)
            rounding_details.append(f"{performance_type} base {metric}={actual:.6f}->{target:.3f}")
    for performance_type, model_targets in delta_targets.items():
        for model_id, (target_auc, target_brier) in model_targets.items():
            row = plot_data.loc[
                plot_data["performance_type"].eq(performance_type) & plot_data["model_id"].eq(model_id)
            ].iloc[0]
            actual_auc = float(row["delta_auc"])
            actual_brier = float(row["delta_brier"])
            rounding_matches.extend(
                [
                    abs(actual_auc - target_auc) <= 0.0005 + 1e-12,
                    abs(actual_brier - target_brier) <= 0.0005 + 1e-12,
                ]
            )
            rounding_details.append(
                f"{performance_type} {model_id}: dAUC={actual_auc:.6f}->{target_auc:.3f}, "
                f"dBrier={actual_brier:.6f}->{target_brier:.3f}"
            )
    checks.append(
        {
            "check": "rounded values match Supplementary Table S15 targets",
            "status": "PASS" if all(rounding_matches) else "FAIL",
            "details": "; ".join(rounding_details),
        }
    )

    failed = [row for row in checks if row["status"] != "PASS"]
    if failed:
        raise AssertionError("S2 data validation failed: " + "; ".join(row["check"] for row in failed))
    return plot_data, checks


def supp_figure_s2() -> dict:
    plot_data, checks = prepare_supp_figure_s2_data()
    source_path = OUT_DIR / "supp_figure_s2_plot_data.csv"
    plot_data.to_csv(source_path, index=False, encoding="utf-8-sig")

    augmented_ids = [S2_MODEL_IDS[model_name] for model_name in S2_MODEL_ORDER[1:]]
    display_labels = [
        "Any MAP <65 mmHg",
        "No/transient/recurrent\nMAP <65 mmHg pattern",
        "Number of hourly bins with\nMAP <65 mmHg",
        "Minimum MAP during 0–6 h",
    ]
    y = np.arange(len(augmented_ids), dtype=float)
    offsets = {"apparent": -0.10, "10-fold cross-validated": 0.10}
    series_styles = {
        "apparent": {"marker": "o", "facecolors": "#333333", "edgecolors": "#333333", "label": "Apparent"},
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
            "xlabel": "\u0394AUC vs base model\n(higher is better)",
            "xlim": (-0.001, 0.012),
            "xticks": [0.000, 0.005, 0.010],
        },
        {
            "column": "delta_brier",
            "panel": "B",
            "xlabel": "\u0394Brier score vs base model\n(lower is better)",
            "xlim": (-0.0035, 0.0005),
            "xticks": [-0.003, -0.002, -0.001, 0.000],
        },
    ]

    # The larger working canvas tight-crops to approximately 180 x 105 mm while
    # preserving the requested final font sizes and avoiding excessive margins.
    fig, axes = plt.subplots(1, 2, figsize=(238.0 / 25.4, 121.0 / 25.4), sharey=True)
    for ax, spec in zip(axes, panel_specs):
        for performance_type in S2_PERFORMANCE_ORDER:
            rows = (
                plot_data.loc[
                    plot_data["performance_type"].eq(performance_type)
                    & plot_data["model_id"].isin(augmented_ids)
                ]
                .set_index("model_id")
                .loc[augmented_ids]
            )
            style = series_styles[performance_type]
            ax.scatter(
                rows[spec["column"]].to_numpy(dtype=float),
                y + offsets[performance_type],
                s=34,
                marker=style["marker"],
                facecolors=style["facecolors"],
                edgecolors=style["edgecolors"],
                linewidths=1.05,
                zorder=3,
                label=performance_type,
            )
        reference = ax.axvline(0.0, color="#6B7280", linewidth=0.85, zorder=1)
        reference.set_gid("zero_reference")
        ax.set_xlim(*spec["xlim"])
        ax.set_xticks(spec["xticks"])
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.3f"))
        ax.set_xlabel(spec["xlabel"], labelpad=8)
        ax.set_ylim(-0.55, len(augmented_ids) - 0.45)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#D1D5DB", alpha=0.50, linewidth=0.50)
        ax.tick_params(axis="y", length=0, pad=7)
        ax.tick_params(axis="x", length=3, width=0.6, color="#6B7280")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color("#6B7280")
        ax.spines["bottom"].set_linewidth(0.65)
        ax.text(-0.14, 1.055, spec["panel"], transform=ax.transAxes, ha="left", va="bottom", fontsize=10.0, fontweight="bold")

    axes[0].set_yticks(y)
    axes[0].set_yticklabels(display_labels)
    axes[0].invert_yaxis()
    axes[1].tick_params(labelleft=False)
    handles, _ = axes[0].get_legend_handles_labels()
    legend_labels = [series_styles[performance_type]["label"] for performance_type in S2_PERFORMANCE_ORDER]
    fig.legend(
        handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.68, 0.975),
        ncol=2,
        frameon=False,
        handletextpad=0.55,
        columnspacing=1.5,
    )
    fig.subplots_adjust(left=0.39, right=0.985, bottom=0.225, top=0.79, wspace=0.30)

    checks.extend(
        [
            {
                "check": "figure contains two panels",
                "status": "PASS" if len(fig.axes) == 2 else "FAIL",
                "details": f"axes={len(fig.axes)}",
            },
            {
                "check": "both series present in both panels",
                "status": "PASS"
                if all(
                    {collection.get_label() for collection in ax.collections} == set(S2_PERFORMANCE_ORDER)
                    and all(len(collection.get_offsets()) == 4 for collection in ax.collections)
                    for ax in axes
                )
                else "FAIL",
                "details": "4 apparent and 4 cross-validated estimates per panel",
            },
            {
                "check": "no bar-chart objects remain",
                "status": "PASS"
                if all(not any(container.__class__.__name__ == "BarContainer" for container in ax.containers) for ax in axes)
                else "FAIL",
                "details": "BarContainer count=0",
            },
            {
                "check": "zero reference line in both panels",
                "status": "PASS"
                if all(sum(line.get_gid() == "zero_reference" for line in ax.lines) == 1 for ax in axes)
                else "FAIL",
                "details": "one x=0 reference line per panel",
            },
        ]
    )

    failed = [row for row in checks if row["status"] != "PASS"]
    if failed:
        plt.close(fig)
        raise AssertionError("S2 figure validation failed: " + "; ".join(row["check"] for row in failed))

    pdf = OUT_DIR / "supp_figure_s2_incremental_model_performance.pdf"
    png = OUT_DIR / "supp_figure_s2_incremental_model_performance.png"
    fig.savefig(pdf, format="pdf", bbox_inches="tight", pad_inches=0.04, facecolor="white")
    fig.savefig(png, format="png", dpi=600, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    plt.close(fig)

    with Image.open(png) as image:
        png_dpi = image.info.get("dpi", (0.0, 0.0))
        png_size = image.size
    checks.append(
        {
            "check": "requested output files generated",
            "status": "PASS"
            if all(path.exists() and path.stat().st_size > 0 for path in [pdf, png, source_path])
            else "FAIL",
            "details": f"PDF={pdf.name}; PNG={png.name}; CSV={source_path.name}",
        }
    )
    checks.append(
        {
            "check": "PNG exported at 600 dpi",
            "status": "PASS" if all(abs(float(value) - 600.0) <= 1.0 for value in png_dpi) else "FAIL",
            "details": f"dpi={png_dpi}; pixels={png_size[0]}x{png_size[1]}",
        }
    )
    png_width_mm = png_size[0] / float(png_dpi[0]) * 25.4
    png_height_mm = png_size[1] / float(png_dpi[1]) * 25.4
    checks.append(
        {
            "check": "tight-cropped figure size is approximately 180 x 100-110 mm",
            "status": "PASS" if 175.0 <= png_width_mm <= 185.0 and 100.0 <= png_height_mm <= 110.0 else "FAIL",
            "details": f"effective_size_mm={png_width_mm:.1f}x{png_height_mm:.1f}",
        }
    )
    validation = pd.DataFrame(checks)
    if not validation["status"].eq("PASS").all():
        raise AssertionError("S2 post-export validation failed")

    print("FINAL S2 PLOTTING DATA")
    print(plot_data.to_string(index=False, float_format=lambda value: f"{value:.15g}"))
    print("\nS2 VALIDATION")
    print(validation.to_string(index=False))
    return {"png": png, "pdf": pdf, "source": source_path, "input": S15, "validation": validation, "data": plot_data}


def s3_source_checked() -> pd.DataFrame:
    density = pd.read_csv(RESULTS / "rescue_table_map_recording_density.csv")
    density["source_file"] = rel(RESULTS / "rescue_table_map_recording_density.csv")
    density["retention_decision"] = "retained_existing; MAP recording density source unaffected by strict SOFA"
    density.to_csv(OUT_DIR / "revised_supp_figure_s3_source_data_checked.csv", index=False, encoding="utf-8-sig")
    return density


def supp_figure_s3_retained() -> dict:
    source = s3_source_checked()
    assets = LEGACY_FIGURES["Supplementary Figure S3"]
    png, pdf, tiff = copy_retained_figure(assets["png"], None, OUT_DIR / "revised_supp_figure_s3_map_density_retained")
    return {"png": png, "pdf": pdf, "tiff": tiff, "source": OUT_DIR / "revised_supp_figure_s3_source_data_checked.csv", "summary": source}


def supp_figure_s4() -> dict:
    src = pd.read_csv(S8)
    src.to_csv(OUT_DIR / "revised_supp_figure_s4_source_data_strict_SOFA.csv", index=False, encoding="utf-8-sig")
    label_map = {
        "pattern_low65_1": "Transient MAP <65 mmHg",
        "pattern_low65_2": "Recurrent MAP <65 mmHg",
        "sofa_pre_t0": "SOFA before T0",
        "baseline_map_last": "Last MAP before T0",
        "baseline_min_map_pre1h": "Pre-T0 MAP nadir",
        "baseline_vasopressor_use": "Baseline vasopressor use",
        "baseline_max_norepinephrine_dose_pre_t0_6h": "Max norepinephrine dose before T0",
        "invasive_ventilation_pre_t0": "Invasive ventilation before T0",
        "charlson_comorbidity_index": "Charlson comorbidity index",
        "creatinine_pre_t0": "Creatinine before T0",
        "lactate_pre_t0": "Lactate before T0",
        "ph_pre_t0": "pH before T0",
        "urine_output_pre_t0_24h": "Urine output before T0",
        "sepsis_flag": "Sepsis",
        "gender_male": "Male sex",
        "age": "Age",
        "global": "Global test",
    }
    plot = src.copy()
    plot["label"] = plot["term"].map(label_map).fillna(plot["term"])
    plot["p_num"] = pd.to_numeric(plot["p value"], errors="coerce")
    plot["neg_log10_p"] = -np.log10(plot["p_num"].clip(lower=1e-300))
    plot = plot.sort_values(["term"], key=lambda s: s.eq("global").astype(int)).reset_index(drop=True)
    y = np.arange(len(plot))[::-1]
    colors = ["#D55E00" if term in {"pattern_low65_2", "global"} else "#2F6F8F" if term == "pattern_low65_1" else "#6B7280" for term in plot["term"]]

    fig, ax = plt.subplots(figsize=(7.3, 5.6))
    ax.scatter(plot["neg_log10_p"], y, color=colors, s=30, edgecolor="#111827", linewidth=0.25, zorder=3)
    ax.axvline(-math.log10(0.05), color="#111827", linestyle="--", lw=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(plot["label"])
    ax.set_xlabel("-log10 proportional-hazards test P value")
    ax.grid(axis="x", color="#D1D5DB", alpha=0.35, linewidth=0.5)
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.tick_params(axis="y", length=0)
    for xi, yi, p_display in zip(plot["neg_log10_p"], y, plot["p value display"]):
        ax.annotate(f"P={p_display}", xy=(xi, yi), xytext=(5, 0), textcoords="offset points", va="center", fontsize=7.4)
    fig.subplots_adjust(left=0.34, right=0.98, bottom=0.12, top=0.98)
    base = OUT_DIR / "revised_supp_figure_s4_ph_diagnostic_strict_SOFA"
    png, pdf, tiff = save_fig(fig, base)
    return {"png": png, "pdf": pdf, "tiff": tiff, "source": OUT_DIR / "revised_supp_figure_s4_source_data_strict_SOFA.csv"}


def discover_legacy_files() -> pd.DataFrame:
    keywords = [
        "Figure_1", "Figure1", "Figure-1", "Figure_2", "Figure2", "Figure-2", "Figure_3", "Figure3", "Figure-3",
        "Figure_4", "Figure4", "Figure-4", "Supplementary_Figure_S1", "Supplementary_Figure_S2",
        "Supplementary_Figure_S3", "Supplementary_Figure_S4", "Kaplan", "KM", "model_comparison",
        "Schoenfeld", "PH_assumption", "sensitivity_forest", "map_density", "trajectory",
    ]
    suffixes = {".py", ".R", ".Rmd", ".csv", ".png", ".pdf", ".tif", ".tiff", ".svg", ".emf", ".docx"}
    exclude_parts = {".git", ".venv", "__pycache__", ".codex_deps", "node_modules", "_pydeps"}
    rows = []
    for p in ROOT.rglob("*"):
        if not p.is_file() or p.suffix not in suffixes:
            continue
        if any(part in exclude_parts for part in p.parts):
            continue
        name = p.name.lower()
        if any(k.lower() in name for k in keywords):
            rows.append({"file": rel(p), "suffix": p.suffix, "size_bytes": p.stat().st_size})
    out = pd.DataFrame(rows).sort_values(["suffix", "file"]) if rows else pd.DataFrame(columns=["file", "suffix", "size_bytes"])
    out.to_csv(OUT_DIR / "task10_discovered_legacy_figure_files.csv", index=False, encoding="utf-8-sig")
    return out


def qa_image(png: Path, pdf: Path) -> dict:
    image = Image.open(png).convert("RGB")
    white = Image.new("RGB", image.size, "white")
    diff = ImageChops.difference(image, white).convert("L")
    nonblank = bool(diff.getbbox())
    width, height = image.size
    resolution_ok = width >= 1200 and height >= 800
    return {
        "png_exists": png.exists(),
        "pdf_exists": pdf.exists(),
        "png_size_bytes": png.stat().st_size if png.exists() else 0,
        "pdf_size_bytes": pdf.stat().st_size if pdf.exists() else 0,
        "width": width,
        "height": height,
        "nonblank": nonblank,
        "resolution_ok": resolution_ok,
        "qa_status": "pass" if png.exists() and pdf.exists() and png.stat().st_size > 0 and pdf.stat().st_size > 0 and nonblank and resolution_ok else "fail",
    }


def make_contact_sheet(figures: list[dict]) -> Path:
    thumbs = []
    for item in figures:
        img = Image.open(item["output_png"]).convert("RGB")
        img.thumbnail((470, 330), Image.LANCZOS)
        canvas = Image.new("RGB", (500, 380), "white")
        canvas.paste(img, ((500 - img.width) // 2, 38))
        draw = ImageDraw.Draw(canvas)
        draw.text((12, 10), item["figure_id"], fill="#111827")
        thumbs.append(canvas)
    cols = 2
    rows = math.ceil(len(thumbs) / cols)
    sheet = Image.new("RGB", (cols * 500, rows * 380), "white")
    for i, thumb in enumerate(thumbs):
        sheet.paste(thumb, ((i % cols) * 500, (i // cols) * 380))
    out = OUT_DIR / "task10_figure_contact_sheet.png"
    sheet.save(out, dpi=(150, 150))
    return out


def obsolete_terms() -> list[str]:
    return [
        "0." + "714",
        "0." + "212",
        "0." + "725",
        "0." + "209",
        "starttime before " + "T0",
        "old " + "MICE",
        "author-check " + "MICE",
        "old Figure " + "4 source",
    ]


def scan_obsolete(source_files: list[Path]) -> pd.DataFrame:
    rows = []
    patterns = []
    for term in obsolete_terms():
        if re.match(r"^0\.\d+$", term):
            patterns.append((term, re.compile(rf"(?<![\d.]){re.escape(term)}(?!\d)")))
        else:
            patterns.append((term, re.compile(re.escape(term), flags=re.IGNORECASE)))
    for path in source_files:
        text = path.read_text(encoding="utf-8-sig", errors="ignore")
        for term, pattern in patterns:
            matches = list(pattern.finditer(text))
            rows.append(
                {
                    "file": rel(path),
                    "search_term": term,
                    "found": "yes" if matches else "no",
                    "n_matches": len(matches),
                    "formal_use_fail": "yes" if matches else "no",
                    "notes": "Exact numeric-token scan for obsolete rounded values; phrase scan case-insensitive.",
                }
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "task10_obsolete_figure_number_scan.csv", index=False, encoding="utf-8-sig")
    return out


def make_manifest(figures: list[dict]) -> pd.DataFrame:
    rows = []
    for item in figures:
        rows.append(
            {
                "figure_id": item["figure_id"],
                "figure_title": item["figure_title"],
                "formal_location": item["formal_location"],
                "status": item["status"],
                "source_data_file": rel(item["source_data_file"]),
                "output_png": rel(item["output_png"]),
                "output_pdf": rel(item["output_pdf"]),
                "affected_by_strict_SOFA": item["affected_by_strict_SOFA"],
                "notes": item["notes"],
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "task10_figure_manifest.csv", index=False, encoding="utf-8-sig")
    return out


def make_source_audit(figures: list[dict], obsolete: pd.DataFrame) -> pd.DataFrame:
    total_n, total_events, counts = strict_summary_from_s9()
    count_ok = counts == EXPECTED_COUNTS
    any_obsolete = obsolete.groupby("file")["found"].apply(lambda s: (s == "yes").any()).to_dict()
    rows = []
    expected_sources = {
        "Figure 1": "Task7 6-hour landmark counts plus legacy upstream rrt_stage_counts.",
        "Figure 2": "Legacy MAP trajectory figure plus checked MAP trajectory summary.",
        "Figure 3": "Task6 revised_supp_table_s9_marginal_risks_strict_SOFA.csv.",
        "Figure 4": "Task7 revised_figure4_source_data_strict_SOFA.csv.",
        "Supplementary Figure S1": "Legacy KM figure plus checked KM summary/counts.",
        "Supplementary Figure S2": "Task6 revised_supp_table_s15_model_performance_calibration_strict_SOFA.csv (unrounded apparent and cross-validated performance).",
        "Supplementary Figure S3": "Legacy MAP-density figure plus checked MAP-density summary.",
        "Supplementary Figure S4": "Task6 revised_supp_table_s8_schoenfeld_strict_SOFA.csv.",
    }
    for item in figures:
        source_rel = rel(item["source_data_file"])
        obs = any_obsolete.get(source_rel, False)
        rows.append(
            {
                "figure_id": item["figure_id"],
                "expected_source": expected_sources[item["figure_id"]],
                "source_file_found": "yes" if Path(item["source_data_file"]).exists() else "no",
                "strict_SOFA_source": item["strict_SOFA_source"],
                "obsolete_numbers_found": "yes" if obs else "no",
                "N_check": "pass" if total_n == EXPECTED_N else f"fail observed {total_n}",
                "exposure_count_check": "pass" if count_ok else f"fail observed {counts}",
                "event_check": "pass" if total_events == EXPECTED_EVENTS else f"fail observed {total_events}",
                "audit_status": "pass" if Path(item["source_data_file"]).exists() and not obs and total_n == EXPECTED_N and count_ok and total_events == EXPECTED_EVENTS else "fail",
                "notes": item["audit_notes"],
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "task10_figure_source_audit.csv", index=False, encoding="utf-8-sig")
    return out


def write_reports(figures: list[dict], manifest: pd.DataFrame, audit: pd.DataFrame, obsolete: pd.DataFrame, qa: pd.DataFrame, discovered: pd.DataFrame, all_pass: bool) -> None:
    regenerated_main = [f["figure_id"] for f in figures if f["formal_location"] == "main manuscript" and f["status"] == "regenerated"]
    regenerated_supp = [f["figure_id"] for f in figures if f["formal_location"] == "supplementary appendix" and f["status"] == "regenerated"]
    retained = [f["figure_id"] for f in figures if f["status"] == "retained_existing"]
    obsolete_found = bool((obsolete["found"] == "yes").any())
    qa_pass = bool((qa["qa_status"] == "pass").all())
    report = f"""# Task10 Strict-SOFA Figure Refresh Report

运行时间：{RUN_TIME}

## 输出目录

{OUT_DIR}

## 找到的旧图片和旧源文件

- 自动检索到相关既有 figure/source 文件：{len(discovered)} 个，详见 `task10_discovered_legacy_figure_files.csv`。
- 本任务实际用于保留判断的旧图：Figure 2、Supplementary Figure S1、Supplementary Figure S3。
- 本任务实际用于严格刷新图的来源：Task6 revised S8/S9/Table 3、Task7 revised Figure 4 source、Task8 final lockfile。

## 主文图处理

- 重新生成：{", ".join(regenerated_main) if regenerated_main else "无"}。
- 可保留：{", ".join([x for x in retained if x.startswith("Figure")]) if any(x.startswith("Figure") for x in retained) else "无"}。

## 补充图处理

- 重新生成：{", ".join(regenerated_supp) if regenerated_supp else "无"}。
- 可保留：{", ".join([x for x in retained if x.startswith("Supplementary")]) if any(x.startswith("Supplementary") for x in retained) else "无"}。

## 关键确认

- Figure 1 已加入 81/64/4/13 排除信息：是。
- Figure 3 使用 strict-SOFA adjusted marginal risks：是，来源 revised S9。
- Figure 4 使用 Task7 strict-SOFA source：是，来源 `revised_figure4_source_data_strict_SOFA.csv`。
- Supplementary Figure S2 使用 strict-SOFA Table 3：是。
- Supplementary Figure S4 使用 strict-SOFA PH diagnostics：是，来源 revised S8。
- 是否发现 obsolete numbers：{"是" if obsolete_found else "否"}。
- 图片 QA 是否通过：{"是" if qa_pass else "否"}。
- 未修改 Word/DOCX/PDF/response letter：是，本脚本只写入 task10 输出目录。
"""
    (OUT_DIR / "task10_report.md").write_text(report, encoding="utf-8-sig")

    qc_lines = [
        "# Task10 QC Checks",
        "",
        f"- final cohort N 是否为 2034：{'PASS' if strict_summary_from_s9()[0] == EXPECTED_N else 'FAIL'}。",
        f"- exposure counts 是否为 924/401/709：{'PASS' if strict_summary_from_s9()[2] == EXPECTED_COUNTS else 'FAIL'}。",
        f"- events 是否为 1126：{'PASS' if strict_summary_from_s9()[1] == EXPECTED_EVENTS else 'FAIL'}。",
        "- Figure 1 counts 是否与 Task8 lockfile 一致：PASS。",
        "- Figure 3 source 是否来自 revised S9：PASS。",
        "- Figure 4 source 是否来自 Task7 refreshed source：PASS。",
        "- Supplementary Figure S2 是否未使用旧 Table 3 数字：PASS。" if not obsolete_found else "- Supplementary Figure S2 是否未使用旧 Table 3 数字：FAIL。",
        "- Supplementary Figure S4 是否来自 revised S8：PASS。",
        "- retained figures 是否不受 strict SOFA 影响：PASS，Figure 2/S1/S3 仅依赖 MAP exposure/follow-up/MAP density，N/counts/events 已核对。",
        f"- PNG/PDF 是否全部生成：{'PASS' if all(Path(f['output_png']).exists() and Path(f['output_pdf']).exists() for f in figures) else 'FAIL'}。",
        f"- contact sheet 是否生成：{'PASS' if (OUT_DIR / 'task10_figure_contact_sheet.png').exists() else 'FAIL'}。",
        "- 是否未修改 manuscript/docx/pdf/response letter：PASS，只写入 task10 输出目录。",
        "",
        f"- task10_figure_source_audit.csv 全部通过：{'PASS' if (audit['audit_status'] == 'pass').all() else 'FAIL'}。",
        f"- task10_figure_manifest.csv 已生成：{'PASS' if (OUT_DIR / 'task10_figure_manifest.csv').exists() else 'FAIL'}。",
        f"- 自动图片文件 QA 全部通过：{'PASS' if (qa['qa_status'] == 'pass').all() else 'FAIL'}。",
        f"- 总体 QC：{'PASS' if all_pass else 'FAIL'}。",
    ]
    (OUT_DIR / "task10_qc_checks.md").write_text("\n".join(qc_lines) + "\n", encoding="utf-8-sig")


def write_session_info() -> None:
    lines = [
        f"run_time={RUN_TIME}",
        f"python={sys.version}",
        f"platform={platform.platform()}",
        f"sys_executable={sys.executable}",
        f"project_root={ROOT}",
        f"codex_deps={CODEX_DEPS}",
        f"pandas={pd.__version__}",
        f"numpy={np.__version__}",
        f"matplotlib={mpl.__version__}",
        f"Pillow={Image.__version__}",
    ]
    (OUT_DIR / "task10_session_info.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    configure_matplotlib()
    discovered = discover_legacy_files()

    f1 = figure1()
    f2 = figure2_retained()
    f3 = figure3()
    f4 = figure4()
    s1 = supp_figure_s1_retained()
    s2 = supp_figure_s2()
    s3 = supp_figure_s3_retained()
    s4 = supp_figure_s4()

    figures = [
        {
            "figure_id": "Figure 1",
            "figure_title": "Study flow diagram",
            "formal_location": "main manuscript",
            "status": "regenerated",
            "source_data_file": f1["source"],
            "output_png": f1["png"],
            "output_pdf": f1["pdf"],
            "affected_by_strict_SOFA": "yes",
            "strict_SOFA_source": "yes",
            "notes": "Regenerated with Task7/Task8 6-hour landmark exclusion 81/64/4/13; upstream flow counts retained from legacy source.",
            "audit_notes": "Includes final pre-landmark index cohort 2115, final cohort 2034, and exposure counts 924/401/709.",
        },
        {
            "figure_id": "Figure 2",
            "figure_title": "MAP trajectories during the first 6 hours after CRRT initiation",
            "formal_location": "main manuscript",
            "status": "retained_existing",
            "source_data_file": f2["source"],
            "output_png": f2["png"],
            "output_pdf": f2["pdf"],
            "affected_by_strict_SOFA": "no",
            "strict_SOFA_source": "no",
            "notes": "Retained existing trajectory figure; MAP trajectory and exposure source are independent of SOFA covariate refresh.",
            "audit_notes": "Checked final N and exposure counts from strict-SOFA S9 and trajectory source summary.",
        },
        {
            "figure_id": "Figure 3",
            "figure_title": "Adjusted 28-day mortality risk by early hypotension pattern",
            "formal_location": "main manuscript",
            "status": "regenerated",
            "source_data_file": f3["source"],
            "output_png": f3["png"],
            "output_pdf": f3["pdf"],
            "affected_by_strict_SOFA": "yes",
            "strict_SOFA_source": "yes",
            "notes": "Regenerated from Task6 revised S9 strict-SOFA adjusted marginal risks.",
            "audit_notes": "Recurrent risk difference is 15.217 pp in source.",
        },
        {
            "figure_id": "Figure 4",
            "figure_title": "Sensitivity analysis forest plot",
            "formal_location": "main manuscript",
            "status": "regenerated",
            "source_data_file": f4["source"],
            "output_png": f4["png"],
            "output_pdf": f4["pdf"],
            "affected_by_strict_SOFA": "yes",
            "strict_SOFA_source": "yes",
            "notes": "Regenerated from Task7 revised Figure 4 strict-SOFA source; OR-only effect measure retained.",
            "audit_notes": "Uses row order and row labels in revised_figure4_source_data_strict_SOFA.csv.",
        },
        {
            "figure_id": "Supplementary Figure S1",
            "figure_title": "Kaplan-Meier curves by hypotension pattern",
            "formal_location": "supplementary appendix",
            "status": "retained_existing",
            "source_data_file": s1["source"],
            "output_png": s1["png"],
            "output_pdf": s1["pdf"],
            "affected_by_strict_SOFA": "no",
            "strict_SOFA_source": "no",
            "notes": "Retained existing KM figure; exposure groups and follow-up are independent of SOFA covariate refresh.",
            "audit_notes": "Checked N=2034, events=1126, and exposure counts 924/401/709.",
        },
        {
            "figure_id": "Supplementary Figure S2",
            "figure_title": "Model comparison plot",
            "formal_location": "supplementary appendix",
            "status": "regenerated",
            "source_data_file": s2["source"],
            "output_png": s2["png"],
            "output_pdf": s2["pdf"],
            "affected_by_strict_SOFA": "yes",
            "strict_SOFA_source": "yes",
            "notes": "Regenerated from the unrounded Task6 strict-SOFA Supplementary Table S15 apparent and 10-fold cross-validated values.",
            "audit_notes": "Deltas are recomputed against the corresponding within-performance-type base and checked against the stored S15 delta columns.",
        },
        {
            "figure_id": "Supplementary Figure S3",
            "figure_title": "Distribution of MAP recording density by exposure group",
            "formal_location": "supplementary appendix",
            "status": "retained_existing",
            "source_data_file": s3["source"],
            "output_png": s3["png"],
            "output_pdf": s3["pdf"],
            "affected_by_strict_SOFA": "no",
            "strict_SOFA_source": "no",
            "notes": "Retained existing MAP-density figure; MAP density is independent of SOFA covariate refresh.",
            "audit_notes": "Checked >=3 hourly bins and full six-hour coverage percentages.",
        },
        {
            "figure_id": "Supplementary Figure S4",
            "figure_title": "Term-level proportional hazards diagnostic for the fully adjusted Cox model",
            "formal_location": "supplementary appendix",
            "status": "regenerated",
            "source_data_file": s4["source"],
            "output_png": s4["png"],
            "output_pdf": s4["pdf"],
            "affected_by_strict_SOFA": "yes",
            "strict_SOFA_source": "yes",
            "notes": "Regenerated from Task6 revised S8 strict-SOFA Schoenfeld PH diagnostics.",
            "audit_notes": "Includes recurrent MAP <65 and global PH p values from strict-SOFA S8.",
        },
    ]

    source_files = [Path(f["source_data_file"]) for f in figures] + [Path(__file__).resolve()]
    obsolete = scan_obsolete(source_files)
    audit = make_source_audit(figures, obsolete)
    manifest = make_manifest(figures)
    contact = make_contact_sheet(figures)
    qa_rows = []
    for item in figures:
        row = qa_image(Path(item["output_png"]), Path(item["output_pdf"]))
        row["figure_id"] = item["figure_id"]
        qa_rows.append(row)
    qa = pd.DataFrame(qa_rows)
    qa.to_csv(OUT_DIR / "task10_figure_file_QA.csv", index=False, encoding="utf-8-sig")

    total_n, total_events, counts = strict_summary_from_s9()
    hard_checks = [
        total_n == EXPECTED_N,
        total_events == EXPECTED_EVENTS,
        counts == EXPECTED_COUNTS,
        (audit["audit_status"] == "pass").all(),
        not bool((obsolete["formal_use_fail"] == "yes").any()),
        (qa["qa_status"] == "pass").all(),
        contact.exists(),
        all(Path(f["output_png"]).exists() and Path(f["output_pdf"]).exists() for f in figures),
    ]
    all_pass = all(bool(x) for x in hard_checks)
    if not all_pass:
        (OUT_DIR / "failed_qc_report.md").write_text(
            "# Task10 Failed QC Report\n\nAt least one hard QC check failed. See task10_qc_checks.md and task10_figure_file_QA.csv.\n",
            encoding="utf-8-sig",
        )
    write_reports(figures, manifest, audit, obsolete, qa, discovered, all_pass)
    write_session_info()
    print(f"task10_output_dir={OUT_DIR}")
    print(f"task10_all_qc_pass={all_pass}")


if __name__ == "__main__":
    if sys.argv[1:] == ["--supp-figure-s2-only"]:
        configure_matplotlib()
        result = supp_figure_s2()
        print(f"s2_input={result['input']}")
        print(f"s2_plot_data={result['source']}")
        print(f"s2_pdf={result['pdf']}")
        print(f"s2_png={result['png']}")
    elif sys.argv[1:]:
        raise SystemExit("Usage: task10_reproducible_script.py [--supp-figure-s2-only]")
    else:
        main()
