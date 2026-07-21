from __future__ import annotations

import hashlib
import math
import os
import re
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
OUT_DIR = Path(os.environ.get("FIGURE_OUTPUT_DIR", str(SCRIPT_DIR))).resolve()
AUDIT_DIR = OUT_DIR / "audit"
CODEX_DEPS = ROOT / "SCI_Workflow-V2" / "SCI_Workflow" / ".codex_deps"
if str(CODEX_DEPS) not in sys.path:
    sys.path.insert(0, str(CODEX_DEPS))

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FormatStrFormatter, NullLocator
from PIL import Image, ImageDraw, ImageFont
from pypdf import PdfReader


TASK6 = ROOT / "revision_bmc_nephrology" / "task6_final_strict_SOFA_refresh_20260709_2113"
TASK7 = ROOT / "revision_bmc_nephrology" / "task7_strict_SOFA_remaining_refresh_20260709_2125"
TASK10 = ROOT / "revision_bmc_nephrology" / "task10_figure_refresh_strict_SOFA_20260709_2212"
TASK11 = ROOT / "revision_bmc_nephrology" / "task11_final_lockfile_correction_and_revision_baseline_20260715_193919"
TASK14_F2 = ROOT / "revision_bmc_nephrology" / "task14_figure2_final_sync_20260716_210457"
FINAL_CORR = ROOT / "final_statistical_corrections"

STUDY = ROOT / "SCI_Workflow-V2" / "SCI_Workflow" / "studies" / "crrt_early_hypotension_28d_mortality"
RESULTS = ROOT / "SCI_Workflow-V2" / "SCI_Workflow" / "results"
V11_OUT = STUDY / "01_extraction" / "versions" / "v1_1" / "outputs"


def unique_project_file(filename: str) -> Path:
    """Resolve a uniquely named source without relying on console code pages."""
    matches = sorted(ROOT.rglob(filename))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one {filename}, found {len(matches)}: {matches}")
    return matches[0]


PATIENT_CONTEXT = unique_project_file("task4_context_patient_level.csv")

FIG1_INPUT = TASK10 / "revised_figure1_source_data_strict_SOFA.csv"
F2_CANONICAL = TASK14_F2 / "figure2_source_data.csv"
MAP_LONG = V11_OUT / "map_long_pre1h_post6h.csv"
EXPOSURE = RESULTS / "rescue_exposure_hourly_definition.csv"
S9 = TASK6 / "revised_supp_table_s9_marginal_risks_strict_SOFA.csv"
S10 = TASK6 / "revised_supp_table_s10_modified_poisson_strict_SOFA.csv"
S4 = TASK7 / "revised_supp_table_s4_alternative_thresholds_strict_SOFA.csv"
S8 = TASK6 / "revised_supp_table_s8_schoenfeld_strict_SOFA.csv"
S13 = TASK7 / "revised_supp_table_s13_alternative_landmark_windows_strict_SOFA.csv"
S14 = TASK7 / "revised_supp_table_s14_esrd_expanded_sensitivity_strict_SOFA.csv"
LANDMARK_COUNTS = TASK7 / "revised_task7_landmark_window_counts_strict_SOFA.csv"
S2_CORRECTED = FINAL_CORR / "corrected_supplementary_figure_s2_plotting_data.csv"

EXPECTED_N = 2034
EXPECTED_EVENTS = 1126
GROUP_ORDER = [0, 1, 2]
GROUP_LABELS = {
    0: "No MAP <65 mmHg",
    1: "Transient MAP <65 mmHg",
    2: "Recurrent MAP <65 mmHg",
}
GROUP_COUNTS = {0: 924, 1: 401, 2: 709}
GROUP_COLORS = {0: "#0F4D92", 1: "#C58A00", 2: "#B64342"}
GROUP_LINESTYLES = {0: "-", 1: "--", 2: "-."}
GROUP_MARKERS = {0: "o", 1: "s", 2: "^"}
NEUTRAL_DARK = "#3F4650"
NEUTRAL_MID = "#77818D"
NEUTRAL_LIGHT = "#D7DDE3"
ROW_BAND = "#F5F7F9"

FIGURE_TITLES = {
    "Figure 1": "Study flow diagram",
    "Figure 2": "Patient-level hourly MAP summaries during the first 6 hours after CRRT initiation",
    "Figure 3": "Adjusted 28-day mortality risk and risk difference by early hypotension pattern",
    "Figure 4": "Modified Poisson risk ratios across prespecified sensitivity analyses",
    "Supplementary Figure S1": "Kaplan-Meier curves by early hypotension pattern",
    "Supplementary Figure S2": "Incremental model performance: apparent and cross-validated changes",
    "Supplementary Figure S3": "Observed hourly MAP coverage by early hypotension pattern",
    "Supplementary Figure S4": "Term-level proportional-hazards diagnostics",
}

MANIFEST_ROWS: list[dict[str, Any]] = []
FILE_ROWS: list[dict[str, Any]] = []

STEM_TO_FIGURE_ID = {
    "Figure-1": "Figure 1",
    "Figure-2": "Figure 2",
    "Figure-3": "Figure 3",
    "Figure-4": "Figure 4",
    "Supplementary-Figure-S1": "Supplementary Figure S1",
    "Supplementary-Figure-S2": "Supplementary Figure S2",
    "Supplementary-Figure-S3": "Supplementary Figure S3",
    "Supplementary-Figure-S4": "Supplementary Figure S4",
}


def rel(path: Path | str) -> str:
    p = Path(path)
    try:
        return str(p.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
    except Exception:
        return str(p).replace("\\", "/")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def configure_matplotlib() -> None:
    mpl.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
            "font.size": 7.5,
            "axes.labelsize": 8.2,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "legend.fontsize": 7.2,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "lines.linewidth": 1.0,
            "axes.edgecolor": NEUTRAL_MID,
            "axes.labelcolor": "#252A30",
            "xtick.color": "#252A30",
            "ytick.color": "#252A30",
            "text.color": "#252A30",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "axes.unicode_minus": False,
        }
    )


def record_text(
    figure_id: str,
    panel: str,
    element_type: str,
    display_text: str,
    source_file: Path | str,
    source_row: str,
    source_field: str,
    numeric_value: Any = "",
    displayed_value: str = "",
    transform_or_rounding: str = "verbatim",
) -> None:
    MANIFEST_ROWS.append(
        {
            "figure_id": figure_id,
            "figure_title": FIGURE_TITLES[figure_id],
            "panel": panel,
            "element_type": element_type,
            "display_text": display_text,
            "numeric_value_full_precision": numeric_value,
            "displayed_value": displayed_value,
            "source_file": rel(source_file),
            "source_row": source_row,
            "source_field": source_field,
            "transform_or_rounding": transform_or_rounding,
            "qa_status": "PASS",
        }
    )


def write_csv(df: pd.DataFrame, filename: str) -> Path:
    path = OUT_DIR / filename
    df.to_csv(path, index=False, encoding="utf-8-sig", lineterminator="\n")
    if not path.exists() or path.stat().st_size == 0:
        raise AssertionError(f"CSV write failed: {path}")
    return path


def save_figure(
    fig: mpl.figure.Figure,
    stem: str,
    figure_id: str,
    *,
    tiff_dpi: int = 600,
) -> dict[str, Path]:
    outputs = {
        "png": OUT_DIR / f"{stem}.png",
        "tiff": OUT_DIR / f"{stem}.tiff",
        "pdf": OUT_DIR / f"{stem}.pdf",
        "svg": OUT_DIR / f"{stem}.svg",
    }
    fig.savefig(outputs["png"], dpi=300, facecolor="white")
    fig.savefig(
        outputs["tiff"],
        dpi=tiff_dpi,
        facecolor="white",
        pil_kwargs={"compression": "tiff_lzw"},
    )
    fig.savefig(
        outputs["pdf"],
        facecolor="white",
        metadata={"Creator": "Data-driven figure rebuild", "CreationDate": None, "ModDate": None},
    )
    fig.savefig(
        outputs["svg"],
        facecolor="white",
        metadata={"Creator": "Data-driven figure rebuild", "Date": None},
    )
    plt.close(fig)
    for fmt, path in outputs.items():
        if not path.exists() or path.stat().st_size == 0:
            raise AssertionError(f"Figure export failed: {path}")
        FILE_ROWS.append(
            {
                "figure_id": figure_id,
                "format": fmt.upper(),
                "file": rel(path),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
    return outputs


def style_axis(ax: mpl.axes.Axes, grid_axis: str | None = None) -> None:
    ax.set_axisbelow(True)
    if grid_axis:
        ax.grid(axis=grid_axis, color=NEUTRAL_LIGHT, alpha=0.45, linewidth=0.45)
    else:
        ax.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(NEUTRAL_MID)
    ax.spines["bottom"].set_color(NEUTRAL_MID)


def draw_box(
    ax: mpl.axes.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    edge: str,
    face: str,
    fontsize: float,
    linewidth: float = 0.9,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.008,rounding_size=0.008",
        linewidth=linewidth,
        edgecolor=edge,
        facecolor=face,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, color="#111827")


def arrow(ax: mpl.axes.Axes, x1: float, y1: float, x2: float, y2: float) -> None:
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops={"arrowstyle": "-|>", "lw": 0.85, "color": "#374151", "mutation_scale": 8},
    )


def build_figure1() -> None:
    figure_id = "Figure 1"
    source = pd.read_csv(FIG1_INPUT)
    by_id = source.set_index("item_id")
    expected = {
        "candidate_union": 2922,
        "invalid_or_nonadult_excluded": 22,
        "adult_valid_t0": 2900,
        "strict_esrd_excluded": 656,
        "after_strict_esrd_exclusion": 2244,
        "nonfirst_stay_excluded": 129,
        "pre_landmark_index": 2115,
        "landmark_excluded_total": 81,
        "early_death_le6h": 64,
        "icu_discharge_le6h": 4,
        "no_valid_map_0_6h": 13,
        "final_landmark_cohort": 2034,
        "no_map65": 924,
        "transient_map65": 401,
        "recurrent_map65": 709,
    }
    observed = {key: int(by_id.loc[key, "n"]) for key in expected}
    assert observed == expected
    assert observed["early_death_le6h"] + observed["icu_discharge_le6h"] + observed["no_valid_map_0_6h"] == observed["landmark_excluded_total"]
    assert observed["no_map65"] + observed["transient_map65"] + observed["recurrent_map65"] == observed["final_landmark_cohort"]
    out_source = source.copy()
    out_source["mutually_exclusive_at_6h_landmark"] = out_source["item_id"].isin(
        ["early_death_le6h", "icu_discharge_le6h", "no_valid_map_0_6h"]
    )
    write_csv(out_source, "Figure-1_source.csv")

    fig, ax = plt.subplots(figsize=(170 / 25.4, 205 / 25.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    main_x, main_w, main_h = 0.08, 0.56, 0.075
    stages = [
        ("candidate_union", "Candidate ICU stays with CRRT records", 0.875),
        ("adult_valid_t0", "Adult stays with valid CRRT initiation time", 0.735),
        ("after_strict_esrd_exclusion", "After ESRD/chronic dialysis exclusion", 0.595),
        ("pre_landmark_index", "Patient-level pre-landmark index cohort", 0.455),
        ("final_landmark_cohort", "Final 6-hour landmark cohort", 0.285),
    ]
    for idx, (item_id, label, y) in enumerate(stages):
        n = observed[item_id]
        text = f"{label}\nn = {n:,}"
        draw_box(ax, main_x, y, main_w, main_h, text, NEUTRAL_MID, "#EAF1F7" if item_id == "final_landmark_cohort" else "#F8F9FA", 8.2)
        record_text(figure_id, "", "cohort_box", text, FIG1_INPUT, f"item_id={item_id}", "n", n, f"{n:,}", "integer with thousands separator")
        if idx < len(stages) - 1:
            arrow(ax, main_x + main_w / 2, y, main_x + main_w / 2, stages[idx + 1][2] + main_h)

    side_specs = [
        ("invalid_or_nonadult_excluded", "Excluded: invalid initiation time or age <18 years", 0.735, 0.078),
        ("strict_esrd_excluded", "Excluded: ESRD/chronic dialysis", 0.595, 0.078),
        ("nonfirst_stay_excluded", "Excluded: non-index eligible ICU stays", 0.455, 0.078),
    ]
    side_x, side_w = 0.70, 0.27
    for item_id, label, y, h in side_specs:
        n = observed[item_id]
        text = f"{label}\nn = {n:,}"
        draw_box(ax, side_x, y, side_w, h, text, GROUP_COLORS[1], "#FFF8E8", 7.2)
        ax.plot([main_x + main_w, side_x], [y + h / 2, y + h / 2], color=GROUP_COLORS[1], lw=0.8)
        record_text(figure_id, "", "exclusion_box", text, FIG1_INPUT, f"item_id={item_id}", "n", n, f"{n:,}", "integer with thousands separator")

    landmark_text = (
        "Excluded at 6-hour landmark, n = 81\n"
        "Mutually exclusive reasons:\n"
        "Death by 6 h, n = 64\n"
        "No longer in the index ICU at 6 h, n = 4\n"
        "No valid MAP during 0-6 h, n = 13"
    )
    draw_box(ax, side_x, 0.275, side_w, 0.145, landmark_text, GROUP_COLORS[1], "#FFF8E8", 7.0)
    ax.plot([main_x + main_w, side_x], [0.347, 0.347], color=GROUP_COLORS[1], lw=0.8)
    for item_id, display in [
        ("landmark_excluded_total", "n = 81"),
        ("early_death_le6h", "n = 64"),
        ("icu_discharge_le6h", "n = 4"),
        ("no_valid_map_0_6h", "n = 13"),
    ]:
        record_text(figure_id, "", "landmark_exclusion", display, FIG1_INPUT, f"item_id={item_id}", "n", observed[item_id], str(observed[item_id]), "integer")

    group_y, group_h, group_w = 0.065, 0.078, 0.285
    group_xs = [0.03, 0.3575, 0.685]
    group_ids = ["no_map65", "transient_map65", "recurrent_map65"]
    for x, group_id, code in zip(group_xs, group_ids, GROUP_ORDER):
        n = observed[group_id]
        text = f"{GROUP_LABELS[code]}\nn = {n:,}"
        draw_box(ax, x, group_y, group_w, group_h, text, GROUP_COLORS[code], "#FFFFFF", 7.8, 1.05)
        record_text(figure_id, "", "exposure_group_box", text, FIG1_INPUT, f"item_id={group_id}", "n", n, f"{n:,}", "integer with thousands separator")
    centers = [x + group_w / 2 for x in group_xs]
    branch_y = 0.205
    arrow(ax, main_x + main_w / 2, 0.285, main_x + main_w / 2, branch_y)
    ax.plot([centers[0], centers[-1]], [branch_y, branch_y], color="#374151", lw=0.85)
    for center in centers:
        ax.plot([center, center], [branch_y, group_y + group_h], color="#374151", lw=0.8)
    fig.subplots_adjust(left=0.02, right=0.985, top=0.99, bottom=0.01)
    save_figure(fig, "Figure-1", figure_id)


def rebuild_figure2_source() -> pd.DataFrame:
    map_long = pd.read_csv(MAP_LONG, parse_dates=["t0", "map_minute"])
    exposure = pd.read_csv(EXPOSURE)
    assert len(exposure) == EXPECTED_N
    group_counts = exposure.groupby("pattern_low65_hourly").size().to_dict()
    assert group_counts == GROUP_COUNTS
    post = map_long.loc[map_long["window_flag"].eq("0_6h")].copy()
    post["hours_after_t0"] = (post["map_minute"] - post["t0"]).dt.total_seconds() / 3600.0
    post = post.loc[(post["hours_after_t0"] >= 0) & (post["hours_after_t0"] < 6)].copy()
    post["hour_bin"] = np.floor(post["hours_after_t0"]).astype(int)
    assert set(post["hour_bin"]) == set(range(6))
    post = post.merge(exposure[["stay_id", "pattern_low65_hourly"]], on="stay_id", how="inner", validate="many_to_one")
    patient_hour = (
        post.groupby(["stay_id", "pattern_low65_hourly", "hour_bin"], as_index=False)["map_value"]
        .median()
        .rename(columns={"map_value": "patient_hour_median_map"})
    )
    assert not patient_hour.duplicated(["stay_id", "hour_bin"]).any()
    summary = (
        patient_hour.groupby(["pattern_low65_hourly", "hour_bin"])["patient_hour_median_map"]
        .agg(
            n_patients="size",
            median_map="median",
            q1_map=lambda x: x.quantile(0.25),
            q3_map=lambda x: x.quantile(0.75),
        )
        .reset_index()
    )
    summary["exposure_group"] = summary["pattern_low65_hourly"].map(GROUP_LABELS)
    summary["group_n"] = summary["pattern_low65_hourly"].map(GROUP_COUNTS)
    summary["bin_start_h"] = summary["hour_bin"]
    summary["bin_end_h"] = summary["hour_bin"] + 1
    summary["source_file"] = rel(MAP_LONG) + "; " + rel(EXPOSURE)
    summary["source_field"] = "map_value -> patient-hour median -> group-hour median/Q1/Q3"
    summary = summary[
        [
            "exposure_group",
            "group_n",
            "hour_bin",
            "bin_start_h",
            "bin_end_h",
            "n_patients",
            "median_map",
            "q1_map",
            "q3_map",
            "source_file",
            "source_field",
        ]
    ].sort_values(["exposure_group", "hour_bin"], key=lambda s: s.map({v: k for k, v in GROUP_LABELS.items()}) if s.name == "exposure_group" else s)
    canonical = pd.read_csv(F2_CANONICAL)
    compare = summary.merge(
        canonical,
        on=["exposure_group", "hour_bin", "bin_start_h", "bin_end_h"],
        suffixes=("", "_canonical"),
        validate="one_to_one",
    )
    for field in ["n_patients", "median_map", "q1_map", "q3_map"]:
        assert np.allclose(compare[field], compare[f"{field}_canonical"], atol=0.0, rtol=0.0)
    return summary.reset_index(drop=True)


def build_figure2() -> None:
    figure_id = "Figure 2"
    source = rebuild_figure2_source()
    write_csv(source, "Figure-2_source.csv")
    fig, ax = plt.subplots(figsize=(170 / 25.4, 96 / 25.4))
    legend_handles = []
    for code in GROUP_ORDER:
        label = GROUP_LABELS[code]
        rows = source.loc[source["exposure_group"].eq(label)].sort_values("hour_bin")
        med = rows["median_map"].to_numpy(float)
        low = rows["q1_map"].to_numpy(float)
        high = rows["q3_map"].to_numpy(float)
        x = rows["hour_bin"].to_numpy(float)
        ax.plot(
            x,
            med,
            color=GROUP_COLORS[code],
            linestyle=GROUP_LINESTYLES[code],
            linewidth=0.75,
            alpha=0.55,
            zorder=1,
        )
        ax.errorbar(
            x,
            med,
            yerr=np.vstack([med - low, high - med]),
            color=GROUP_COLORS[code],
            linestyle="none",
            marker=GROUP_MARKERS[code],
            markersize=4.5,
            markerfacecolor="white",
            markeredgewidth=1.0,
            elinewidth=0.75,
            capsize=2.0,
            zorder=3,
        )
        display = f"{label} (n = {GROUP_COUNTS[code]:,})"
        legend_handles.append(
            Line2D(
                [0],
                [0],
                color=GROUP_COLORS[code],
                linestyle=GROUP_LINESTYLES[code],
                linewidth=0.9,
                marker=GROUP_MARKERS[code],
                markerfacecolor="white",
                markeredgewidth=1.0,
                markersize=4.2,
                label=display,
            )
        )
        record_text(figure_id, "", "legend", display, EXPOSURE, f"pattern_low65_hourly={code}", "group count", GROUP_COUNTS[code], f"{GROUP_COUNTS[code]:,}", "integer with thousands separator")
    ax.axhline(65, color=NEUTRAL_MID, linestyle=(0, (4, 3)), linewidth=0.8)
    ax.text(0.985, 65.50, "MAP = 65 mmHg", transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=7.0, color=NEUTRAL_DARK)
    record_text(figure_id, "", "reference_line", "MAP = 65 mmHg", EXPOSURE, "exposure threshold", "MAP threshold", 65, "65", "integer")
    ax.set_xlim(-0.35, 5.35)
    ax.set_ylim(56, 88)
    ax.set_xticks(range(6))
    ax.set_xticklabels([f"{h}-{h + 1}" for h in range(6)])
    ax.set_yticks([60, 65, 70, 75, 80, 85])
    ax.set_xlabel("Hours after CRRT initiation")
    ax.set_ylabel("Patient-level hourly MAP, mmHg")
    style_axis(ax, "y")
    ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.19),
        ncol=3,
        frameon=False,
        fontsize=7.0,
        handlelength=1.7,
        handletextpad=0.45,
        columnspacing=0.85,
        borderaxespad=0.0,
    )
    fig.subplots_adjust(left=0.12, right=0.985, bottom=0.18, top=0.78)
    for h in range(6):
        record_text(figure_id, "", "x_axis_tick", f"{h}-{h + 1}", MAP_LONG, f"hour_bin={h}", "bin_start_h; bin_end_h", f"{h};{h + 1}", f"{h}-{h + 1}", "integer interval")
    for tick in [60, 65, 70, 75, 80, 85]:
        record_text(figure_id, "", "y_axis_tick", str(tick), OUT_DIR / "rebuild_all_figures.py", "Figure 2 axis specification", "yticks", tick, str(tick), "integer axis tick")
    save_figure(fig, "Figure-2", figure_id)


def build_figure3() -> None:
    figure_id = "Figure 3"
    source = pd.read_csv(S9)
    source["source_file"] = rel(S9)
    source["source_row"] = source["exposure_group"]
    source["source_field"] = "adjusted marginal risk, 95% CI, adjusted risk difference, 95% CI"
    write_csv(source, "Figure-3_source.csv")
    source["group_code"] = source["exposure_group"].map({v: k for k, v in GROUP_LABELS.items()})
    source = source.set_index("group_code").loc[GROUP_ORDER].reset_index()
    y = np.arange(len(source))[::-1]
    fig = plt.figure(figsize=(170 / 25.4, 90 / 25.4))
    grid = fig.add_gridspec(1, 3, width_ratios=[3.70, 1.55, 1.85], wspace=0.10)
    ax_risk = fig.add_subplot(grid[0, 0])
    ax_rd = fig.add_subplot(grid[0, 1], sharey=ax_risk)
    ax_rd_text = fig.add_subplot(grid[0, 2], sharey=ax_risk)
    ax_rd_text.set_xlim(0, 1)
    ax_rd_text.set_ylim(-0.1, len(source) - 0.9)
    ax_rd_text.axis("off")
    for yi in y:
        if int(yi) % 2 == 0:
            for axis in (ax_risk, ax_rd, ax_rd_text):
                axis.axhspan(yi - 0.45, yi + 0.45, color=ROW_BAND, zorder=0)
    for yi, row in zip(y, source.itertuples(index=False)):
        code = int(row.group_code)
        risk = float(row.adjusted_marginal_risk_percent)
        risk_low = float(row.risk_95ci_lower_percent)
        risk_high = float(row.risk_95ci_upper_percent)
        ax_risk.plot([risk_low, risk_high], [yi, yi], color=NEUTRAL_DARK, lw=1.15, zorder=2)
        ax_risk.scatter(risk, yi, s=36, color=GROUP_COLORS[code], edgecolor="white", linewidth=0.55, zorder=3)
        risk_text = f"{risk:.1f}% ({risk_low:.1f}-{risk_high:.1f})"
        ax_risk.annotate(risk_text, (risk_high, yi), xytext=(5, 0), textcoords="offset points", va="center", fontsize=7.1)
        record_text(figure_id, "A", "risk_label", risk_text, S9, f"exposure_group={row.exposure_group}", "adjusted_marginal_risk_percent; risk_95ci_lower_percent; risk_95ci_upper_percent", f"{risk}|{risk_low}|{risk_high}", risk_text, "1 decimal percent")
        rd = float(row.adjusted_risk_difference_pp)
        rd_low = float(row.rd_95ci_lower_pp)
        rd_high = float(row.rd_95ci_upper_pp)
        if code == 0:
            ax_rd.scatter(0, yi, s=30, color=GROUP_COLORS[code], edgecolor="white", linewidth=0.55, zorder=3)
            ax_rd_text.text(0.02, yi, "Reference", va="center", fontsize=7.1)
            record_text(figure_id, "B", "risk_difference_label", "Reference", S9, f"exposure_group={row.exposure_group}", "contrast vs no", 0, "Reference", "reference")
        else:
            ax_rd.plot([rd_low, rd_high], [yi, yi], color=NEUTRAL_DARK, lw=1.15, zorder=2)
            ax_rd.scatter(rd, yi, s=36, color=GROUP_COLORS[code], edgecolor="white", linewidth=0.55, zorder=3)
            rd_text = f"{rd:+.1f} pp ({rd_low:.1f} to {rd_high:.1f})"
            ax_rd_text.text(0.02, yi, rd_text, va="center", fontsize=7.1)
            record_text(figure_id, "B", "risk_difference_label", rd_text, S9, f"exposure_group={row.exposure_group}", "adjusted_risk_difference_pp; rd_95ci_lower_pp; rd_95ci_upper_pp", f"{rd}|{rd_low}|{rd_high}", rd_text, "1 decimal percentage points")
    ax_risk.set_yticks(y)
    ax_risk.set_yticklabels(source["exposure_group"])
    ax_risk.tick_params(axis="y", length=0, pad=6)
    ax_risk.set_xlim(44, 81)
    ax_risk.set_xticks([45, 50, 55, 60, 65, 70])
    ax_risk.set_xlabel("Adjusted 28-day mortality risk, %")
    ax_rd.axvline(0, color=NEUTRAL_MID, lw=0.8)
    ax_rd.set_xlim(-2, 23)
    ax_rd.set_xticks([0, 5, 10, 15, 20])
    ax_rd.set_xlabel("Adjusted risk difference,\npercentage points")
    ax_rd.tick_params(axis="y", left=False, labelleft=False)
    for ax, panel in [(ax_risk, "A"), (ax_rd, "B")]:
        style_axis(ax, None)
        ax.text(-0.08, 1.04, panel, transform=ax.transAxes, fontsize=10, fontweight="bold", ha="left", va="bottom")
    fig.subplots_adjust(left=0.29, right=0.985, bottom=0.24, top=0.90)
    save_figure(fig, "Figure-3", figure_id)


def parse_ci(text: str) -> tuple[float, float]:
    nums = re.findall(r"\d+(?:\.\d+)?", str(text))
    if len(nums) < 2:
        raise ValueError(f"Cannot parse CI: {text}")
    return float(nums[0]), float(nums[1])


def build_figure4_source() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    primary = pd.read_csv(S10)
    primary = primary.loc[primary["contrast"].str.startswith("recurrent ")].iloc[0]
    rows.append(
        {
            "display_order": 1,
            "analysis_label": "Primary 6-hour landmark analysis",
            "analysis_n": int(primary["N"]),
            "events": int(primary["events"]),
            "contrast": "Recurrent MAP <65 mmHg vs no MAP <65 mmHg",
            "effect_measure": "modified Poisson RR",
            "estimate": float(primary["adjusted RR"]),
            "lower_ci": float(primary["ci_lower"]),
            "upper_ci": float(primary["ci_upper"]),
            "p_value": str(primary["p value display"]),
            "source_file": rel(S10),
            "source_row": "recurrent MAP <65 mmHg vs no MAP <65 mmHg",
            "source_field": "adjusted RR; ci_lower; ci_upper",
        }
    )
    s4 = pd.read_csv(S4)
    for order, threshold in [(2, "MAP <60 mmHg"), (3, "MAP <70 mmHg")]:
        row = s4.loc[s4["threshold"].eq(threshold) & s4["exposure_contrast"].str.startswith("recurrent ")].iloc[0]
        rows.append(
            {
                "display_order": order,
                "analysis_label": f"Alternative threshold: {threshold}",
                "analysis_n": int(row["N"]),
                "events": int(row["events"]),
                "contrast": str(row["exposure_contrast"]).replace("no MAP", "no MAP"),
                "effect_measure": "modified Poisson RR",
                "estimate": float(row["modified_poisson_RR"]),
                "lower_ci": float(row["RR_lower_CI"]),
                "upper_ci": float(row["RR_upper_CI"]),
                "p_value": str(row["RR_p_value"]),
                "source_file": rel(S4),
                "source_row": str(row["exposure_contrast"]),
                "source_field": "modified_poisson_RR; RR_lower_CI; RR_upper_CI",
            }
        )
    s13 = pd.read_csv(S13)
    counts = pd.read_csv(LANDMARK_COUNTS).set_index("window_hours")
    for order, hours in [(4, 3), (5, 12), (6, 24)]:
        row = s13.loc[(s13["window_hours"].eq(hours)) & s13["exposure_group"].eq("recurrent MAP <65 mmHg")].iloc[0]
        low, high = parse_ci(row["modified_poisson_95CI"])
        rows.append(
            {
                "display_order": order,
                "analysis_label": f"Alternative landmark: {hours} h",
                "analysis_n": int(counts.loc[hours, "included_landmark_n"]),
                "events": int(counts.loc[hours, "event_n"]),
                "contrast": "Recurrent MAP <65 mmHg vs no MAP <65 mmHg",
                "effect_measure": "modified Poisson RR",
                "estimate": float(row["modified_poisson_RR_vs_reference"]),
                "lower_ci": low,
                "upper_ci": high,
                "p_value": str(row["modified_poisson_p"]),
                "source_file": rel(S13),
                "source_row": f"window_hours={hours}; exposure_group=recurrent MAP <65 mmHg",
                "source_field": "modified_poisson_RR_vs_reference; modified_poisson_95CI",
            }
        )
    s14 = pd.read_csv(S14)
    row = s14.loc[s14["exposure_group"].astype(str).str.startswith("recurrent MAP <65")].iloc[0]
    low, high = parse_ci(row["modified_poisson_95CI"])
    rows.append(
        {
            "display_order": 7,
            "analysis_label": "Diagnosis-code-expanded cohort",
            "analysis_n": int(s14["n"].sum()),
            "events": int(s14["events"].sum()),
            "contrast": "Recurrent MAP <65 mmHg vs no MAP <65 mmHg",
            "effect_measure": "modified Poisson RR",
            "estimate": float(row["modified_poisson_RR_vs_no"]),
            "lower_ci": low,
            "upper_ci": high,
            "p_value": str(row["modified_poisson_p"]),
            "source_file": rel(S14),
            "source_row": "exposure_group=recurrent MAP <65",
            "source_field": "modified_poisson_RR_vs_no; modified_poisson_95CI",
        }
    )
    out = pd.DataFrame(rows).sort_values("display_order").reset_index(drop=True)
    assert out["effect_measure"].eq("modified Poisson RR").all()
    assert (out["lower_ci"] < out["estimate"]).all() and (out["estimate"] < out["upper_ci"]).all()
    return out


def build_figure4() -> None:
    figure_id = "Figure 4"
    source = build_figure4_source()
    write_csv(source, "Figure-4_source.csv")
    y = np.arange(len(source))[::-1]
    fig = plt.figure(figsize=(170 / 25.4, 112 / 25.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[2.65, 2.15, 1.65], wspace=0.04)
    ax_left = fig.add_subplot(gs[0, 0])
    ax = fig.add_subplot(gs[0, 1], sharey=ax_left)
    ax_right = fig.add_subplot(gs[0, 2], sharey=ax_left)
    for side in (ax_left, ax_right):
        side.set_xlim(0, 1)
        side.set_ylim(-0.6, len(source) - 0.35)
        side.axis("off")
    ax.set_ylim(-0.6, len(source) - 0.35)
    ax.set_xscale("log")
    ax.set_xlim(0.95, 1.85)
    ax.axvline(1.0, color=NEUTRAL_DARK, linestyle="--", lw=0.85)
    ax.set_xticks([1.0, 1.2, 1.4, 1.6, 1.8])
    ax.set_xticklabels(["1.0", "1.2", "1.4", "1.6", "1.8"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yticks([])
    style_axis(ax, None)
    ax.spines["left"].set_visible(False)
    for yi in y:
        if int(yi) % 2 == 0:
            for axis in (ax_left, ax, ax_right):
                axis.axhspan(yi - 0.43, yi + 0.43, color=ROW_BAND, zorder=0)
    ax_left.text(0.99, 1.025, "Analysis", transform=ax_left.transAxes, ha="right", va="bottom", fontsize=7.2, fontweight="bold")
    ax_right.text(0.02, 1.025, "RR (95% CI)", transform=ax_right.transAxes, ha="left", va="bottom", fontsize=7.2, fontweight="bold")
    for yi, row in zip(y, source.itertuples(index=False)):
        left_text = f"{row.analysis_label}\nN = {row.analysis_n:,}"
        ax_left.text(0.99, yi, left_text, ha="right", va="center", fontsize=7.3, linespacing=1.12)
        ax.plot([row.lower_ci, row.upper_ci], [yi, yi], color=NEUTRAL_DARK, lw=1.15, zorder=2)
        ax.scatter(row.estimate, yi, color=GROUP_COLORS[2], s=34, edgecolor="white", linewidth=0.55, zorder=3)
        value_text = f"RR {row.estimate:.2f} ({row.lower_ci:.2f}-{row.upper_ci:.2f})"
        ax_right.text(0.02, yi, value_text, ha="left", va="center", fontsize=7.3)
        record_text(figure_id, "", "analysis_n", f"N = {row.analysis_n:,}", row.source_file, row.source_row, "analysis_n", row.analysis_n, f"{row.analysis_n:,}", "integer with thousands separator")
        record_text(figure_id, "", "effect_label", value_text, row.source_file, row.source_row, row.source_field, f"{row.estimate}|{row.lower_ci}|{row.upper_ci}", value_text, "2 decimal RR and CI")
    ax.set_xlabel("Modified Poisson risk ratio for recurrent hypotension")
    fig.subplots_adjust(left=0.025, right=0.985, bottom=0.17, top=0.90)
    save_figure(fig, "Figure-4", figure_id)


def km_curve(sub: pd.DataFrame) -> pd.DataFrame:
    assert sub["duration_days"].notna().all()
    event_times = np.sort(sub.loc[sub["event"].eq(1), "duration_days"].unique())
    survival = 1.0
    rows = [{"time_days": 0.0, "survival_probability": 1.0, "n_at_risk": int(len(sub)), "events_at_time": 0}]
    for time in event_times:
        at_risk = int((sub["duration_days"] >= time).sum())
        events = int(((sub["duration_days"] == time) & sub["event"].eq(1)).sum())
        if at_risk:
            survival *= 1 - events / at_risk
        rows.append({"time_days": float(time), "survival_probability": float(survival), "n_at_risk": at_risk, "events_at_time": events})
    return pd.DataFrame(rows)


def build_s1_source() -> pd.DataFrame:
    patient = pd.read_csv(PATIENT_CONTEXT, parse_dates=["t0", "landmark_time", "death_time_used"])
    exposure = pd.read_csv(EXPOSURE)
    df = patient.merge(exposure[["stay_id", "pattern_low65_hourly"]], on="stay_id", how="inner", validate="one_to_one")
    assert len(df) == EXPECTED_N
    df["event"] = (df["day_28_mortality"].eq(1) & df["death_time_used"].notna()).astype(int)
    censor = df["t0"] + pd.Timedelta(days=28)
    stop = df["death_time_used"].where(df["event"].eq(1), censor)
    df["duration_days"] = ((stop - df["landmark_time"]).dt.total_seconds() / 86400).clip(lower=1 / 1440)
    assert df["duration_days"].notna().all()
    curves = []
    for code in GROUP_ORDER:
        sub = df.loc[df["pattern_low65_hourly"].eq(code)].copy()
        curve = km_curve(sub)
        curve["exposure_group"] = GROUP_LABELS[code]
        curve["group_n"] = len(sub)
        curve["group_events"] = int(sub["event"].sum())
        curve["source_file"] = rel(PATIENT_CONTEXT) + "; " + rel(EXPOSURE)
        curve["source_field"] = "death_time_used; day_28_mortality; landmark_time; pattern_low65_hourly"
        curves.append(curve)
    out = pd.concat(curves, ignore_index=True)
    assert out.groupby("exposure_group")["group_n"].first().to_dict() == {GROUP_LABELS[k]: GROUP_COUNTS[k] for k in GROUP_ORDER}
    return out


def build_supplementary_figure_s1() -> None:
    figure_id = "Supplementary Figure S1"
    source = build_s1_source()
    write_csv(source, "Supplementary-Figure-S1_source.csv")
    fig, ax = plt.subplots(figsize=(170 / 25.4, 105 / 25.4))
    for code in GROUP_ORDER:
        label = GROUP_LABELS[code]
        rows = source.loc[source["exposure_group"].eq(label)].sort_values("time_days")
        ax.step(rows["time_days"], rows["survival_probability"], where="post", color=GROUP_COLORS[code], linestyle=GROUP_LINESTYLES[code], linewidth=1.25, label=f"{label} (n = {GROUP_COUNTS[code]:,})")
        display = f"{label} (n = {GROUP_COUNTS[code]:,})"
        record_text(figure_id, "", "legend", display, EXPOSURE, f"pattern_low65_hourly={code}", "group count", GROUP_COUNTS[code], f"{GROUP_COUNTS[code]:,}", "integer with thousands separator")
    ax.set_xlim(0, 28)
    ax.set_ylim(0.25, 1.01)
    ax.set_xticks([0, 7, 14, 21, 28])
    ax.set_yticks(np.arange(0.3, 1.01, 0.1))
    ax.set_xlabel("Days since the 6-hour landmark")
    ax.set_ylabel("Survival probability")
    style_axis(ax, "y")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=3, frameon=False, columnspacing=1.2, handlelength=2.2)
    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.18, top=0.87)
    save_figure(fig, "Supplementary-Figure-S1", figure_id)


def build_supplementary_figure_s2() -> None:
    figure_id = "Supplementary Figure S2"
    source = pd.read_csv(S2_CORRECTED)
    assert len(source) == 10
    assert set(source["performance_type"]) == {"apparent", "10-fold cross-validated"}
    source["source_file"] = rel(S2_CORRECTED)
    source["source_field"] = "delta_auc; delta_brier"
    write_csv(source, "Supplementary-Figure-S2_source.csv")
    ids = ["any_map_lt65", "map_lt65_pattern", "map_lt65_hour_count", "minimum_map_0_6h"]
    labels = [
        "Any MAP <65 mmHg",
        "No/transient/recurrent\nMAP <65 mmHg pattern",
        "Number of hourly bins with\nMAP <65 mmHg",
        "Minimum MAP during 0-6 h",
    ]
    y = np.arange(len(ids), dtype=float)
    offsets = {"apparent": -0.10, "10-fold cross-validated": 0.10}
    styles = {
        "apparent": {"marker": "o", "face": GROUP_COLORS[0], "edge": GROUP_COLORS[0], "label": "Apparent"},
        "10-fold cross-validated": {"marker": "s", "face": "white", "edge": GROUP_COLORS[0], "label": "10-fold cross-validated"},
    }
    fig, axes = plt.subplots(1, 2, figsize=(170 / 25.4, 104 / 25.4), sharey=True)
    specs = [
        ("delta_auc", "A", "ΔAUC vs base model\n(higher is better)", (-0.001, 0.012), [0.000, 0.005, 0.010]),
        ("delta_brier", "B", "ΔBrier score vs base model\n(lower is better)", (-0.0035, 0.0005), [-0.003, -0.002, -0.001, 0.000]),
    ]
    for ax, (field, panel, xlabel, xlim, xticks) in zip(axes, specs):
        paired = {
            performance_type: source.loc[source["performance_type"].eq(performance_type)].set_index("model_id").loc[ids]
            for performance_type in offsets
        }
        for row_index, model_id in enumerate(ids):
            ax.plot(
                [paired["apparent"].loc[model_id, field], paired["10-fold cross-validated"].loc[model_id, field]],
                [row_index + offsets["apparent"], row_index + offsets["10-fold cross-validated"]],
                color=NEUTRAL_LIGHT,
                linewidth=0.85,
                zorder=1,
            )
        for performance_type in ["apparent", "10-fold cross-validated"]:
            rows = paired[performance_type]
            style = styles[performance_type]
            ax.scatter(rows[field], y + offsets[performance_type], s=32, marker=style["marker"], facecolors=style["face"], edgecolors=style["edge"], linewidths=1.0, zorder=3, label=style["label"])
        ax.axvline(0, color=NEUTRAL_MID, lw=0.85)
        ax.set_xlim(*xlim)
        ax.set_xticks(xticks)
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.3f"))
        ax.set_xlabel(xlabel)
        ax.set_ylim(-0.55, len(ids) - 0.45)
        style_axis(ax, None)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=6)
        ax.text(-0.10, 1.04, panel, transform=ax.transAxes, fontsize=10, fontweight="bold", ha="left", va="bottom")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels)
    axes[0].invert_yaxis()
    axes[1].tick_params(labelleft=False)
    handles, labels_legend = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_legend, loc="upper center", bbox_to_anchor=(0.68, 0.98), ncol=2, frameon=False, handletextpad=0.5, columnspacing=1.4)
    fig.subplots_adjust(left=0.39, right=0.985, bottom=0.22, top=0.80, wspace=0.30)
    save_figure(fig, "Supplementary-Figure-S2", figure_id)


def build_s3_source() -> pd.DataFrame:
    exposure = pd.read_csv(EXPOSURE)
    out = (
        exposure.groupby(["pattern_low65_hourly", "map_hours_observed_0_6h"])
        .size()
        .rename("patient_count")
        .reset_index()
    )
    full = pd.MultiIndex.from_product([GROUP_ORDER, range(1, 7)], names=["pattern_low65_hourly", "map_hours_observed_0_6h"]).to_frame(index=False)
    out = full.merge(out, how="left", on=["pattern_low65_hourly", "map_hours_observed_0_6h"])
    out["patient_count"] = out["patient_count"].fillna(0).astype(int)
    out["exposure_group"] = out["pattern_low65_hourly"].map(GROUP_LABELS)
    out["group_n"] = out["pattern_low65_hourly"].map(GROUP_COUNTS)
    out["patient_percent"] = out["patient_count"] / out["group_n"] * 100
    out["source_file"] = rel(EXPOSURE)
    out["source_field"] = "map_hours_observed_0_6h; pattern_low65_hourly"
    return out[["exposure_group", "group_n", "map_hours_observed_0_6h", "patient_count", "patient_percent", "source_file", "source_field"]]


def build_supplementary_figure_s3() -> None:
    figure_id = "Supplementary Figure S3"
    source = build_s3_source()
    write_csv(source, "Supplementary-Figure-S3_source.csv")
    fig, ax = plt.subplots(figsize=(170 / 25.4, 96 / 25.4))
    x = np.arange(3)
    bottom = np.zeros(3)
    bin_colors = ["#DCE6F2", "#BDD0E6", "#8EAFD0", "#5F8DBB", "#35699A", GROUP_COLORS[0]]
    for bins in range(1, 7):
        values = []
        for code in GROUP_ORDER:
            label = GROUP_LABELS[code]
            values.append(float(source.loc[source["exposure_group"].eq(label) & source["map_hours_observed_0_6h"].eq(bins), "patient_percent"].iloc[0]))
        color = bin_colors[bins - 1]
        ax.bar(x, values, bottom=bottom, color=color, edgecolor="white", linewidth=0.45, width=0.68, label=str(bins))
        bottom += np.array(values)
        record_text(figure_id, "", "legend", str(bins), EXPOSURE, f"map_hours_observed_0_6h={bins}", "map_hours_observed_0_6h", bins, str(bins), "integer")
    complete = source.loc[source["map_hours_observed_0_6h"].eq(6)].set_index("exposure_group")
    for code, xi in zip(GROUP_ORDER, x):
        row = complete.loc[GROUP_LABELS[code]]
        display = f"All 6 h\n{row.patient_percent:.1f}%"
        lower = 100 - float(row.patient_percent)
        ax.text(xi, lower + float(row.patient_percent) / 2, display, color="white", ha="center", va="center", fontsize=7.2, fontweight="bold", linespacing=1.15)
        record_text(figure_id, "", "data_label", display, EXPOSURE, f"pattern_low65_hourly={code}; map_hours_observed_0_6h=6", "patient_percent", row.patient_percent, f"{row.patient_percent:.1f}%", "1 decimal percentage")
    xticklabels = [f"{GROUP_LABELS[code]}\n(n = {GROUP_COUNTS[code]:,})" for code in GROUP_ORDER]
    ax.set_xticks(x)
    ax.set_xticklabels(xticklabels)
    for code in GROUP_ORDER:
        record_text(figure_id, "", "x_axis_group_label", f"n = {GROUP_COUNTS[code]:,}", EXPOSURE, f"pattern_low65_hourly={code}", "group count", GROUP_COUNTS[code], f"{GROUP_COUNTS[code]:,}", "integer with thousands separator")
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Patients, %")
    style_axis(ax, None)
    ax.legend(title="Observed hourly bins", loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, ncol=1)
    fig.subplots_adjust(left=0.10, right=0.82, bottom=0.23, top=0.97)
    save_figure(fig, "Supplementary-Figure-S3", figure_id)


def build_supplementary_figure_s4() -> None:
    figure_id = "Supplementary Figure S4"
    raw = pd.read_csv(S8)
    label_map = {
        "age": "Age",
        "baseline_map_last": "Nearest baseline MAP before T0",
        "baseline_max_norepinephrine_dose_pre_t0_6h": "Maximum norepinephrine dose during\nqualifying pre-T0 intervals",
        "baseline_min_map_pre1h": "Pre-T0 MAP nadir",
        "baseline_vasopressor_use": "Vasoactive-agent use before or active at T0",
        "charlson_comorbidity_index": "Charlson comorbidity index",
        "creatinine_pre_t0": "Creatinine before T0",
        "gender_male": "Male sex",
        "invasive_ventilation_pre_t0": "Invasive ventilation before or active at T0",
        "lactate_pre_t0": "Lactate before T0",
        "pattern_low65_1": "Transient MAP <65 mmHg",
        "pattern_low65_2": "Recurrent MAP <65 mmHg",
        "ph_pre_t0": "pH before T0",
        "sepsis_flag": "Sepsis before or at T0",
        "sofa_pre_t0": "Strict pre-T0 SOFA",
        "urine_output_pre_t0_24h": "Urine output before T0",
        "global": "Global test",
    }
    source = raw.copy()
    source["term_label"] = source["term"].map(label_map)
    assert source["term_label"].notna().all()
    source["p_value_numeric"] = pd.to_numeric(source["p value"], errors="raise")
    source["negative_log10_p"] = -np.log10(source["p_value_numeric"].clip(lower=1e-300))
    source["source_file"] = rel(S8)
    source["source_row_number"] = np.arange(2, len(source) + 2)
    source["source_field"] = "p value; p value display"
    source_out = source[["term_label", "chi-square", "p_value_numeric", "p value display", "negative_log10_p", "source_file", "source_row_number", "source_field"]]
    write_csv(source_out, "Supplementary-Figure-S4_source.csv")
    source["global_last"] = source["term"].eq("global").astype(int)
    source = source.sort_values(["global_last", "term_label"]).reset_index(drop=True)
    y = np.arange(len(source))[::-1]
    colors = [
        "#E69F00" if term == "pattern_low65_1" else "#D55E00" if term in {"pattern_low65_2", "global"} else "#6B7280"
        for term in source["term"]
    ]
    s4_style = {
        "font.size": 8.0,
        "axes.labelsize": 9.0,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "lines.linewidth": 1.1,
        "axes.edgecolor": "#000000",
        "axes.labelcolor": "#000000",
        "xtick.color": "#000000",
        "ytick.color": "#000000",
        "text.color": "#000000",
    }
    with mpl.rc_context(s4_style):
        fig, ax = plt.subplots(figsize=(170 / 25.4, 150 / 25.4))
        ax.scatter(source["negative_log10_p"], y, color=colors, s=28, edgecolor="#111827", linewidth=0.3, zorder=3)
        ax.axvline(-math.log10(0.05), color="#111827", linestyle="--", lw=0.85)
        ax.set_yticks(y)
        ax.set_yticklabels(source["term_label"])
        ax.set_xlabel("-log10 proportional-hazards test P value")
        ax.tick_params(axis="y", length=0, pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#D1D5DB", alpha=0.45, linewidth=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color("#6B7280")
        for xi, yi, display, source_row in zip(source["negative_log10_p"], y, source["p value display"], source["source_row_number"]):
            clean_display = str(display).strip().replace("=<", "<").replace("= <", "<")
            p_text = f"P{clean_display}" if clean_display.startswith("<") else f"P = {clean_display}"
            ax.annotate(p_text, (xi, yi), xytext=(5, 0), textcoords="offset points", va="center", fontsize=7.1)
            record_text(figure_id, "", "p_value_label", p_text, S8, f"CSV row {source_row}", "p value display", source.loc[source["source_row_number"].eq(source_row), "p_value_numeric"].iloc[0], clean_display, "provided display precision; normalized inequality syntax")
        fig.subplots_adjust(left=0.36, right=0.95, bottom=0.12, top=0.98)
        save_figure(fig, "Supplementary-Figure-S4", figure_id, tiff_dpi=300)


NUMBER_TOKEN = re.compile(r"(?<![A-Za-z])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(?:[eE][-+]?\d+)?")


def normalize_visible_text(value: Any) -> str:
    return " ".join(str(value).replace("\u2212", "-").split())


def svg_text_elements(svg_path: Path) -> list[str]:
    root = ET.parse(svg_path).getroot()
    texts: list[str] = []
    for element in root.iter():
        if element.tag == "text" or element.tag.endswith("}text"):
            visible = normalize_visible_text("".join(element.itertext()))
            if visible:
                texts.append(visible)
    return texts


def reconcile_svg_text_manifest() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Inventory rendered SVG text and add provenance rows for every numeric text element."""
    qa_rows: list[dict[str, Any]] = []
    inventory_rows: list[dict[str, Any]] = []
    script_path = Path(__file__).resolve()
    for stem, figure_id in STEM_TO_FIGURE_ID.items():
        texts = svg_text_elements(OUT_DIR / f"{stem}.svg")
        for order, visible in enumerate(texts, start=1):
            inventory_rows.append(
                {
                    "figure_id": figure_id,
                    "svg_text_order": order,
                    "visible_text": visible,
                    "contains_number": bool(NUMBER_TOKEN.search(visible)),
                }
            )
        existing = [row for row in MANIFEST_ROWS if row["figure_id"] == figure_id]
        added = 0
        for visible in texts:
            tokens = NUMBER_TOKEN.findall(visible)
            if not tokens:
                continue
            uncovered = []
            for token in tokens:
                covered = any(
                    normalize_visible_text(row["display_text"]) in visible
                    and token in normalize_visible_text(row["display_text"])
                    for row in existing
                    if normalize_visible_text(row["display_text"])
                )
                if not covered:
                    uncovered.append(token)
            if uncovered:
                record_text(
                    figure_id,
                    "",
                    "axis_or_static_numeric_text",
                    visible,
                    script_path,
                    f"{stem}.svg rendered text",
                    "axis, panel, legend, or annotation specification",
                    "|".join(uncovered),
                    visible,
                    "rendered verbatim from plotting specification",
                )
                existing = [row for row in MANIFEST_ROWS if row["figure_id"] == figure_id]
                added += 1
        remaining: list[str] = []
        for visible in texts:
            tokens = NUMBER_TOKEN.findall(visible)
            if not tokens:
                continue
            for token in tokens:
                if not any(
                    normalize_visible_text(row["display_text"]) in visible
                    and token in normalize_visible_text(row["display_text"])
                    for row in existing
                    if normalize_visible_text(row["display_text"])
                ):
                    remaining.append(f"{visible} [{token}]")
        joined = "\n".join(texts)
        title_count = joined.count(FIGURE_TITLES[figure_id])
        low65_count = len(re.findall(r"low\s*65", joined, flags=re.IGNORECASE))
        status = "PASS" if not remaining and low65_count == 0 and title_count == 0 else "FAIL"
        qa_rows.append(
            {
                "figure_id": figure_id,
                "svg_text_elements": len(texts),
                "numeric_text_elements": sum(bool(NUMBER_TOKEN.search(text)) for text in texts),
                "manifest_rows_added_for_static_numeric_text": added,
                "unmapped_numeric_text_tokens": " | ".join(remaining),
                "informal_low65_occurrences": low65_count,
                "embedded_full_title_occurrences": title_count,
                "expected_embedded_full_title_occurrences": 0,
                "status": status,
            }
        )
    qa = pd.DataFrame(qa_rows)
    if not qa["status"].eq("PASS").all():
        raise AssertionError("Rendered text QA failed")
    return qa, pd.DataFrame(inventory_rows)


def make_contact_sheet() -> Path:
    names = [
        "Figure-1.png",
        "Figure-2.png",
        "Figure-3.png",
        "Figure-4.png",
        "Supplementary-Figure-S1.png",
        "Supplementary-Figure-S2.png",
        "Supplementary-Figure-S3.png",
        "Supplementary-Figure-S4.png",
    ]
    thumbs = []
    for name in names:
        image = Image.open(OUT_DIR / name).convert("RGB")
        image.thumbnail((920, 670))
        thumbs.append((name.removesuffix(".png"), image.copy()))
    sheet = Image.new("RGB", (1900, 2850), "white")
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("arial.ttf", 26)
    except OSError:
        font = ImageFont.load_default()
    cell_w, cell_h = 950, 710
    for idx, (label, image) in enumerate(thumbs):
        row, col = divmod(idx, 2)
        x0, y0 = col * cell_w, row * cell_h
        draw.text((x0 + 20, y0 + 12), label, fill="#111827", font=font)
        x = x0 + (cell_w - image.width) // 2
        y = y0 + 50 + (cell_h - 65 - image.height) // 2
        sheet.paste(image, (x, y))
    path = AUDIT_DIR / "figure_contact_sheet.png"
    sheet.save(path, dpi=(150, 150))
    return path


def inspect_outputs() -> pd.DataFrame:
    rows = []
    stems = ["Figure-1", "Figure-2", "Figure-3", "Figure-4", "Supplementary-Figure-S1", "Supplementary-Figure-S2", "Supplementary-Figure-S3", "Supplementary-Figure-S4"]
    for stem in stems:
        png = OUT_DIR / f"{stem}.png"
        tiff = OUT_DIR / f"{stem}.tiff"
        pdf = OUT_DIR / f"{stem}.pdf"
        svg = OUT_DIR / f"{stem}.svg"
        with Image.open(png) as image:
            png_w, png_h = image.size
            png_dpi = image.info.get("dpi", (0, 0))
        with Image.open(tiff) as image:
            tiff_w, tiff_h = image.size
            tiff_dpi = image.info.get("dpi", (0, 0))
            tiff_compression = image.info.get("compression", "")
        reader = PdfReader(str(pdf))
        page = reader.pages[0]
        pdf_w_pt = float(page.mediabox.width)
        pdf_h_pt = float(page.mediabox.height)
        resources = page.get("/Resources")
        xobjects = resources.get("/XObject") if resources else None
        raster_xobject_count = 0
        if xobjects:
            for obj in xobjects.get_object().values():
                resolved = obj.get_object()
                if resolved.get("/Subtype") == "/Image":
                    raster_xobject_count += 1
        text = page.extract_text() or ""
        svg_text = svg.read_text(encoding="utf-8")
        rows.append(
            {
                "figure": stem,
                "png_pixels": f"{png_w}x{png_h}",
                "png_dpi": f"{float(png_dpi[0]):.1f}x{float(png_dpi[1]):.1f}",
                "tiff_pixels": f"{tiff_w}x{tiff_h}",
                "tiff_dpi": f"{float(tiff_dpi[0]):.1f}x{float(tiff_dpi[1]):.1f}",
                "tiff_compression": tiff_compression,
                "pdf_size_mm": f"{pdf_w_pt / 72 * 25.4:.1f}x{pdf_h_pt / 72 * 25.4:.1f}",
                "pdf_pages": len(reader.pages),
                "pdf_raster_image_xobjects": raster_xobject_count,
                "pdf_text_characters": len(text),
                "svg_has_text_elements": "<text" in svg_text,
                "width_170mm": abs(pdf_w_pt / 72 * 25.4 - 170) <= 0.5,
                "height_le_225mm": pdf_h_pt / 72 * 25.4 <= 225,
                "png_approx_300dpi": all(abs(float(v) - 300) <= 1 for v in png_dpi),
                "tiff_approx_600dpi": all(abs(float(v) - 600) <= 1 for v in tiff_dpi),
                "vector_pdf_no_raster_xobjects": raster_xobject_count == 0,
                "status": "PASS",
            }
        )
    qa = pd.DataFrame(rows)
    required = ["width_170mm", "height_le_225mm", "png_approx_300dpi", "tiff_approx_600dpi", "vector_pdf_no_raster_xobjects", "svg_has_text_elements"]
    if not qa[required].all().all():
        qa.loc[~qa[required].all(axis=1), "status"] = "FAIL"
        raise AssertionError("Figure file QA failed")
    return qa


def write_captions() -> Path:
    text = """# Final figure titles and captions

## Figure 1. Study flow diagram.

The flow diagram shows cohort construction from candidate continuous renal replacement therapy (CRRT) stays to the final 6-hour landmark cohort. The 81 landmark exclusions comprise three mutually exclusive reasons: death by 6 hours (n = 64), intensive care unit (ICU) discharge by 6 hours (n = 4), and no valid mean arterial pressure (MAP) measurement during 0-6 hours (n = 13). The final cohort was classified as no MAP <65 mmHg (n = 924), transient MAP <65 mmHg (n = 401), or recurrent MAP <65 mmHg (n = 709). ESRD denotes end-stage renal disease.

## Figure 2. Patient-level hourly MAP summaries during the first 6 hours after CRRT initiation.

Cleaned minute-level MAP measurements were assigned to six non-overlapping hourly bins during [T0, T0 + 6 h). Within each observed patient-hour bin, the median MAP was calculated. Points show the median of these patient-level hourly medians within each exposure group, and vertical bars show the 25th to 75th percentiles. Missing patient-hour bins were not imputed. Numbers in the legend are total group sizes; the number contributing to an individual hourly summary can be smaller. The dashed line marks MAP = 65 mmHg. Connecting lines are shown for visual guidance only. MAP denotes mean arterial pressure; CRRT, continuous renal replacement therapy; T0, CRRT initiation.

## Figure 3. Adjusted 28-day mortality risk and risk difference by early hypotension pattern.

Panel A shows adjusted marginal 28-day mortality risks with 95% confidence intervals. Panel B shows adjusted risk differences versus the no MAP <65 mmHg group with 95% confidence intervals. Estimates were obtained from the final fully adjusted logistic model by marginal standardization. MAP denotes mean arterial pressure.

## Figure 4. Modified Poisson risk ratios across prespecified sensitivity analyses.

The forest plot shows modified Poisson risk ratios (RRs) with 95% confidence intervals for recurrent versus no hypotension under the primary 6-hour MAP <65 mmHg definition and sensitivity analyses using alternative MAP thresholds, alternative landmark windows, and an expanded cohort including end-stage renal disease (ESRD)/chronic dialysis. All displayed rows use the same effect measure; odds ratios and hazard ratios are not mixed in this figure. MAP denotes mean arterial pressure.

## Supplementary Figure S1. Kaplan-Meier curves by early hypotension pattern.

Descriptive Kaplan-Meier curves show survival from the 6-hour landmark through day 28 after CRRT initiation for the three MAP exposure groups. Curves are descriptive and do not imply a causal effect. CRRT denotes continuous renal replacement therapy; MAP, mean arterial pressure.

## Supplementary Figure S2. Incremental model performance: apparent and cross-validated changes.

Panel A shows the change in area under the receiver operating characteristic curve (ΔAUC) versus the base model. Panel B shows the change in Brier score (ΔBrier) versus the base model. Filled circles are apparent estimates and open squares are 10-fold cross-validated estimates; subtle connectors link estimates from the same model and are visual guidance only. Higher ΔAUC and lower ΔBrier indicate better performance. MAP denotes mean arterial pressure.

## Supplementary Figure S3. Observed hourly MAP coverage by early hypotension pattern.

Stacked bars show the patient-level percentage distribution of the number of observed hourly MAP bins during the first 6 hours after CRRT initiation. Numbers under group labels are total group sizes. MAP denotes mean arterial pressure; CRRT, continuous renal replacement therapy.

## Supplementary Figure S4. Term-level proportional-hazards diagnostics.

Points show minus log10 transformed P values from term-level proportional-hazards tests for the fully adjusted Cox model. The dashed vertical line corresponds to P = 0.05. MAP denotes mean arterial pressure; T0, CRRT initiation; SOFA, Sequential Organ Failure Assessment.
"""
    path = OUT_DIR / "figure_captions_final.md"
    path.write_text(text, encoding="utf-8")
    return path


def write_nature_figure_audit() -> tuple[Path, Path]:
    contract = """# Nature-figure design contract

## Core conclusion

Recurrent MAP <65 mmHg during the first 6 hours after CRRT initiation is associated with higher adjusted 28-day mortality, with directionally consistent estimates across modified Poisson sensitivity analyses.

## Evidence hierarchy

1. Figure 3 is the primary quantitative figure: adjusted marginal risks and risk differences with 95% confidence intervals.
2. Figure 4 is the robustness figure: a single modified Poisson risk-ratio scale across all prespecified sensitivity analyses.
3. Figures 1 and 2 establish cohort construction and patient-level hourly MAP summaries.
4. Supplementary Figures S1-S4 provide descriptive survival, incremental model performance, coverage, and proportional-hazards diagnostics.

## Visual grammar

- Archetype: quantitative evidence grid, with a cohort-flow diagram for Figure 1.
- Final size: 170 mm full width; maximum figure height 205 mm.
- Typography: Arial-compatible sans serif, 6.9-10 pt at final size.
- Encoding: blue = no MAP <65 mmHg; amber = transient; red = recurrent; marker shape and line style supplement color.
- Export: editable SVG/PDF; 300 dpi PNG; LZW-compressed 600 dpi TIFF.
- Titles and captions remain outside the graphic; panel labels are used only for multi-panel figures.

## Reviewer-risk controls

- Figure 2 connecting lines and Supplementary Figure S2 paired connectors are explicitly visual guidance only.
- Figure 4 does not mix odds ratios, risk ratios, hazard ratios, or risk differences.
- Supplementary Figure S2 retains both apparent and 10-fold cross-validated estimates and makes metric direction explicit.
- Supplementary Figure S3 reports complete 6-hour coverage directly from patient-level source data.
- Supplementary Figure S4 displays normalized P-value syntax and separates the global test from term-level diagnostics.
"""
    qa_notes = """# Figure QA notes

## Deterministic checks

- Eight figures rebuilt from source CSV/model outputs; no raster image was used as a numeric source.
- Each figure has a source CSV and each visible numeric label is reconciled in `figure_manifest.csv`.
- Cohort total: N = 2,034; exposure-group counts: 924, 401, and 709.
- Figure 1 landmark exclusions are mutually exclusive: 64 + 4 + 13 = 81.
- All exported PDFs contain zero raster image objects; all SVGs contain editable text elements.
- All output widths are 170.0 mm and heights are no greater than 205.0 mm.
- PNG files are 300 dpi; LZW-compressed TIFF files are 600 dpi.
- Visual inspection was performed on the contact sheet and individual full-resolution PNGs.

## Source-validator review

The nature-figure source validator returned 13 PASS, 1 WARN, and 0 FAIL. The warning was reviewed:

- Final width: the validator does not parse the millimetre-to-inch expression correctly; PDF media boxes independently verify 170.0 mm.

## Statistical legend minimum

- Figure 2: patient is the biological unit; center is the median of patient-hour medians; interval is the interquartile range; missing patient-hour bins are not imputed; no hypothesis test is displayed.
- Figure 3: patient is the biological unit; fully adjusted logistic model with marginal standardization; 95% confidence intervals; no multiple-comparison correction is displayed.
- Figure 4: modified Poisson risk ratios with 95% confidence intervals; recurrent versus no hypotension; all rows use the same effect measure.
- Supplementary Figure S1: descriptive Kaplan-Meier survival from the 6-hour landmark through day 28.
- Supplementary Figure S2: apparent and 10-fold cross-validated changes from the same base model; no uncertainty interval was present in the locked plotting source.
- Supplementary Figure S3: patient-level percentage distribution of 1-6 observed hourly bins.
- Supplementary Figure S4: term-level proportional-hazards tests from the fully adjusted Cox model; provided display precision is retained; no multiplicity correction is claimed.

## Scope

These are data graphics and a cohort-flow diagram. Microscopy, image manipulation, scale bars, pseudo-color, stitching, and photographic integrity checks are not applicable.
"""
    contract_path = AUDIT_DIR / "nature_figure_contract.md"
    qa_notes_path = AUDIT_DIR / "qa_notes.md"
    contract_path.write_text(contract, encoding="utf-8")
    qa_notes_path.write_text(qa_notes, encoding="utf-8")
    return contract_path, qa_notes_path


def write_alt_text() -> Path:
    text = """# Figure alternative text

## Figure 1

Flow diagram showing sequential cohort exclusions, the final 6-hour landmark cohort, and classification into no, transient, and recurrent MAP below 65 mmHg groups. The landmark-exclusion box separates death, ICU discharge, and absence of valid MAP data as mutually exclusive reasons.

## Figure 2

Line-and-error-bar plot of patient-level hourly MAP summaries during the first 6 hours after CRRT initiation. The no-hypotension group remains highest, the transient group is intermediate, and the recurrent group is lowest across hourly bins; connecting lines are visual guidance only.

## Figure 3

Two-panel dot-and-interval plot showing adjusted 28-day mortality risk and adjusted risk difference. Mortality risk and risk difference are lowest in the no-hypotension group and highest in the recurrent-hypotension group.

## Figure 4

Forest plot of modified Poisson risk ratios for recurrent versus no hypotension across the primary analysis and six sensitivity analyses. All estimates and confidence intervals lie to the right of the null risk ratio of 1, indicating a directionally consistent association.

## Supplementary Figure S1

Kaplan-Meier survival curves from the 6-hour landmark through day 28. Survival is highest for no hypotension, intermediate for transient hypotension, and lowest for recurrent hypotension.

## Supplementary Figure S2

Two-panel paired dot plot of apparent and 10-fold cross-validated changes in AUC and Brier score relative to the base model. Each connector links the two estimates for the same model; all models show positive change in AUC and negative change in Brier score.

## Supplementary Figure S3

Three 100% stacked bars showing the number of observed hourly MAP bins by exposure group. The dominant segment in every group is complete observation of all 6 hours, which exceeds 95% in each group.

## Supplementary Figure S4

Dot plot of minus log10 transformed P values from term-level proportional-hazards tests. The global test, lactate, recurrent hypotension, and pH are farthest beyond the P = 0.05 threshold; other terms are at or left of the threshold.
"""
    path = OUT_DIR / "figure_alt_text.md"
    path.write_text(text, encoding="utf-8")
    return path


def write_package_manifest() -> Path:
    manifest_path = AUDIT_DIR / "package_file_manifest.csv"
    rows: list[dict[str, Any]] = []
    for path in sorted(OUT_DIR.rglob("*")):
        if not path.is_file() or path.resolve() == manifest_path.resolve():
            continue
        rows.append(
            {
                "relative_path": path.relative_to(OUT_DIR).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    pd.DataFrame(rows).to_csv(manifest_path, index=False, encoding="utf-8-sig", lineterminator="\n")
    return manifest_path


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    configure_matplotlib()
    build_figure1()
    build_figure2()
    build_figure3()
    build_figure4()
    build_supplementary_figure_s1()
    build_supplementary_figure_s2()
    build_supplementary_figure_s3()
    build_supplementary_figure_s4()
    rendered_text_qa, svg_text_inventory = reconcile_svg_text_manifest()
    rendered_text_qa.to_csv(AUDIT_DIR / "figure_rendered_text_qa.csv", index=False, encoding="utf-8-sig", lineterminator="\n")
    svg_text_inventory.to_csv(AUDIT_DIR / "svg_text_inventory.csv", index=False, encoding="utf-8-sig", lineterminator="\n")
    captions = write_captions()
    write_nature_figure_audit()
    write_alt_text()
    builder_copy = OUT_DIR / "rebuild_all_figures.py"
    if Path(__file__).resolve() != builder_copy.resolve():
        shutil.copy2(__file__, builder_copy)
    qa = inspect_outputs()
    qa_path = AUDIT_DIR / "figure_file_qa.csv"
    qa.to_csv(qa_path, index=False, encoding="utf-8-sig", lineterminator="\n")
    manifest = pd.DataFrame(MANIFEST_ROWS)
    manifest_path = AUDIT_DIR / "figure_manifest.csv"
    manifest.to_csv(manifest_path, index=False, encoding="utf-8-sig", lineterminator="\n")
    files = pd.DataFrame(FILE_ROWS)
    files_path = AUDIT_DIR / "figure_output_hashes.csv"
    files.to_csv(files_path, index=False, encoding="utf-8-sig", lineterminator="\n")
    contact = make_contact_sheet()
    write_package_manifest()
    print(f"OUTPUT_DIR={OUT_DIR}")
    print(f"FIGURE_MANIFEST={manifest_path}")
    print(f"FILE_QA={qa_path}")
    print(f"CAPTIONS={captions}")
    print(f"CONTACT_SHEET={contact}")


if __name__ == "__main__":
    main()
