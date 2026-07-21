from __future__ import annotations

import csv
import hashlib
import os
import re
from pathlib import Path
from typing import Iterable

from docx import Document
from pypdf import PdfReader


RUN_STATEMENT = (
    "Task11 corrected one Task8 transcription/scope error. "
    "No statistical model or analytic cohort was rerun."
)

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
REV = ROOT / "revision_bmc_nephrology"
TASK5B = REV / "task5B_strict_preT0_SOFA_20260709_2053"
TASK6 = REV / "task6_final_strict_SOFA_refresh_20260709_2113"
TASK7 = REV / "task7_strict_SOFA_remaining_refresh_20260709_2125"
TASK8 = REV / "task8_final_results_lockfile_20260709_2143"
TASK9 = REV / "task9_audit_existing_S1_S3_20260709_2155"
TASK10 = REV / "task10_figure_refresh_strict_SOFA_20260709_2212"
TASK12 = REV / "task12_lactate_subgroup_correction_20260716_164644"

for required in (TASK5B, TASK6, TASK7, TASK8, TASK9, TASK10, TASK12):
    if not required.is_dir():
        raise FileNotFoundError(required)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def relative(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="raise")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def snapshot(paths: Iterable[Path]) -> dict[str, str]:
    result: dict[str, str] = {}
    for path in sorted(set(p.resolve() for p in paths), key=lambda x: str(x).lower()):
        if path.is_file():
            result[relative(path)] = sha256(path)
    return result


def files_under(path: Path) -> list[Path]:
    return [p for p in path.rglob("*") if p.is_file()]


def inventory_hash(mapping: dict[str, str]) -> str:
    h = hashlib.sha256()
    for key, value in sorted(mapping.items()):
        h.update(f"{key}\t{value}\n".encode("utf-8"))
    return h.hexdigest()


def discover_current_revision_dir() -> Path:
    candidates: list[Path] = []
    for directory in ROOT.iterdir():
        if not directory.is_dir():
            continue
        if (
            (directory / "01-manuscript.docx").is_file()
            and (directory / "AM.docx").is_file()
            and (directory / "Comments to the author.docx").is_file()
        ):
            candidates.append(directory)
    if len(candidates) != 1:
        raise RuntimeError(f"Expected one current major-revision directory, found: {candidates}")
    return candidates[0]


CURRENT_DIR = discover_current_revision_dir()
CURRENT_MANUSCRIPT = CURRENT_DIR / "01-manuscript.docx"
COMMENTS_DOCX = CURRENT_DIR / "Comments to the author.docx"
AM_DOCX = CURRENT_DIR / "AM.docx"
AUTHOR_CONFIRMED_MANUSCRIPT = ROOT / "2026.7.15.BMC大修" / "01-manuscript.docx"

CERTIFICATE_DIR = Path(r"E:\科研\mimic--CITI培训证书")
CITI_HUMAN_CERTIFICATE = CERTIFICATE_DIR / "citiCompletionCertificate_14171826_67842357.pdf"
CITI_HUMAN_REPORT = CERTIFICATE_DIR / "citiCompletionReport_14171826_67842357.pdf"
CITI_COI_CERTIFICATE = CERTIFICATE_DIR / "citiCompletionCertificate_14171826_67842358.pdf"
CITI_COI_REPORT = CERTIFICATE_DIR / "citiCompletionReport_14171826_67842358.pdf"

for required in (
    AUTHOR_CONFIRMED_MANUSCRIPT,
    CITI_HUMAN_CERTIFICATE,
    CITI_HUMAN_REPORT,
    CITI_COI_CERTIFICATE,
    CITI_COI_REPORT,
):
    if not required.is_file():
        raise FileNotFoundError(required)

if CURRENT_MANUSCRIPT.resolve() != AUTHOR_CONFIRMED_MANUSCRIPT.resolve():
    raise AssertionError(
        f"Discovered manuscript {CURRENT_MANUSCRIPT} does not match the author-confirmed path "
        f"{AUTHOR_CONFIRMED_MANUSCRIPT}"
    )


def extract_pdf_text(path: Path) -> str:
    return "\n".join((page.extract_text() or "") for page in PdfReader(path).pages)


citi_human_text = extract_pdf_text(CITI_HUMAN_REPORT)
citi_coi_text = extract_pdf_text(CITI_COI_REPORT)
citi_expected_facts = {
    "holder": "Lu Liu",
    "curriculum": "Human Research",
    "course": "Data or Specimens Only Research",
    "stage": "Stage 2 - Refresher Course",
    "record_id": "67842357",
    "completion_date": "06-Feb-2025",
}
for fact, value in citi_expected_facts.items():
    if value not in citi_human_text:
        raise AssertionError(f"CITI Human Research {fact} was not verified in {CITI_HUMAN_REPORT}")
if "CITI Conflicts of Interest" not in citi_coi_text or "67842358" not in citi_coi_text:
    raise AssertionError("The separate CITI conflicts-of-interest record was not identified")

certificate_files = (
    CITI_HUMAN_CERTIFICATE,
    CITI_HUMAN_REPORT,
    CITI_COI_CERTIFICATE,
    CITI_COI_REPORT,
)
certificate_hashes_before = {path.as_posix(): sha256(path) for path in certificate_files}


task_original_dirs: list[Path] = []
for directory in REV.iterdir():
    if not directory.is_dir() or directory == OUT:
        continue
    match = re.match(r"^task(\d+)(?:B)?_", directory.name, flags=re.IGNORECASE)
    if match and 1 <= int(match.group(1)) <= 10:
        task_original_dirs.append(directory)

task_original_before = snapshot(
    path for directory in task_original_dirs for path in files_under(directory)
)
task6_before = snapshot(files_under(TASK6))
task7_before = snapshot(files_under(TASK7))

binary_extensions = {".doc", ".docx", ".pdf", ".png", ".tif", ".tiff"}
binary_before_paths: list[Path] = []
for base, dirs, files in os.walk(ROOT):
    base_path = Path(base)
    dirs[:] = [d for d in dirs if d.lower() != "node_modules" and (base_path / d).resolve() != OUT.resolve()]
    for name in files:
        path = base_path / name
        if path.suffix.lower() in binary_extensions:
            binary_before_paths.append(path)
binary_before = snapshot(binary_before_paths)


# ---------------------------------------------------------------------------
# Step 1: correct the one Task8 lockfile transcription/scope error.
# ---------------------------------------------------------------------------
task6_s7_path = TASK6 / "revised_supp_table_s7_missingness_strict_SOFA.csv"
task6_s7 = read_csv(task6_s7_path)
strict_s7 = [r for r in task6_s7 if "Strict pre-T0 SOFA" in r.get("variable", "")]
if len(strict_s7) != 1:
    raise AssertionError("Task6 S7 strict-SOFA row not uniquely identified")

final_missing_n = int(float(strict_s7[0]["missing_n"]))
final_missing_pct_source = float(strict_s7[0]["missing_pct"])

task5b_audit_path = TASK5B / "task5B_temporal_audit_strict_SOFA.csv"
task5b_audit = read_csv(task5b_audit_path)
strict_5b = [r for r in task5b_audit if r.get("definition") == "strict pre-T0 SOFA"]
if len(strict_5b) != 1 or int(strict_5b[0]["missing_n"]) != final_missing_n:
    raise AssertionError("Task5B and Task6 strict-SOFA missingness disagree")

task7_s12_path = TASK7 / "revised_supp_table_s12_landmark_exclusions_strict_SOFA.csv"
task7_s12 = read_csv(task7_s12_path)
strict_s12 = [r for r in task7_s12 if r.get("Characteristic") == "Strict pre-T0 SOFA score"]
if len(strict_s12) != 1:
    raise AssertionError("Task7 S12 strict-SOFA row not uniquely identified")
pre_landmark_missing_n = int(strict_s12[0]["Missing, n"])

window_counts_path = TASK7 / "revised_task7_landmark_window_counts_strict_SOFA.csv"
window_counts = read_csv(window_counts_path)
six_hour = [r for r in window_counts if float(r["window_hours"]) == 6.0]
if len(six_hour) != 1:
    raise AssertionError("Task7 six-hour count row not uniquely identified")
pre_landmark_n = int(six_hour[0]["pre_landmark_index_cohort_n"])
final_n = int(six_hour[0]["included_landmark_n"])
excluded_n = int(six_hour[0]["excluded_total_n"])
excluded_missing_n = pre_landmark_missing_n - final_missing_n
exact_final_missing_pct = final_missing_n / final_n * 100

assert (final_missing_n, final_n) == (9, 2034)
assert (pre_landmark_missing_n, pre_landmark_n) == (17, 2115)
assert excluded_n == 81
assert excluded_missing_n == 8
assert pre_landmark_missing_n == final_missing_n + excluded_missing_n
assert round(exact_final_missing_pct, 4) == 0.4425
assert round(final_missing_pct_source, 2) == 0.44

task6_s9_path = TASK6 / "revised_supp_table_s9_marginal_risks_strict_SOFA.csv"
task6_s9 = read_csv(task6_s9_path)
cohort_n = sum(int(r["N"]) for r in task6_s9)
events_n = sum(int(r["events"]) for r in task6_s9)
exposure_counts = [int(r["N"]) for r in task6_s9]
assert cohort_n == 2034 and events_n == 1126 and exposure_counts == [924, 401, 709]

original_lock_path = TASK8 / "final_key_results_lockfile.csv"
original_lock = read_csv(original_lock_path)
target_indices = [
    i
    for i, row in enumerate(original_lock)
    if row.get("result_name") == "Missing strict SOFA in final landmark cohort"
]
if len(target_indices) != 1:
    raise AssertionError("Task8 target lock row not unique")
target_index = target_indices[0]
if original_lock[target_index].get("value") != "17 (0.8%)":
    raise AssertionError("Task8 original error does not match expected value")

corrected_lock = [dict(row) for row in original_lock]
corrected_row = corrected_lock[target_index]
corrected_row["value"] = "9 (0.4%)"
corrected_row["source_file"] = relative(task6_s7_path)
corrected_row["source_row_or_note"] = (
    "Strict pre-T0 SOFA score row; missing_n=9; denominator final landmark cohort "
    "N=2034; exact percentage=9/2034=0.4425%"
)
corrected_row["notes"] = (
    f"{RUN_STATEMENT} Scope reconciliation: pre-landmark 17/2115 = "
    "final included 9/2034 + excluded 8/81."
)

corrected_lock_path = OUT / "final_key_results_lockfile_CORRECTED.csv"
lock_fields = list(original_lock[0].keys())
write_csv(corrected_lock_path, lock_fields, corrected_lock)

lock_differences = [
    i for i, (old, new) in enumerate(zip(original_lock, corrected_lock), start=2) if old != new
]
assert lock_differences == [target_index + 2]

original_revision_md_path = TASK8 / "final_revision_numbers_for_manuscript.md"
original_revision_md = original_revision_md_path.read_text(encoding="utf-8-sig")
original_lines = original_revision_md.splitlines()
if not original_lines or not original_lines[0].startswith("# Final Revision Numbers"):
    raise AssertionError("Unexpected Task8 revision-number document header")

correction_notice = [
    original_lines[0],
    "",
    f"> **Task11 correction notice:** {RUN_STATEMENT}",
    "> The corrected scope is: final landmark cohort 9/2034 (exact 0.4425%; display 0.4%); "
    "pre-landmark cohort 17/2115; excluded cohort 8/81; 17 = 9 + 8.",
    "",
]
corrected_revision_lines = correction_notice + original_lines[1:]

strict_section_index = next(
    i for i, line in enumerate(corrected_revision_lines) if line.strip() == "## 8. Strict SOFA definition"
)
insert_at = strict_section_index + 1
while insert_at < len(corrected_revision_lines) and corrected_revision_lines[insert_at].strip() == "":
    insert_at += 1
strict_scope_bullets = [
    "- Strict-SOFA missingness in the final 6-hour landmark cohort: 9/2034 "
    "(exact 0.4425%; manuscript/table display 0.4%). Source: "
    f"{relative(task6_s7_path)}.",
    "- Scope distinction: strict-SOFA missingness in the full pre-landmark cohort was "
    "17/2115; 8 of these missing values occurred among the 81 excluded patients; 17 = 9 + 8. "
    f"Source: {relative(task7_s12_path)} plus the Task6 final-cohort row above.",
]
corrected_revision_lines[insert_at:insert_at] = strict_scope_bullets

corrected_revision_md_path = OUT / "final_revision_numbers_for_manuscript_CORRECTED.md"
corrected_revision_md_path.write_text(
    "\n".join(corrected_revision_lines).rstrip() + "\n", encoding="utf-8"
)

correction_log_path = OUT / "task11_lockfile_correction_log.md"
correction_log = f"""# Task11 Lockfile Correction Log

> {RUN_STATEMENT}

## Scope

- Original Task8 files were read-only and were not overwritten.
- Current manuscript used for the location audit: `{relative(CURRENT_MANUSCRIPT)}`.
- The user-specified `BMC大修/01-manuscript.docx` path was not present at execution time; the unique directory containing `01-manuscript.docx`, `Comments to the author.docx`, and `AM.docx` was `{relative(CURRENT_DIR)}`.

## Corrected record

- Original Task8 row: `Missing strict SOFA in final landmark cohort = 17 (0.8%)`.
- Corrected Task11 row: `Missing strict SOFA in final landmark cohort = 9 (0.4%)`.
- Exact final-cohort calculation: `9 / 2034 * 100 = {exact_final_missing_pct:.10f}%`; four-decimal display `0.4425%`; manuscript/table display `0.4%`.
- Pre-landmark scope: `17/2115`.
- Excluded-patient scope: `8/81`, obtained from `17 - 9`.
- Reconciliation: `17 = 9 + 8`.
- This was a one-row transcription/scope correction. No global replacement of the value `17` was performed.

## Evidence chain

- Final-cohort missingness: `{relative(task6_s7_path)}` and `{relative(task5b_audit_path)}`.
- Pre-landmark missingness: `{relative(task7_s12_path)}`.
- Final cohort, events, and exposure groups: `{relative(task6_s9_path)}`.

## File integrity

- Original Task8 lock SHA-256: `{sha256(original_lock_path)}`.
- Corrected Task11 lock SHA-256: `{sha256(corrected_lock_path)}`.
- Original Task8 revision-number MD SHA-256: `{sha256(original_revision_md_path)}`.
- Corrected Task11 revision-number MD SHA-256: `{sha256(corrected_revision_md_path)}`.
- Only CSV row {target_index + 2} differed between the original and corrected lockfiles.
"""
correction_log_path.write_text(correction_log, encoding="utf-8")


# ---------------------------------------------------------------------------
# Step 2: canonical revision source manifest.
# ---------------------------------------------------------------------------
manifest_rows: list[dict[str, object]] = []


def add_manifest(
    item: str,
    task: str,
    source: Path,
    status: str,
    superseded: str,
    notes: str,
    source_display: str | None = None,
) -> None:
    if not source.is_file():
        raise FileNotFoundError(source)
    manifest_rows.append(
        {
            "manuscript_item": item,
            "formal_source_task": task,
            "source_file": source_display or relative(source),
            "status": status,
            "superseded_source": superseded,
            "notes": notes,
            "sha256": sha256(source),
        }
    )


add_manifest(
    "Final manuscript and reviewer-response numeric citations",
    "Task11",
    corrected_lock_path,
    "CANONICAL",
    "Task8 uncorrected lockfile; all strict-SOFA pre-refresh manuscript numbers",
    RUN_STATEMENT,
)
add_manifest(
    "Ethics and data-use response: CITI Human Research certification facts",
    "Task11 author-supplied certificate evidence",
    CITI_HUMAN_REPORT,
    "CANONICAL ADMINISTRATIVE SOURCE - CITI ONLY",
    "Unverified author recollection; separate conflicts-of-interest Record ID 67842358",
    (
        "Verified holder Lu Liu; Human Research / Data or Specimens Only Research; "
        "Stage 2 - Refresher Course; Record ID 67842357; completion date 06-Feb-2025. "
        "This record does not establish whether the PhysioNet Credentialed Health Data Use Agreement was signed."
    ),
)

for item, filename, superseded in [
    ("Main Table 1", "revised_table1_strict_SOFA.csv", "Current manuscript Table 1 with old SOFA row"),
    ("Main Table 2", "revised_table2_cox_strict_SOFA.csv", "Current manuscript pre-refresh Cox table"),
    (
        "Main Table 3",
        "revised_table3_model_comparison_strict_SOFA.csv",
        "Task4; Task4B; current manuscript Table 3; all pre-strict-SOFA model-performance values",
    ),
]:
    add_manifest(item, "Task6", TASK6 / filename, "CANONICAL", superseded, "Replace the whole table; do not patch individual cells.")

legacy_supp = ROOT / "04_BMC_Nephrology" / "03_supplementary_information" / "02-supplementary-information_BMC_final.docx"
for s_number in (1, 2, 3):
    add_manifest(
        f"Supplementary Table S{s_number}",
        "Task9-confirmed retained existing version",
        legacy_supp,
        "CANONICAL_RETAIN_CONFIRMED",
        "Any other historical S1-S3 copy not selected by Task9",
        f"Use only the S{s_number} section from this DOCX; Task9 found no strict-SOFA-dependent obsolete result in S1-S3.",
    )

supplement_sources = {
    4: ("Task7", TASK7 / "revised_supp_table_s4_alternative_thresholds_strict_SOFA.csv"),
    5: ("Task7", TASK7 / "revised_supp_table_s5_completecase_mice_strict_SOFA.csv"),
    7: ("Task6", TASK6 / "revised_supp_table_s7_missingness_strict_SOFA.csv"),
    8: ("Task6", TASK6 / "revised_supp_table_s8_schoenfeld_strict_SOFA.csv"),
    9: ("Task6", TASK6 / "revised_supp_table_s9_marginal_risks_strict_SOFA.csv"),
    10: ("Task6", TASK6 / "revised_supp_table_s10_modified_poisson_strict_SOFA.csv"),
    11: ("Task6", TASK6 / "revised_supp_table_s11_piecewise_cox_strict_SOFA.csv"),
    12: ("Task7", TASK7 / "revised_supp_table_s12_landmark_exclusions_strict_SOFA.csv"),
    13: ("Task7", TASK7 / "revised_supp_table_s13_alternative_landmark_windows_strict_SOFA.csv"),
    14: ("Task7", TASK7 / "revised_supp_table_s14_esrd_expanded_sensitivity_strict_SOFA.csv"),
    15: ("Task6", TASK6 / "revised_supp_table_s15_model_performance_calibration_strict_SOFA.csv"),
    16: ("Task6", TASK6 / "revised_supp_table_s16_covariate_timing_strict_SOFA.csv"),
}

add_manifest(
    "Supplementary Table S6 - non-lactate rows",
    "Task7",
    TASK7 / "revised_supp_table_s6_subgroup_restriction_strict_SOFA.csv",
    "CANONICAL_NONLACTATE_ROWS_ONLY",
    "Task7 lactate subgroup rows only; any pre-strict-SOFA or legacy S6 result",
    "Task12 supersedes only the four observed-lactate subgroup rows; retain Task7 as the canonical numeric source for every non-lactate S6 row.",
)
task12_lactate_source = TASK12 / "table_s6_lactate_corrected.csv"
add_manifest(
    "Supplementary Table S6 - observed-lactate subgroup rows",
    "Task12",
    task12_lactate_source,
    "CANONICAL_LACTATE_ROWS_ONLY",
    "Task7 lactate subgroup rows only (N=992/events=423 and N=1042/events=703)",
    (
        "Task12 run timestamp 2026-07-16T17:03:58; authority is limited to the four observed-lactate "
        "subgroup rows and the associated global 2-df interaction P=0.480."
    ),
    source_display=str(task12_lactate_source.resolve()),
)
for number, (task, source) in supplement_sources.items():
    add_manifest(
        f"Supplementary Table S{number}",
        task,
        source,
        "CANONICAL",
        f"Any pre-strict-SOFA or legacy S{number} result",
        "Use the corresponding Markdown file only as the formatted rendering guide; numeric source is this CSV.",
    )

add_manifest(
    "Figure 4 source data",
    "Task7",
    TASK7 / "revised_figure4_source_data_strict_SOFA.csv",
    "CANONICAL",
    "All pre-strict-SOFA Figure 4 source data",
    "OR-only sensitivity source used by the Task10 regenerated Figure 4.",
)

task10_figure_manifest_path = TASK10 / "task10_figure_manifest.csv"
task10_figures = read_csv(task10_figure_manifest_path)
for figure in task10_figures:
    png = ROOT / figure["output_png"]
    pdf = ROOT / figure["output_pdf"]
    tiff_candidates = list(png.parent.glob(png.stem + ".tif*"))
    if not pdf.is_file() or len(tiff_candidates) != 1:
        raise AssertionError(f"Incomplete Task10 figure format set for {figure['figure_id']}")
    status = "CANONICAL_RETAIN_CONFIRMED" if figure["status"] == "retained_existing" else "CANONICAL"
    add_manifest(
        figure["figure_id"],
        "Task10",
        png,
        status,
        "Any figure file not selected or confirmed by Task10",
        f"Task10 status={figure['status']}; PDF={relative(pdf)}; TIFF={relative(tiff_candidates[0])}; source={figure['source_data_file']}.",
    )

add_manifest(
    "Superseded model-performance outputs (control row)",
    "Task6",
    TASK6 / "revised_table3_model_comparison_strict_SOFA.csv",
    "SUPERSEDED_DO_NOT_USE",
    "Task4; Task4B; current manuscript values 0.714/0.725; Task4B pre-strict values 0.721/0.731",
    "Control row: only the Task6 source_file is formal; every source named in superseded_source is prohibited for formal use.",
)
add_manifest(
    "Superseded pre-strict-SOFA manuscript numbers (control row)",
    "Task11",
    corrected_lock_path,
    "SUPERSEDED_DO_NOT_USE",
    f"{relative(CURRENT_MANUSCRIPT)} pre-strict values and all earlier lock copies",
    "Control row: use the corrected Task11 lockfile for every final textual numeric citation.",
)

canonical_manifest_path = OUT / "canonical_revision_source_manifest.csv"
manifest_fields = [
    "manuscript_item",
    "formal_source_task",
    "source_file",
    "status",
    "superseded_source",
    "notes",
    "sha256",
]
write_csv(canonical_manifest_path, manifest_fields, manifest_rows)


# ---------------------------------------------------------------------------
# Step 3: current manuscript outdated/pending-content inventory.
# ---------------------------------------------------------------------------
doc = Document(CURRENT_MANUSCRIPT)
paragraphs = [" ".join(p.text.split()) for p in doc.paragraphs]
if len(paragraphs) != 153 or len(doc.tables) != 3:
    raise AssertionError(f"Unexpected manuscript structure: {len(paragraphs)} paragraphs, {len(doc.tables)} tables")


def p1(index_zero_based: int) -> str:
    return f"P{index_zero_based + 1:04d}"


mandatory_checks = {
    14: ["56.1%", "+7.2", "+15.1", "1.31"],
    33: ["start time before T0"],
    49: ["56.1%", "+7.2", "+15.1"],
    50: ["1.31"],
    52: ["p=0.004", "1.82"],
    53: ["53.29", "13.05", "13.92", "11.59"],
    54: ["2.11", "1.27"],
    56: ["0.714", "0.725"],
    137: ["S1–S11"],
}
for index, needles in mandatory_checks.items():
    for needle in needles:
        if needle not in paragraphs[index]:
            raise AssertionError(f"Mandatory manuscript finding missing: {p1(index)} {needle}")

inventory_rows: list[dict[str, object]] = []


def add_inventory(
    section: str,
    location: str,
    inventory_type: str,
    current: str,
    required: str,
    source: str,
    reviewer: str,
    priority: str,
) -> None:
    inventory_rows.append(
        {
            "section": section,
            "paragraph/table/row": location,
            "inventory_type": inventory_type,
            "current_text_or_value": current,
            "final_required_value_or_action": required,
            "formal_source": source,
            "reviewer_comment": reviewer,
            "priority": priority,
        }
    )


t6_rel = relative(TASK6)
t7_rel = relative(TASK7)
t10_rel = relative(TASK10)
corrected_rel = relative(corrected_lock_path)

add_inventory(
    "Abstract - Results",
    p1(14),
    "OLD_NUMERIC_VALUES",
    "Risks 48.9% (46.0-52.3), 56.1% (51.5-60.7), 64.1% (60.3-67.8); RDs +7.2 (+1.4 to +12.3), +15.1 (+9.9 to +20.1); recurrent modified-Poisson RR 1.31 (1.19-1.45).",
    "Replace with risks 48.9% (45.9-52.1), 56.2% (51.7-60.6), 64.1% (60.0-67.8); RDs +7.3 pp (1.7-12.6), +15.2 pp (9.8-20.3); transient RR 1.18 (1.06-1.32), recurrent RR 1.32 (1.19-1.45).",
    corrected_rel,
    "Reviewer 1 Major Comment 5",
    "CRITICAL",
)
add_inventory(
    "Introduction",
    p1(19),
    "POTENTIAL_CLINICAL_UTILITY_OVERSTATEMENT",
    '"This distinction may be clinically useful..."',
    'Prefer "may be prognostically informative" and retain explicit marker/non-actionability qualification.',
    "Reviewer 2 comments; no statistical source required",
    "Reviewer 2 Comments 1-2",
    "MEDIUM",
)
add_inventory(
    "Methods - Outcome and covariates",
    p1(33),
    "OLD_DEFINITION",
    '"SOFA score was the last available ... SOFA_24hours value with start time before T0."',
    "Replace with the last SOFA_24hours record ending on or before T0 (endtime <= T0); retain the latest eligible record.",
    f"{t6_rel}/revised_supp_table_s16_covariate_timing_strict_SOFA.csv",
    "Reviewer 1 Major Comment 5",
    "CRITICAL",
)
add_inventory(
    "Results - Adjusted absolute risk",
    p1(49),
    "OLD_NUMERIC_VALUES",
    "Risks 48.9% (46.0-52.3), 56.1% (51.5-60.7), 64.1% (60.3-67.8); RDs +7.2 and +15.1 pp with old CIs.",
    "Replace with final Task6 S9 risks/CIs and RDs: 48.9% (45.9-52.1), 56.2% (51.7-60.6), 64.1% (60.0-67.8); +7.3 pp (1.7-12.6), +15.2 pp (9.8-20.3).",
    f"{t6_rel}/revised_supp_table_s9_marginal_risks_strict_SOFA.csv",
    "Reviewer 1 Major Comment 5",
    "CRITICAL",
)
add_inventory(
    "Results - Modified Poisson",
    p1(50),
    "OLD_NUMERIC_VALUE",
    "Recurrent RR 1.31 (1.19-1.45; p<0.001).",
    "Replace with recurrent RR 1.32 (1.19-1.45; p<0.001); transient remains 1.18 (1.06-1.32; p=0.003).",
    f"{t6_rel}/revised_supp_table_s10_modified_poisson_strict_SOFA.csv",
    "Reviewer 1 Major Comment 5",
    "CRITICAL",
)
add_inventory(
    "Results - Cox",
    p1(52),
    "OLD_NUMERIC_VALUES",
    "Transient HR 1.27 (1.08-1.50), p=0.004; recurrent HR 1.82 (1.57-2.12).",
    "Replace with transient 1.27 (1.08-1.50), p=0.005; recurrent 1.81 (1.56-2.10), p<0.001.",
    f"{t6_rel}/revised_table2_cox_strict_SOFA.csv",
    "Reviewer 1 Major Comment 5",
    "CRITICAL",
)
add_inventory(
    "Results - PH diagnostic",
    p1(53),
    "OLD_NUMERIC_VALUES",
    "Global chi-square 53.29; recurrent 13.05; lactate 13.92; pH 11.59; transient 0.47, p=0.492.",
    "Replace with global 56.46, p<0.001; recurrent 13.12, p<0.001; lactate 14.84, p<0.001; pH 12.48, p<0.001; transient 0.42, p=0.516.",
    f"{t6_rel}/revised_supp_table_s8_schoenfeld_strict_SOFA.csv",
    "Reviewer 1 Major Comment 5",
    "CRITICAL",
)
add_inventory(
    "Results - Piecewise Cox",
    p1(54),
    "OLD_NUMERIC_VALUES",
    "Recurrent early HR 2.11 (1.75-2.53); late HR 1.27 (0.97-1.66).",
    "Replace with early HR 2.09 (1.74-2.52), p<0.001; late HR 1.26 (0.97-1.65), p=0.089.",
    f"{t6_rel}/revised_supp_table_s11_piecewise_cox_strict_SOFA.csv",
    "Reviewer 1 Major Comment 5",
    "CRITICAL",
)
add_inventory(
    "Results - Model comparison",
    p1(56),
    "OLD_NUMERIC_VALUES",
    "AUCs 0.714, 0.723, 0.725, 0.722, 0.723; base Brier 0.212; largest delta AUC +0.011.",
    "Rewrite concisely using AUCs 0.718, 0.726, 0.728, 0.726, 0.725; base/pattern Brier 0.211/0.208; pattern delta AUC +0.010 and delta Brier -0.003.",
    f"{t6_rel}/revised_table3_model_comparison_strict_SOFA.csv",
    "Reviewer 1 Major Comment 6; Reviewer 2 Comment 4",
    "CRITICAL",
)

table1_sofa_current = " || ".join(" ".join(c.text.split()) for c in doc.tables[0].rows[12].cells)
add_inventory(
    "Main Table 1",
    "Table 1 - entire table (especially row 12: Strict pre-T0 SOFA)",
    "WHOLE_TABLE_REPLACEMENT",
    f"Old SOFA row: {table1_sofa_current}; other display differences also exist.",
    "Replace the whole table from Task6 CSV, not cell-by-cell. Final SOFA row: 11.0 (8.0,13.0) / 11.0 (8.0,13.0) / 11.0 (9.0,14.0); missing 9; SMD 0.19.",
    f"{t6_rel}/revised_table1_strict_SOFA.csv",
    "Reviewer 1 Major Comment 5",
    "CRITICAL",
)
add_inventory(
    "Main Table 2",
    "Table 2 - entire table",
    "WHOLE_TABLE_REPLACEMENT",
    "Pre-refresh Cox table, including clinical transient CI 1.10-1.53, fully adjusted transient p=0.004, and recurrent 1.82 (1.57-2.12).",
    "Replace the whole table from Task6 CSV; do not patch only the fully adjusted rows.",
    f"{t6_rel}/revised_table2_cox_strict_SOFA.csv",
    "Reviewer 1 Major Comment 5",
    "CRITICAL",
)
add_inventory(
    "Main Table 3",
    "Table 3 - entire table",
    "WHOLE_TABLE_REPLACEMENT",
    "All five rows use superseded Task4-era AUC/Brier/AIC/BIC values.",
    "Replace the whole table from Task6 CSV. Rounded rows: base .718/.211/2514.1/2632.1; any .726/.208/2490.5/2614.1; pattern .728/.208/2485.5/2614.7; hour .726/.209/2492.6/2616.2; minimum MAP .725/.209/2493.8/2617.3.",
    f"{t6_rel}/revised_table3_model_comparison_strict_SOFA.csv",
    "Reviewer 1 Major Comment 6; Reviewer 2 Comment 4",
    "CRITICAL",
)
add_inventory(
    "Additional file directory",
    p1(137),
    "OUTDATED_SUPPLEMENT_INDEX",
    '"contains Supplementary Tables S1-S11 and Supplementary Figures S1-S4."',
    'Change to "contains Supplementary Tables S1-S16 and Supplementary Figures S1-S4".',
    f"{relative(TASK8 / 'table_numbering_crosswalk.csv')} plus Task6/Task7 formal files",
    "Reviewer 1 Major Comments 2-6; Reviewer 2 Comment 3",
    "HIGH",
)

for number, paragraph_index, task, filename, reviewer in [
    (4, 141, "Task7", "revised_supp_table_s4_alternative_thresholds_strict_SOFA.csv", "Reviewer 1 Major Comment 5 downstream refresh"),
    (5, 142, "Task7", "revised_supp_table_s5_completecase_mice_strict_SOFA.csv", "Reviewer 1 Major Comment 5 downstream refresh"),
    (6, 143, "Task7", "revised_supp_table_s6_subgroup_restriction_strict_SOFA.csv", "Reviewer 1 Major Comment 5; Reviewer 2 Comment 2"),
    (7, 144, "Task6", "revised_supp_table_s7_missingness_strict_SOFA.csv", "Reviewer 1 Major Comment 5"),
    (8, 145, "Task6", "revised_supp_table_s8_schoenfeld_strict_SOFA.csv", "Reviewer 1 Major Comment 5"),
    (9, 146, "Task6", "revised_supp_table_s9_marginal_risks_strict_SOFA.csv", "Reviewer 1 Major Comment 5"),
    (10, 147, "Task6", "revised_supp_table_s10_modified_poisson_strict_SOFA.csv", "Reviewer 1 Major Comment 5"),
    (11, 148, "Task6", "revised_supp_table_s11_piecewise_cox_strict_SOFA.csv", "Reviewer 1 Major Comment 5"),
]:
    source_dir = TASK6 if task == "Task6" else TASK7
    detail = "strict-SOFA missingness is 9/2034 (0.4%)" if number == 7 else "use the strict-SOFA refreshed table"
    add_inventory(
        f"Supplementary Table S{number} reference",
        p1(paragraph_index),
        "PENDING_SUPPLEMENT_FILE_REPLACEMENT",
        f"Current title points to the pre-refresh S{number} file.",
        f"Keep the title as applicable; replace the underlying table and {detail}.",
        relative(source_dir / filename),
        reviewer,
        "HIGH",
    )


def md_title(path: Path) -> str:
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.startswith("# "):
            return line[2:].strip().removeprefix("Revised ")
    raise AssertionError(f"No Markdown title in {path}")


new_supplement_files = {
    12: TASK7 / "revised_supp_table_s12_landmark_exclusions_strict_SOFA.md",
    13: TASK7 / "revised_supp_table_s13_alternative_landmark_windows_strict_SOFA.md",
    14: TASK7 / "revised_supp_table_s14_esrd_expanded_sensitivity_strict_SOFA.md",
    15: TASK6 / "revised_supp_table_s15_model_performance_calibration_strict_SOFA.md",
    16: TASK6 / "revised_supp_table_s16_covariate_timing_strict_SOFA.md",
}
new_supp_reviewers = {
    12: "Reviewer 1 Major Comment 4; Reviewer 2 Comment 3",
    13: "Reviewer 1 Major Comment 2",
    14: "Reviewer 1 Major Comment 3",
    15: "Reviewer 1 Major Comment 6; Reviewer 2 Comment 4",
    16: "Reviewer 1 Major Comment 5",
}
for number, source in new_supplement_files.items():
    title = md_title(source)
    add_inventory(
        f"New Supplementary Table S{number}",
        f"Insert after {p1(148)}, before {p1(149)}",
        "MISSING_SUPPLEMENT_INDEX_AND_FILE",
        "Absent from the current S1-S11 directory.",
        f"Add exact formal title: \"{title}\" and assemble from the paired Task6/Task7 CSV and Markdown files.",
        relative(source),
        new_supp_reviewers[number],
        "HIGH",
    )

figure_paragraphs = {
    "Figure 1": "P0097-P0099",
    "Figure 2": "P0100-P0102",
    "Figure 3": "P0103-P0104",
    "Figure 4": "P0105-P0107",
    "Supplementary Figure S1": "P0150",
    "Supplementary Figure S2": "P0151",
    "Supplementary Figure S3": "P0152",
    "Supplementary Figure S4": "P0153",
}
figure_reviewers = {
    "Figure 1": "Reviewer 1 Major Comment 4; Reviewer 2 Comment 3",
    "Figure 2": "Task10 retained-existing control",
    "Figure 3": "Reviewer 1 Major Comment 5 downstream refresh",
    "Figure 4": "Reviewer 1 Major Comment 5 downstream refresh",
    "Supplementary Figure S1": "Task10 retained-existing control",
    "Supplementary Figure S2": "Reviewer 1 Major Comment 6; Reviewer 2 Comment 4",
    "Supplementary Figure S3": "Task10 retained-existing control",
    "Supplementary Figure S4": "Reviewer 1 Major Comment 5",
}
current_figure_assets = [
    p.name for p in CURRENT_DIR.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".pdf", ".tif", ".tiff"}
]
if current_figure_assets:
    current_asset_text = "Current standalone assets: " + "; ".join(sorted(current_figure_assets))
else:
    current_asset_text = "No standalone PNG/PDF/TIFF figure asset is present in the audited major-revision directory; the DOCX contains captions only and embeds no figures."

for figure in task10_figures:
    figure_id = figure["figure_id"]
    action = (
        "Stage the Task10 retained-existing/checked copy; no strict-SOFA regeneration is required."
        if figure["status"] == "retained_existing"
        else "Stage the Task10 regenerated strict-SOFA figure; do not select a legacy file by name or timestamp."
    )
    add_inventory(
        f"{figure_id} upload asset",
        figure_paragraphs[figure_id],
        "PENDING_FIGURE_FILE_REPLACEMENT" if figure["status"] == "regenerated" else "PENDING_RETAINED_FIGURE_STAGING",
        current_asset_text,
        action,
        figure["output_png"],
        figure_reviewers[figure_id],
        "HIGH" if figure["status"] == "regenerated" else "MEDIUM",
    )

if len(inventory_rows) != 34:
    raise AssertionError(f"Expected 34 actionable inventory rows, found {len(inventory_rows)}")

inventory_path = OUT / "current_manuscript_outdated_content_inventory.csv"
inventory_fields = [
    "section",
    "paragraph/table/row",
    "inventory_type",
    "current_text_or_value",
    "final_required_value_or_action",
    "formal_source",
    "reviewer_comment",
    "priority",
]
write_csv(inventory_path, inventory_fields, inventory_rows)


# ---------------------------------------------------------------------------
# Step 4: reviewer-comment to revision matrix.
# ---------------------------------------------------------------------------
matrix_fields = [
    "reviewer_comment_id",
    "core_request",
    "corresponding_task",
    "planned_main_manuscript_sections",
    "planned_tables_figures_supplement",
    "author_information_required",
    "risk_boundary",
    "current_status",
]
author_requirements = (
    "YES - AUTHOR INFORMATION REQUIRED (1 ITEM REMAINS): verified from the author-supplied CITI "
    "Human Research completion report: holder Lu Liu; curriculum/course Human Research / Data or "
    "Specimens Only Research; Stage 2 - Refresher Course; Record ID 67842357; completion date "
    "06-Feb-2025. PENDING AUTHOR CONFIRMATION: whether the PhysioNet Credentialed Health Data Use "
    "Agreement was signed."
)
matrix_rows: list[dict[str, str]] = [
    {
        "reviewer_comment_id": "R1-M1 Ethics and data-use certification",
        "core_request": "Report MIMIC-IV/PhysioNet data-use compliance and CITI certification details.",
        "corresponding_task": "Task11 author-supplied CITI certificate/report verification; no statistical Task1-10 output is involved.",
        "planned_main_manuscript_sections": "Methods - Data source and study design; Declarations - Ethics approval/consent; Data availability as applicable.",
        "planned_tables_figures_supplement": "None.",
        "author_information_required": author_requirements,
        "risk_boundary": "Use Record ID 67842357 for the relevant Human Research course; do not substitute the separate conflicts-of-interest Record ID 67842358. Do not infer agreement-signature status or a local IRB number.",
        "current_status": "AUTHOR INFORMATION REQUIRED",
    },
    {
        "reviewer_comment_id": "R1-M2 Rationale for the 6-hour landmark window",
        "core_request": "Explain the 6-hour choice and report 1-, 3-, 12-, and 24-hour alternative-window analyses.",
        "corresponding_task": "Task2; Task7 final strict-SOFA S13; Task11 corrected lock for textual citations.",
        "planned_main_manuscript_sections": "Methods - study design/MAP ascertainment; Results - sensitivity analyses; Discussion - rationale and limitations.",
        "planned_tables_figures_supplement": "Supplementary Table S13.",
        "author_information_required": "No.",
        "risk_boundary": "Do not call 6 hours statistically optimal; no cross-window heterogeneity test was done; 1 hour cannot define transient/recurrent; longer windows intensify survivor restriction.",
        "current_status": "DATA COMPLETE; MANUSCRIPT/RESPONSE TEXT PENDING",
    },
    {
        "reviewer_comment_id": "R1-M3 Exclusion of ESRD or chronic dialysis patients",
        "core_request": "Clarify exclusion rationale and report an ESRD/chronic-dialysis-code expanded-cohort analysis.",
        "corresponding_task": "Task3; Task7 final strict-SOFA S14 and interaction outputs; Task11 corrected lock.",
        "planned_main_manuscript_sections": "Methods - cohort definition; Results - ESRD sensitivity; Discussion - generalizability/limitations.",
        "planned_tables_figures_supplement": "Supplementary Table S14; Task7 interaction CSV if the interaction p value is cited.",
        "author_information_required": "No.",
        "risk_boundary": "Hospitalization-level diagnosis codes lack T0 timestamps; index switching occurred; global interaction was not significant; do not claim an independently significant ESRD-subgroup effect or equivalence.",
        "current_status": "DATA COMPLETE; MANUSCRIPT/RESPONSE TEXT PENDING",
    },
    {
        "reviewer_comment_id": "R1-M4 Cohort construction and potential selection bias",
        "core_request": "Report pre-landmark exclusions/characteristics and clarify repeated ICU stays, CRRT starts, index episodes, and ESRD-code limitations.",
        "corresponding_task": "Task1; Task3; Task7 final S12/S14; Task10 Figure 1.",
        "planned_main_manuscript_sections": "Methods - cohort/index/T0; Results - cohort flow; Discussion - landmark restriction and generalizability.",
        "planned_tables_figures_supplement": "Figure 1; Supplementary Table S12; S14 for ESRD/index context.",
        "author_information_required": "No.",
        "risk_boundary": "The descriptive audit does not eliminate selection bias; excluded patients were sicker; results apply only to survivors remaining in ICU through 6 hours.",
        "current_status": "DATA AND FIGURE COMPLETE; MANUSCRIPT/RESPONSE TEXT PENDING",
    },
    {
        "reviewer_comment_id": "R1-M5 Covariate selection and timing",
        "core_request": "Describe covariate rationale/timing and ensure all adjustment variables are pre-T0 or at T0, including sepsis, SOFA, ventilation, and vasoactive therapy.",
        "corresponding_task": "Task5; Task5B; Task6 formal strict-SOFA refresh; Task7/Task10 downstream refresh.",
        "planned_main_manuscript_sections": "Methods - Outcome/covariates and Statistical analysis; affected Results; Discussion - residual confounding.",
        "planned_tables_figures_supplement": "Replace Main Tables 1-3; S7-S11, S15, S16; Figure 3 and Supplementary Figures S2/S4.",
        "author_information_required": "No.",
        "risk_boundary": "Old starttime<T0 SOFA is prohibited; formal rule is endtime<=T0. Do not claim the original model had no timing issue. 0-6 h CRRT process variables remain descriptive and outside the primary adjustment set.",
        "current_status": "TIMING AUDIT AND STRICT-SOFA REFRESH COMPLETE; TABLE/MAIN-TEXT/RESPONSE REPLACEMENT PENDING",
    },
    {
        "reviewer_comment_id": "R1-M6 Limited incremental predictive value",
        "core_request": "Describe the base model, model form, calibration, and internal validation; acknowledge limited incremental performance.",
        "corresponding_task": "Task4 FAILED QC and prohibited; Task4B superseded; Task6 final Table 3/S15; Task10 Supplementary Figure S2; Task11 corrected lock.",
        "planned_main_manuscript_sections": "Methods - Statistical analysis; Results - model comparison; Discussion - shortened model-comparison interpretation.",
        "planned_tables_figures_supplement": "Main Table 3; Supplementary Table S15; Supplementary Figure S2.",
        "author_information_required": "No.",
        "risk_boundary": "Descriptive/internal/exploratory only; small gain and calibration slope below 1 do not establish a clinical prediction tool, clinical utility, or decision value; never use Task4/Task4B/old values.",
        "current_status": "FINAL DATA AND FIGURE COMPLETE; TEXT UPDATE/SHORTENING PENDING",
    },
    {
        "reviewer_comment_id": "R2-C1 Observational prognostic marker, not therapeutic target",
        "core_request": "Reinforce throughout that recurrent hypotension is an observational prognostic marker, not a modifiable therapeutic target, and that treatment effects cannot be inferred.",
        "corresponding_task": "Task6/Task7 final association results; no new analysis; Task11 wording audit.",
        "planned_main_manuscript_sections": "Abstract; Discussion; Conclusions; cross-manuscript causal-language scan.",
        "planned_tables_figures_supplement": "No new table/figure; ensure final legends do not imply causality or actionability.",
        "author_information_required": "No.",
        "risk_boundary": "Do not claim that higher MAP targets or changes to ultrafiltration, fluids, vasopressors, or CRRT prescription improve outcomes; do not call the exposure CRRT-induced or causal.",
        "current_status": "PARTIALLY ADDRESSED; CROSS-MANUSCRIPT REINFORCEMENT PENDING",
    },
    {
        "reviewer_comment_id": "R2-C2 Unmeasured determinants and bedside implications",
        "core_request": "Acknowledge unavailable fluid responsiveness, exposure-period vasopressor titration, ultrafiltration strategy, and other determinants; keep bedside implications restrained.",
        "corresponding_task": "Task5/S16; Task5B; Task6 final model; no new analysis.",
        "planned_main_manuscript_sections": "Methods - covariates; Discussion - baseline imbalance, residual confounding, limitations, and bedside implications.",
        "planned_tables_figures_supplement": "Table 1 process-variable note; Supplementary Table S16.",
        "author_information_required": "No.",
        "risk_boundary": "Exposure-window treatment variables may be decisions or mediators and were not adjusted for; bedside meaning is risk recognition/cautious assessment, not intervention targeting.",
        "current_status": "PARTIALLY ADDRESSED; LIMITATION/BEDSIDE-IMPLICATION WORDING PENDING",
    },
    {
        "reviewer_comment_id": "R2-C3 Landmark survivor restriction",
        "core_request": "State that results apply only to patients surviving and remaining in ICU to the 6-hour landmark, not the sickest early deaths.",
        "corresponding_task": "Task1; Task7 final S12; Task10 Figure 1.",
        "planned_main_manuscript_sections": "Abstract; Methods; Results - cohort flow; Discussion - restriction/generalizability/limitations.",
        "planned_tables_figures_supplement": "Figure 1; Supplementary Table S12.",
        "author_information_required": "No.",
        "risk_boundary": "Do not claim the landmark design removed selection bias or extrapolate final-cohort estimates to deaths/discharges before 6 hours.",
        "current_status": "DATA COMPLETE; LIMITATION/GENERALIZABILITY WORDING PENDING",
    },
    {
        "reviewer_comment_id": "R2-C4 Shorten Discussion/model-comparison text",
        "core_request": "Shorten the Discussion/model-comparison prose while retaining the limited-incremental-value interpretation.",
        "corresponding_task": "Task6 final performance data; Task10 Supplementary Figure S2; no new analysis.",
        "planned_main_manuscript_sections": "Results - Descriptive model comparison; Discussion - model-comparison paragraph.",
        "planned_tables_figures_supplement": "Retain final Task6 Table 3/S15 and Task10 Supplementary Figure S2; add no new display.",
        "author_information_required": "No.",
        "risk_boundary": "Shortening must retain descriptive/exploratory/internal-validation/modest-gain/no-clinical-tool qualifiers and must not reuse old values.",
        "current_status": "NO NEW ANALYSIS REQUIRED; EDITORIAL SHORTENING PENDING",
    },
]
if len(matrix_rows) != 10:
    raise AssertionError("Reviewer matrix must contain exactly 10 comments")

matrix_csv_path = OUT / "reviewer_comment_revision_matrix.csv"
write_csv(matrix_csv_path, matrix_fields, matrix_rows)


def md_escape(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\n", "<br>")


matrix_md_path = OUT / "reviewer_comment_revision_matrix.md"
md_lines = [
    "# Reviewer Comment Revision Matrix",
    "",
    f"> {RUN_STATEMENT}",
    "",
    "> Author-supplied CITI evidence resolved four certification fields; agreement-signature status remains pending author confirmation.",
    "",
    "| Reviewer/comment | Core request | Corresponding Task | Planned manuscript sections | Tables/figures/supplement | Author information | Risk boundary | Current status |",
    "| --- | --- | --- | --- | --- | --- | --- | --- |",
]
for row in matrix_rows:
    md_lines.append(
        "| "
        + " | ".join(
            md_escape(row[field])
            for field in matrix_fields
        )
        + " |"
    )
matrix_md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

author_info_path = OUT / "task11_author_information_update.md"
author_info_lines = [
    "# Task11 Author Information Update",
    "",
    f"> {RUN_STATEMENT}",
    "",
    "## Confirmed current manuscript baseline",
    "",
    f"- Author-confirmed path: `{relative(AUTHOR_CONFIRMED_MANUSCRIPT)}`.",
    f"- File exists and matches the automatically discovered current manuscript; SHA-256 `{sha256(AUTHOR_CONFIRMED_MANUSCRIPT)}`.",
    "- The manuscript was read only; it was not modified.",
    "",
    "## CITI evidence relevant to the ethics response",
    "",
    f"- Certificate holder: **{citi_expected_facts['holder']}**.",
    f"- Curriculum group: **{citi_expected_facts['curriculum']}**.",
    f"- Course learner group: **{citi_expected_facts['course']}**.",
    f"- Stage: **{citi_expected_facts['stage']}**.",
    f"- Record ID: **{citi_expected_facts['record_id']}**.",
    f"- Completion date: **{citi_expected_facts['completion_date']}**.",
    f"- Formal source: `{relative(CITI_HUMAN_REPORT)}`; SHA-256 `{sha256(CITI_HUMAN_REPORT)}`.",
    f"- Companion certificate: `{relative(CITI_HUMAN_CERTIFICATE)}`; SHA-256 `{sha256(CITI_HUMAN_CERTIFICATE)}`.",
    "",
    "## Deliberately not used for this ethics statement",
    "",
    f"- Record ID **67842358** is a separate CITI Conflicts of Interest course and is not substituted for the Human Research record. Source SHA-256 `{sha256(CITI_COI_REPORT)}`.",
    "",
    "## Author confirmation still required",
    "",
    "- Whether the PhysioNet Credentialed Health Data Use Agreement was signed.",
    "- The supplied CITI files do not prove agreement-signature status; Task11 therefore keeps the ethics row status as `AUTHOR INFORMATION REQUIRED`.",
    "",
    "## Execution boundary",
    "",
    "- All four supplied certificate/report PDFs were read only and remained unchanged.",
    "- No certificate PDF was copied into the project.",
    "- No statistical analysis or analytic cohort was rerun.",
]
author_info_path.write_text("\n".join(author_info_lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Step 5: QA and immutable-source verification.
# ---------------------------------------------------------------------------
task_original_after = snapshot(
    path for directory in task_original_dirs for path in files_under(directory)
)
task6_after = snapshot(files_under(TASK6))
task7_after = snapshot(files_under(TASK7))

binary_after_paths: list[Path] = []
for base, dirs, files in os.walk(ROOT):
    base_path = Path(base)
    dirs[:] = [d for d in dirs if d.lower() != "node_modules" and (base_path / d).resolve() != OUT.resolve()]
    for name in files:
        path = base_path / name
        if path.suffix.lower() in binary_extensions:
            binary_after_paths.append(path)
binary_after = snapshot(binary_after_paths)
certificate_hashes_after = {path.as_posix(): sha256(path) for path in certificate_files}

corrected_readback = read_csv(corrected_lock_path)
corrected_target = [
    r for r in corrected_readback if r.get("result_name") == "Missing strict SOFA in final landmark cohort"
]
canonical_readback = read_csv(canonical_manifest_path)
formal_rows = [r for r in canonical_readback if r["status"].startswith("CANONICAL")]

qa_checks: list[tuple[str, bool, str]] = [
    ("1. Final-cohort strict-SOFA missingness", final_missing_n == 9 and final_n == 2034, f"{final_missing_n}/{final_n} = {exact_final_missing_pct:.10f}% (display 0.4%)"),
    ("2. Pre-landmark strict-SOFA missingness", pre_landmark_missing_n == 17 and pre_landmark_n == 2115, f"{pre_landmark_missing_n}/{pre_landmark_n}"),
    ("3. Excluded-patient strict-SOFA missingness", excluded_missing_n == 8, f"17 - 9 = {excluded_missing_n}"),
    ("4. Missingness reconciliation", pre_landmark_missing_n == final_missing_n + excluded_missing_n, "17 = 9 + 8"),
    ("5. Cohort/events/exposure groups unchanged", (cohort_n, events_n, exposure_counts) == (2034, 1126, [924, 401, 709]), f"N={cohort_n}; events={events_n}; groups={exposure_counts}"),
    ("6a. Task6 source hashes unchanged", task6_before == task6_after, f"{len(task6_after)} files; inventory SHA256={inventory_hash(task6_after)}"),
    ("6b. Task7 source hashes unchanged", task7_before == task7_after, f"{len(task7_after)} files; inventory SHA256={inventory_hash(task7_after)}"),
    ("7. Task1-10 original files unchanged", task_original_before == task_original_after, f"{len(task_original_after)} files across {len(task_original_dirs)} directories"),
    ("8. No Word/PDF/PNG/TIFF modified", binary_before == binary_after and not any(p.suffix.lower() in binary_extensions for p in OUT.iterdir()), f"{len(binary_after)} in-scope binary artifacts unchanged; Task11 created no binary artifact"),
    ("9. Corrected lock contains no final-cohort missing=17 error", len(corrected_target) == 1 and corrected_target[0]["value"] == "9 (0.4%)" and not any(r["value"].startswith("17") for r in corrected_target), f"Corrected target value={corrected_target[0]['value'] if corrected_target else 'missing'}"),
    ("10. Canonical manifest excludes Task4/Task4B/pre-strict sources", all(r["formal_source_task"] not in {"Task4", "Task4B"} and "task4" not in r["source_file"].lower() for r in formal_rows), f"{len(formal_rows)} canonical/retained rows checked"),
    ("11. Only one Task8 lock row changed", lock_differences == [target_index + 2], f"Changed CSV row(s): {lock_differences}"),
    ("12. Current manuscript remained unchanged", sha256(CURRENT_MANUSCRIPT) == binary_before[relative(CURRENT_MANUSCRIPT)], f"SHA256={sha256(CURRENT_MANUSCRIPT)}"),
    ("13. Manuscript inventory complete", len(inventory_rows) == 34, "34 actionable outdated/pending rows"),
    ("14. Reviewer matrix complete", len(matrix_rows) == 10 and matrix_rows[0]["current_status"] == "AUTHOR INFORMATION REQUIRED", "10 comments; ethics status AUTHOR INFORMATION REQUIRED; agreement-signature status remains pending"),
    ("15. Author-confirmed manuscript path locked", CURRENT_MANUSCRIPT.resolve() == AUTHOR_CONFIRMED_MANUSCRIPT.resolve(), f"{relative(AUTHOR_CONFIRMED_MANUSCRIPT)}"),
    ("16. Relevant CITI Human Research record verified", all(value in citi_human_text for value in citi_expected_facts.values()), "Lu Liu; Human Research / Data or Specimens Only Research; Record ID 67842357; 06-Feb-2025"),
    ("17. Supplied CITI PDFs remained unchanged", certificate_hashes_before == certificate_hashes_after, f"{len(certificate_hashes_after)} PDFs; SHA-256 unchanged"),
]

qa_all_pass = all(passed for _, passed, _ in qa_checks)
qa_path = OUT / "task11_QA_report.md"
qa_lines = [
    "# Task11 QA Report",
    "",
    f"> {RUN_STATEMENT}",
    "",
    f"- Output directory: `{relative(OUT)}`",
    f"- Audited current manuscript: `{relative(CURRENT_MANUSCRIPT)}`",
    f"- Overall QA: **{'PASS' if qa_all_pass else 'FAIL'}**",
    "",
    "| Check | Status | Evidence |",
    "| --- | --- | --- |",
]
for name, passed, evidence in qa_checks:
    qa_lines.append(f"| {md_escape(name)} | {'PASS' if passed else 'FAIL'} | {md_escape(evidence)} |")
qa_lines.extend(
    [
        "",
        "## Immutable-source inventory",
        "",
        f"- Task6: {len(task6_after)} files; {sum((ROOT / p).stat().st_size for p in task6_after)} bytes; inventory SHA-256 `{inventory_hash(task6_after)}`.",
        f"- Task7: {len(task7_after)} files; {sum((ROOT / p).stat().st_size for p in task7_after)} bytes; inventory SHA-256 `{inventory_hash(task7_after)}`.",
        f"- Original Task8 lock SHA-256: `{sha256(original_lock_path)}`.",
        f"- Corrected Task11 lock SHA-256: `{sha256(corrected_lock_path)}`.",
        f"- Relevant CITI Human Research report SHA-256: `{sha256(CITI_HUMAN_REPORT)}`.",
        "",
        "## Author-information status",
        "",
        "- Verified from the supplied CITI Human Research record: Lu Liu; Human Research / Data or Specimens Only Research; Stage 2 - Refresher Course; Record ID 67842357; completion date 06-Feb-2025.",
        "- Still requires author confirmation: whether the PhysioNet Credentialed Health Data Use Agreement was signed.",
        "- The separate conflicts-of-interest Record ID 67842358 is not used for the Human Research ethics statement.",
        "",
        "## Execution boundary",
        "",
        "- No model-fitting library, R script, SQL extraction, cohort builder, regression, or statistical wrapper was called.",
        "- No Task1-10 file was opened for writing.",
        "- No DOCX, PDF, PNG, TIFF, or TIF file was created or modified.",
        "- Task11 outputs are CSV, Markdown, and this reproducible Python control script only.",
    ]
)
qa_path.write_text("\n".join(qa_lines) + "\n", encoding="utf-8")

if not qa_all_pass:
    failed = [name for name, passed, _ in qa_checks if not passed]
    raise AssertionError(f"Task11 QA failed: {failed}")

print(f"OUTPUT_DIR={OUT}")
print(f"ACTIONABLE_INVENTORY_ROWS={len(inventory_rows)}")
print(f"REVIEWER_MATRIX_ROWS={len(matrix_rows)}")
print("QA=PASS")
