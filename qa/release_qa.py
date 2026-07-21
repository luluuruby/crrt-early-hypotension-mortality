from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import re
from collections import Counter
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]


SOURCE_MAP = {
    "python/SCI_Workflow-V2/SCI_Workflow/studies/crrt_early_hypotension_28d_mortality/01_extraction/versions/v1/run_extraction.py": "SCI_Workflow-V2/SCI_Workflow/studies/crrt_early_hypotension_28d_mortality/01_extraction/versions/v1/run_extraction.py",
    "python/SCI_Workflow-V2/SCI_Workflow/studies/crrt_early_hypotension_28d_mortality/01_extraction/versions/v1_1/run_ehi_audit_build.py": "SCI_Workflow-V2/SCI_Workflow/studies/crrt_early_hypotension_28d_mortality/01_extraction/versions/v1_1/run_ehi_audit_build.py",
    "python/SCI_Workflow-V2/SCI_Workflow/scripts/run_rescue_go_no_go_analysis.py": "SCI_Workflow-V2/SCI_Workflow/scripts/run_rescue_go_no_go_analysis.py",
    "python/revision_bmc_nephrology/task1_landmark_exclusions_20260708_2223/task1_reproducible_script.py": "revision_bmc_nephrology/task1_landmark_exclusions_20260708_2223/task1_reproducible_script.py",
    "python/revision_bmc_nephrology/task2_alternative_landmark_windows_20260708_2236/task2_reproducible_script.py": "revision_bmc_nephrology/task2_alternative_landmark_windows_20260708_2236/task2_reproducible_script.py",
    "python/revision_bmc_nephrology/task3_esrd_expanded_cohort_20260708_2250/task3_reproducible_script.py": "revision_bmc_nephrology/task3_esrd_expanded_cohort_20260708_2250/task3_reproducible_script.py",
    "python/revision_bmc_nephrology/task5_covariate_timing_audit_20260708_2338/supp_table_s16_covariate_timing_rationale.csv": "revision_bmc_nephrology/task5_covariate_timing_audit_20260708_2338/supp_table_s16_covariate_timing_rationale.csv",
    "python/revision_bmc_nephrology/task6_final_strict_SOFA_refresh_20260709_2113/task6_reproducible_script.py": "revision_bmc_nephrology/task6_final_strict_SOFA_refresh_20260709_2113/task6_reproducible_script.py",
    "python/revision_bmc_nephrology/task6_final_strict_SOFA_refresh_20260709_2113/task6_reproducible_script.sql": "revision_bmc_nephrology/task6_final_strict_SOFA_refresh_20260709_2113/task6_reproducible_script.sql",
    "python/revision_bmc_nephrology/task7_strict_SOFA_remaining_refresh_20260709_2125/task7_reproducible_script.py": "revision_bmc_nephrology/task7_strict_SOFA_remaining_refresh_20260709_2125/task7_reproducible_script.py",
    "python/revision_bmc_nephrology/task7_strict_SOFA_remaining_refresh_20260709_2125/task7_reproducible_script.sql": "revision_bmc_nephrology/task7_strict_SOFA_remaining_refresh_20260709_2125/task7_reproducible_script.sql",
    "python/revision_bmc_nephrology/task10_figure_refresh_strict_SOFA_20260709_2212/task10_reproducible_script.py": "revision_bmc_nephrology/task10_figure_refresh_strict_SOFA_20260709_2212/task10_reproducible_script.py",
    "python/revision_bmc_nephrology/task11_final_lockfile_correction_and_revision_baseline_20260715_193919/task11_reproducible_script.py": "revision_bmc_nephrology/task11_final_lockfile_correction_and_revision_baseline_20260715_193919/task11_reproducible_script.py",
    "python/revision_bmc_nephrology/task12_lactate_subgroup_correction_20260716_164644/run_lactate_subgroup_correction.py": "revision_bmc_nephrology/task12_lactate_subgroup_correction_20260716_164644/run_lactate_subgroup_correction.py",
    "python/revision_bmc_nephrology/task14_cv_preprocessing_audit_20260716/cv_preprocessing_audit.py": "revision_bmc_nephrology/task14_cv_preprocessing_audit_20260716/cv_preprocessing_audit.py",
    "python/revision_bmc_nephrology/task14_figure2_final_sync_20260716_210457/figure2_source_data.csv": "revision_bmc_nephrology/task14_figure2_final_sync_20260716_210457/figure2_source_data.csv",
    "python/final_statistical_corrections/run_final_statistical_corrections.py": "final_statistical_corrections/run_final_statistical_corrections.py",
    "python/publication_figures_final_20260717/rebuild_all_figures.py": "publication_figures_final_20260717/rebuild_all_figures.py",
    "outputs/frozen_results_manifest.csv": "audit/results_manifest.csv",
    "outputs/table1_baseline.csv": "revision_bmc_nephrology/task6_final_strict_SOFA_refresh_20260709_2113/revised_table1_strict_SOFA.csv",
    "outputs/table2_cox.csv": "revision_bmc_nephrology/task6_final_strict_SOFA_refresh_20260709_2113/revised_table2_cox_strict_SOFA.csv",
    "outputs/table3_model_comparison.csv": "revision_bmc_nephrology/task6_final_strict_SOFA_refresh_20260709_2113/revised_table3_model_comparison_strict_SOFA.csv",
    "outputs/supplementary_table_s4_alternative_thresholds.csv": "revision_bmc_nephrology/task7_strict_SOFA_remaining_refresh_20260709_2125/revised_supp_table_s4_alternative_thresholds_strict_SOFA.csv",
    "outputs/supplementary_table_s5_mice_final.csv": "final_statistical_corrections/corrected_supplementary_table_s5.csv",
    "outputs/supplementary_table_s6_non_lactate.csv": "revision_bmc_nephrology/task7_strict_SOFA_remaining_refresh_20260709_2125/revised_supp_table_s6_subgroup_restriction_strict_SOFA.csv",
    "outputs/supplementary_table_s6_lactate_observed.csv": "revision_bmc_nephrology/task12_lactate_subgroup_correction_20260716_164644/table_s6_lactate_corrected.csv",
    "outputs/supplementary_table_s7_missingness.csv": "revision_bmc_nephrology/task6_final_strict_SOFA_refresh_20260709_2113/revised_supp_table_s7_missingness_strict_SOFA.csv",
    "outputs/supplementary_table_s8_ph_diagnostics.csv": "revision_bmc_nephrology/task6_final_strict_SOFA_refresh_20260709_2113/revised_supp_table_s8_schoenfeld_strict_SOFA.csv",
    "outputs/supplementary_table_s9_marginal_risks.csv": "revision_bmc_nephrology/task6_final_strict_SOFA_refresh_20260709_2113/revised_supp_table_s9_marginal_risks_strict_SOFA.csv",
    "outputs/supplementary_table_s10_modified_poisson.csv": "revision_bmc_nephrology/task6_final_strict_SOFA_refresh_20260709_2113/revised_supp_table_s10_modified_poisson_strict_SOFA.csv",
    "outputs/supplementary_table_s11_piecewise_cox.csv": "revision_bmc_nephrology/task6_final_strict_SOFA_refresh_20260709_2113/revised_supp_table_s11_piecewise_cox_strict_SOFA.csv",
    "outputs/supplementary_table_s12_landmark_exclusions.csv": "revision_bmc_nephrology/task7_strict_SOFA_remaining_refresh_20260709_2125/revised_supp_table_s12_landmark_exclusions_strict_SOFA.csv",
    "outputs/supplementary_table_s13_alternative_landmarks.csv": "revision_bmc_nephrology/task7_strict_SOFA_remaining_refresh_20260709_2125/revised_supp_table_s13_alternative_landmark_windows_strict_SOFA.csv",
    "outputs/supplementary_table_s14_expanded_cohort.csv": "revision_bmc_nephrology/task7_strict_SOFA_remaining_refresh_20260709_2125/revised_supp_table_s14_esrd_expanded_sensitivity_strict_SOFA.csv",
    "outputs/supplementary_table_s15_model_performance.csv": "final_statistical_corrections/corrected_supplementary_table_s15.csv",
    "outputs/supplementary_table_s16_covariate_timing.csv": "revision_bmc_nephrology/task6_final_strict_SOFA_refresh_20260709_2113/revised_supp_table_s16_covariate_timing_strict_SOFA.csv",
    "outputs/mice_pooled_estimates.csv": "final_statistical_corrections/corrected_mice_results.csv",
    "outputs/figure4_forest_plot_data.csv": "final_statistical_corrections/figure4_final_revision/corrected_figure4_sensitivity_forest_final_plot_data.csv",
    "outputs/esrd_interaction_results.csv": "revision_bmc_nephrology/task7_strict_SOFA_remaining_refresh_20260709_2125/revised_task7_esrd_interaction_results_strict_SOFA.csv",
    "outputs/esrd_subgroup_counts.csv": "revision_bmc_nephrology/task7_strict_SOFA_remaining_refresh_20260709_2125/revised_task7_esrd_subgroup_counts_strict_SOFA.csv",
    "outputs/esrd_index_switching_diagnostics.csv": "revision_bmc_nephrology/task7_strict_SOFA_remaining_refresh_20260709_2125/revised_task7_index_switching_diagnostics_strict_SOFA.csv",
    "outputs/landmark_window_counts.csv": "revision_bmc_nephrology/task7_strict_SOFA_remaining_refresh_20260709_2125/revised_task7_landmark_window_counts_strict_SOFA.csv",
    "outputs/map_coverage_by_window.csv": "revision_bmc_nephrology/task7_strict_SOFA_remaining_refresh_20260709_2125/revised_task7_map_coverage_by_window_strict_SOFA.csv",
    "environment/package_versions.csv": "final_statistical_corrections/software_package_versions_final.csv",
    "environment/environment.yml": "final_statistical_corrections/environment_final.yml",
    "environment/R_sessionInfo.txt": "final_statistical_corrections/R_sessionInfo_final.txt",
}

for sql_name in [
    "00_cohort.sql",
    "01_prequery_rrt_counts.sql",
    "02_prequery_map_completeness.sql",
    "03_esrd_exclusion_impact.sql",
    "04_prequery_event_counts.sql",
    "05_cohort_candidates.sql",
]:
    suffix = f"SCI_Workflow-V2/SCI_Workflow/studies/crrt_early_hypotension_28d_mortality/01_extraction/versions/v1/sql/{sql_name}"
    SOURCE_MAP[f"python/{suffix}"] = suffix

for figure_name in [
    "Figure-1_source.csv",
    "Figure-2_source.csv",
    "Figure-3_source.csv",
    "Figure-4_source.csv",
    "Supplementary-Figure-S1_source.csv",
    "Supplementary-Figure-S2_source.csv",
    "Supplementary-Figure-S3_source.csv",
    "Supplementary-Figure-S4_source.csv",
]:
    SOURCE_MAP[f"figures/source_data/{figure_name}"] = f"publication_figures_final_20260717/{figure_name}"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def normalize_text_files() -> None:
    extensions = {".py", ".sql", ".md", ".txt", ".yml", ".yaml", ".cff", ".env", ".gitattributes", ".gitignore"}
    for path in REPO.rglob("*"):
        if not path.is_file() or ".git" in path.parts:
            continue
        if path.suffix.lower() not in extensions and path.name not in {".gitattributes", ".gitignore"}:
            continue
        text = path.read_text(encoding="utf-8-sig")
        path.write_text(text.replace("\r\n", "\n").replace("\r", "\n"), encoding="utf-8", newline="\n")


def prepare_non_lactate_s6(source_root: Path) -> None:
    source = source_root / SOURCE_MAP["outputs/supplementary_table_s6_non_lactate.csv"]
    rows = read_csv(source)
    kept = [row for row in rows if "lactate" not in row.get("analysis", "").lower()]
    if len(rows) != 22 or len(kept) != 18:
        raise RuntimeError(f"Unexpected Task7 S6 row counts: total={len(rows)}, retained={len(kept)}")
    write_csv(REPO / "outputs/supplementary_table_s6_non_lactate.csv", kept, list(rows[0]))


def close(actual: float | str, expected: float, tolerance: float = 0.005) -> bool:
    return abs(float(actual) - expected) <= tolerance


def expected_result_checks() -> list[dict[str, object]]:
    checks: list[dict[str, object]] = []

    def add(name: str, actual: object, expected: object, passed: bool) -> None:
        checks.append({"check": name, "expected": expected, "observed": actual, "status": "PASS" if passed else "FAIL"})

    s9 = read_csv(REPO / "outputs/supplementary_table_s9_marginal_risks.csv")
    group_rows = {row["exposure_group"].lower(): row for row in s9}
    ordered = [
        next(row for key, row in group_rows.items() if key.startswith("no ")),
        next(row for key, row in group_rows.items() if key.startswith("transient")),
        next(row for key, row in group_rows.items() if key.startswith("recurrent")),
    ]
    add("primary N", sum(int(row["N"]) for row in ordered), 2034, sum(int(row["N"]) for row in ordered) == 2034)
    add("primary deaths", sum(int(row["events"]) for row in ordered), 1126, sum(int(row["events"]) for row in ordered) == 1126)
    add("exposure counts", "/".join(row["N"] for row in ordered), "924/401/709", [int(row["N"]) for row in ordered] == [924, 401, 709])
    add("group deaths", "/".join(row["events"] for row in ordered), "405/226/495", [int(row["events"]) for row in ordered] == [405, 226, 495])
    for row, expected in zip(ordered, [48.9, 56.2, 64.1]):
        add(f"adjusted risk: {row['exposure_group']}", row["adjusted_marginal_risk_percent"], expected, close(row["adjusted_marginal_risk_percent"], expected, 0.05))
    for row, expected in zip(ordered[1:], [7.3, 15.2]):
        add(f"risk difference: {row['exposure_group']}", row["adjusted_risk_difference_pp"], expected, close(row["adjusted_risk_difference_pp"], expected, 0.05))

    s10 = read_csv(REPO / "outputs/supplementary_table_s10_modified_poisson.csv")
    for label, expected, lo, hi in [("transient", 1.18, 1.06, 1.32), ("recurrent", 1.32, 1.19, 1.45)]:
        row = next(row for row in s10 if label in row["contrast"].lower())
        add(f"modified Poisson {label} RR", row["adjusted RR"], expected, close(row["adjusted RR"], expected, 0.005))
        add(f"modified Poisson {label} CI", f"{row['ci_lower']}-{row['ci_upper']}", f"{lo:.2f}-{hi:.2f}", close(row["ci_lower"], lo, 0.005) and close(row["ci_upper"], hi, 0.005))

    cox = [row for row in read_csv(REPO / "outputs/table2_cox.csv") if row["Model"] == "Fully adjusted"]
    for label, expected in [("transient", 1.27), ("recurrent", 1.81)]:
        row = next(row for row in cox if label in row["Contrast"].lower())
        add(f"fully adjusted Cox {label} HR", row["HR"], expected, close(row["HR"], expected, 0.005))

    piecewise = read_csv(REPO / "outputs/supplementary_table_s11_piecewise_cox.csv")
    recurrent_rows = [row for row in piecewise if "recurrent" in row["contrast"].lower()]
    add("piecewise recurrent landmark to day 7 HR", recurrent_rows[0]["HR"], 2.09, close(recurrent_rows[0]["HR"], 2.09, 0.005))
    add("piecewise recurrent day 7 to day 28 HR", recurrent_rows[1]["HR"], 1.26, close(recurrent_rows[1]["HR"], 1.26, 0.005))

    s14 = read_csv(REPO / "outputs/supplementary_table_s14_expanded_cohort.csv")
    add("expanded cohort N", sum(int(row["n"]) for row in s14), 2565, sum(int(row["n"]) for row in s14) == 2565)
    add("expanded cohort deaths", sum(int(row["events"]) for row in s14), 1349, sum(int(row["events"]) for row in s14) == 1349)
    expanded_recurrent = next(row for row in s14 if "recurrent" in row["exposure_group"].lower())
    add("expanded recurrent modified Poisson RR", expanded_recurrent["modified_poisson_RR_vs_no"], 1.29, close(expanded_recurrent["modified_poisson_RR_vs_no"], 1.29, 0.005))

    esrd_counts = read_csv(REPO / "outputs/esrd_subgroup_counts.csv")
    code_positive = sum(int(row["n"]) for row in esrd_counts if row["esrd_chronic_dialysis_dx"] in {"1", "1.0"})
    add("diagnosis-code-positive patients", code_positive, 534, code_positive == 534)
    interaction = read_csv(REPO / "outputs/esrd_interaction_results.csv")
    interaction_row = next(row for row in interaction if "overall exposure-by-ESRD" in row["interaction_term"])
    add("global exposure-pattern by code-status interaction P", interaction_row["p value"], 0.248, close(interaction_row["p value"], 0.248, 0.0005))

    table3 = read_csv(REPO / "outputs/table3_model_comparison.csv")
    base = next(row for row in table3 if row["Model"] == "Base model")
    pattern = next(row for row in table3 if row["Model"] == "Base + hypotension pattern")
    add("base apparent AUC", base["AUC"], 0.718, close(base["AUC"], 0.718, 0.0005))
    add("pattern apparent AUC", pattern["AUC"], 0.728, close(pattern["AUC"], 0.728, 0.0005))

    s15 = read_csv(REPO / "outputs/supplementary_table_s15_model_performance.csv")
    cv_base = next(row for row in s15 if row["performance_type"].startswith("10-fold") and row["model_name"] == "Base model")
    cv_pattern = next(row for row in s15 if row["performance_type"].startswith("10-fold") and row["model_name"] == "Base + hypotension pattern")
    add("base cross-validated AUC", cv_base["AUC"], 0.701, close(cv_base["AUC"], 0.701, 0.0005))
    add("pattern cross-validated AUC", cv_pattern["AUC"], 0.711, close(cv_pattern["AUC"], 0.711, 0.0005))

    table1 = read_csv(REPO / "outputs/table1_baseline.csv")
    sofa = next(row for row in table1 if "SOFA" in row["Characteristic"])
    add("strict pre-T0 SOFA missing", sofa["Missing, n"], 9, int(sofa["Missing, n"]) == 9)

    manifest = read_csv(REPO / "outputs/frozen_results_manifest.csv")
    statuses = Counter(row["source_status"] for row in manifest)
    add("frozen result manifest rows", len(manifest), 634, len(manifest) == 634)
    expected_statuses = {
        "FINAL_FROZEN": 511,
        "FINAL_CORRECTED": 104,
        "FINAL_RETAINED_NUMERICALLY_IDENTICAL": 18,
        "LOCKED_UNAFFECTED_BY_STRICT_SOFA": 1,
    }
    add("frozen result manifest statuses", dict(statuses), expected_statuses, dict(statuses) == expected_statuses)
    return checks


def write_expected_report(checks: list[dict[str, object]]) -> None:
    status = "PASS" if all(row["status"] == "PASS" for row in checks) else "FAIL"
    lines = [
        "# Expected results check",
        "",
        f"Overall status: **{status}**",
        "",
        "| Check | Expected | Observed | Status |",
        "| --- | --- | --- | --- |",
    ]
    for row in checks:
        lines.append(f"| {row['check']} | {row['expected']} | {row['observed']} | {row['status']} |")
    (REPO / "qa/expected_results_check.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def code_checks() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    python_rows = []
    for path in sorted(REPO.rglob("*.py")):
        if ".git" in path.parts:
            continue
        try:
            ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
            status, details = "PASS", "AST parse succeeded"
        except SyntaxError as exc:
            status, details = "FAIL", str(exc)
        python_rows.append({"file": path.relative_to(REPO).as_posix(), "status": status, "details": details})

    sql_rows = []
    for path in sorted(REPO.rglob("*.sql")):
        text = path.read_text(encoding="utf-8-sig")
        problems = []
        if not text.strip():
            problems.append("empty file")
        if re.search(r"\{\{|\}\}|<TODO>|\bTODO\b", text, re.IGNORECASE):
            problems.append("unresolved template marker")
        if re.search(r"[A-Za-z]:\\", text):
            problems.append("Windows absolute path")
        sql_rows.append({
            "file": path.relative_to(REPO).as_posix(),
            "status": "FAIL" if problems else "PASS",
            "details": "; ".join(problems) if problems else "nonempty; no template marker or absolute path",
        })
    return python_rows, sql_rows


def security_checks() -> tuple[list[str], list[str], int, int]:
    failures: list[str] = []
    allowlisted_mentions: list[str] = []
    forbidden_suffixes = {".docx", ".pptx", ".xlsx", ".rds", ".rdata", ".parquet", ".feather", ".zip", ".7z", ".dump"}
    id_column_files = 0
    text_files = 0
    for path in REPO.rglob("*"):
        if not path.is_file() or ".git" in path.parts:
            continue
        rel = path.relative_to(REPO).as_posix()
        if path.suffix.lower() in forbidden_suffixes:
            failures.append(f"forbidden file type: {rel}")
        if path.name in {".env", ".Renviron", "pgpass.conf"}:
            failures.append(f"credential/config file: {rel}")
        try:
            text = path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError:
            failures.append(f"non-text public file: {rel}")
            continue
        text_files += 1
        if re.search(r"BEGIN (?:OPENSSH|RSA) PRIVATE KEY", text):
            failures.append(f"private-key block: {rel}")
        if re.search(r"(?:postgresql|jdbc:postgresql)://[^\s/:]+:[^\s/@]+@", text, re.IGNORECASE):
            failures.append(f"credential-bearing connection URL: {rel}")
        if re.search(r"(?:D:\\AI_Workspace|C:\\Users\\)", text, re.IGNORECASE):
            failures.append(f"local absolute path: {rel}")
        if re.search(r"\b(?:subject_id|hadm_id|stay_id)\s*[,=:]\s*\d+", text, re.IGNORECASE):
            failures.append(f"possible actual patient identifier value: {rel}")
        if any(term in text for term in ["DB_PASSWORD", "DB_USER", "DB_HOST", "PGPASSWORD", "PGUSER", "PGHOST"]):
            allowlisted_mentions.append(f"environment-variable name only: {rel}")
        if path.suffix.lower() in {".csv", ".tsv", ".json"}:
            delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
            first = text.splitlines()[0] if text.splitlines() else ""
            headers = {item.strip().strip('"').lower() for item in first.split(delimiter)}
            if headers.intersection({"subject_id", "hadm_id", "stay_id"}):
                id_column_files += 1
                failures.append(f"patient identifier column in public data file: {rel}")
    return sorted(set(failures)), sorted(set(allowlisted_mentions)), text_files, id_column_files


def write_security_report(failures: list[str], allowlisted: list[str], text_files: int, id_column_files: int) -> None:
    status = "PASS" if not failures else "FAIL"
    lines = [
        "# Security and patient-level data scan",
        "",
        f"Overall status: **{status}**",
        "",
        f"- Text files inspected: {text_files}",
        f"- High-risk findings: {len(failures)}",
        f"- Public data files with patient identifier columns: {id_column_files}",
        f"- Allowlisted environment-variable references: {len(allowlisted)}",
        "- No row-level MIMIC-IV file, patient-level prediction, imputed patient dataset, manuscript, submission archive, credential file, private key, or local absolute path is permitted.",
        "",
        "## Findings",
        "",
    ]
    lines.extend(f"- {item}" for item in failures)
    if not failures:
        lines.append("- None.")
    lines.extend(["", "## Allowlisted references", ""])
    lines.extend(f"- {item}" for item in allowlisted)
    if not allowlisted:
        lines.append("- None.")
    (REPO / "qa/security_scan_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def role_for(path: str) -> tuple[str, str, str]:
    if path.startswith("outputs/"):
        return "frozen aggregate statistical output", "final aggregate manifest/source chain", "aggregate_non_patient_level"
    if path.startswith("figures/source_data/"):
        return "aggregate figure source data", "final July 2026 figure source chain", "aggregate_non_patient_level"
    if path.startswith("python/"):
        return "reproducibility source code", SOURCE_MAP.get(path, "final frozen code chain"), "code_no_embedded_data"
    if path.startswith("environment/"):
        return "software environment record", SOURCE_MAP.get(path, "final correction environment"), "environment_metadata"
    if path.startswith("config/"):
        return "credential-free configuration template", "public release documentation", "placeholder_only"
    if path.startswith("qa/"):
        return "public release QA", "public release 2026-07-21", "qa_metadata"
    return "repository documentation", "public release 2026-07-21", "documentation"


def write_public_manifest() -> None:
    manifest_rel = "qa/public_file_manifest.csv"
    checksum_rel = "qa/public_file_manifest.sha256"
    rows = []
    for path in sorted(REPO.rglob("*")):
        if not path.is_file() or ".git" in path.parts:
            continue
        rel = path.relative_to(REPO).as_posix()
        if rel in {manifest_rel, checksum_rel}:
            continue
        role, source_ref, classification = role_for(rel)
        rows.append({
            "repository_path": rel,
            "file_size_bytes": path.stat().st_size,
            "sha256": sha256(path),
            "file_role": role,
            "source_version_or_manifest_reference": source_ref,
            "public_data_classification": classification,
        })
    write_csv(REPO / manifest_rel, rows, list(rows[0]))
    digest = sha256(REPO / manifest_rel)
    (REPO / checksum_rel).write_text(f"{digest}  public_file_manifest.csv\n", encoding="utf-8", newline="\n")


def write_private_mapping(source_root: Path, destination: Path) -> None:
    rows = []
    for public_rel, source_rel in sorted(SOURCE_MAP.items()):
        public_path = REPO / public_rel
        source_path = source_root / source_rel
        if not public_path.exists() or not source_path.exists():
            continue
        if public_rel == "outputs/supplementary_table_s6_non_lactate.csv":
            note = "Filtered out four superseded imputed-lactate subgroup rows; retained 18 unaffected aggregate rows."
        elif public_path.suffix.lower() in {".py", ".sql"} and sha256(source_path) != sha256(public_path):
            note = "UTF-8 and LF line-ending normalization only; analysis logic unchanged."
        else:
            note = "Copied byte-for-byte."
        rows.append({
            "local_source_path": str(source_path.resolve()),
            "repository_path": public_rel,
            "source_sha256": sha256(source_path),
            "public_copy_sha256": sha256(public_path),
            "transformation_notes": note,
        })
    write_csv(destination, rows, ["local_source_path", "repository_path", "source_sha256", "public_copy_sha256", "transformation_notes"])


def write_exclusion_summary(source_root: Path, destination: Path) -> None:
    skip_parts = {"public_github_release_20260721", "node_modules", "_pydeps", ".git"}
    files = [path for path in source_root.rglob("*") if path.is_file() and not any(part in skip_parts for part in path.parts)]

    def count(predicate) -> int:
        return sum(1 for path in files if predicate(path))

    rows = [
        {"excluded_scope": "patient-level or internal-only tabular data", "matched_file_count": count(lambda p: p.suffix.lower() in {".csv", ".tsv", ".json", ".parquet", ".feather", ".rds", ".rdata"} and any(key in p.name.lower() for key in ["patient", "internal_only", "prediction", "oof", "imputed"])), "reason": "Patient-level, model-input, prediction, or imputation data are not public."},
        {"excluded_scope": "binary analytic data", "matched_file_count": count(lambda p: p.suffix.lower() in {".rds", ".rdata", ".parquet", ".feather", ".db", ".dump"}), "reason": "Binary analytic or database-derived data cannot be safely inspected as public aggregate output."},
        {"excluded_scope": "manuscripts and reviewer/submission documents", "matched_file_count": count(lambda p: p.suffix.lower() in {".docx", ".pptx"}), "reason": "Submission materials are outside the public code-and-aggregate-output scope."},
        {"excluded_scope": "submission archives", "matched_file_count": count(lambda p: p.suffix.lower() in {".zip", ".7z", ".tar", ".gz"}), "reason": "Archives may contain submission material, historical outputs, or sensitive intermediates."},
        {"excluded_scope": "internal audit and rendered workspaces", "matched_file_count": count(lambda p: any(part.lower() in {"audit", "rendered", "tmp", "temp"} for part in p.parts)), "reason": "Internal QA renderings and temporary workspaces are not public deliverables."},
        {"excluded_scope": "superseded result locks and old outputs", "matched_file_count": count(lambda p: p.name in {"final_results_lock.csv", "revised_supp_table_s5_completecase_mice_strict_SOFA.csv", "revised_figure4_source_data_strict_SOFA.csv"}), "reason": "Contains superseded values or historical comparison outputs; not selected by the final source chain."},
        {"excluded_scope": "credentials and local configuration", "matched_file_count": count(lambda p: p.name.lower() in {".env", ".renviron", "pgpass.conf"} or "credential" in p.name.lower()), "reason": "Credentials, local database configuration, and authentication material are prohibited."},
    ]
    write_csv(destination, rows, ["excluded_scope", "matched_file_count", "reason"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--private-mapping", type=Path)
    parser.add_argument("--exclusion-report", type=Path)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()

    if args.prepare:
        if args.source_root is None:
            raise SystemExit("--prepare requires --source-root")
        prepare_non_lactate_s6(args.source_root.resolve())

    normalize_text_files()
    checks = expected_result_checks()
    write_expected_report(checks)
    python_rows, sql_rows = code_checks()
    write_csv(REPO / "qa/python_syntax_check.csv", python_rows, ["file", "status", "details"])
    write_csv(REPO / "qa/sql_basic_check.csv", sql_rows, ["file", "status", "details"])
    r_files = sorted(path for path in REPO.rglob("*") if path.is_file() and path.suffix.lower() == ".r")
    r_rows = (
        [{"file": path.relative_to(REPO).as_posix(), "status": "NOT_RUN", "details": "R source detected; manual parse check required."} for path in r_files]
        if r_files
        else [{"file": "N/A", "status": "NOT_APPLICABLE", "details": "No canonical final R script is included; the frozen final implementation is Python-based."}]
    )
    write_csv(REPO / "qa/r_syntax_check.csv", r_rows, ["file", "status", "details"])
    failures, allowlisted, text_files, id_column_files = security_checks()
    write_security_report(failures, allowlisted, text_files, id_column_files)

    if args.source_root and args.private_mapping:
        write_private_mapping(args.source_root.resolve(), args.private_mapping.resolve())
    if args.source_root and args.exclusion_report:
        write_exclusion_summary(args.source_root.resolve(), args.exclusion_report.resolve())

    write_public_manifest()
    failed_expected = [row for row in checks if row["status"] != "PASS"]
    failed_python = [row for row in python_rows if row["status"] != "PASS"]
    failed_sql = [row for row in sql_rows if row["status"] != "PASS"]
    if failed_expected or failed_python or failed_sql or failures:
        raise SystemExit(
            f"QA FAILED: expected={len(failed_expected)}, python={len(failed_python)}, "
            f"sql={len(failed_sql)}, security={len(failures)}"
        )
    print(
        f"QA PASS: expected={len(checks)}, python={len(python_rows)}, sql={len(sql_rows)}, "
        f"security_findings=0"
    )


if __name__ == "__main__":
    main()
