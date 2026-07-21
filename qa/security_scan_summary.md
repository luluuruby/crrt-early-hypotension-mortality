# Security and patient-level data scan

Overall status: **PASS**

- Text files inspected: 85
- High-risk findings: 0
- Public data files with patient identifier columns: 0
- Allowlisted environment-variable references: 8
- No row-level MIMIC-IV file, patient-level prediction, imputed patient dataset, manuscript, submission archive, credential file, private key, or local absolute path is permitted.

## Findings

- None.

## Allowlisted references

- environment-variable name only: README.md
- environment-variable name only: config/database.example.env
- environment-variable name only: python/SCI_Workflow-V2/SCI_Workflow/studies/crrt_early_hypotension_28d_mortality/01_extraction/versions/v1/run_extraction.py
- environment-variable name only: python/SCI_Workflow-V2/SCI_Workflow/studies/crrt_early_hypotension_28d_mortality/01_extraction/versions/v1_1/run_ehi_audit_build.py
- environment-variable name only: python/revision_bmc_nephrology/task1_landmark_exclusions_20260708_2223/task1_reproducible_script.py
- environment-variable name only: python/revision_bmc_nephrology/task2_alternative_landmark_windows_20260708_2236/task2_reproducible_script.py
- environment-variable name only: python/revision_bmc_nephrology/task6_final_strict_SOFA_refresh_20260709_2113/task6_reproducible_script.py
- environment-variable name only: qa/release_qa.py
