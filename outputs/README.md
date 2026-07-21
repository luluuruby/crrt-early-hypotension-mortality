# Frozen aggregate outputs

All files in this directory are non-patient-level aggregate tables or result manifests. They contain no actual `subject_id`, `hadm_id`, or `stay_id` values and no one-row-per-patient data.

`frozen_results_manifest.csv` is an unchanged copy of the final 634-row results manifest used for the release gate. Its original SHA-256 is `5e40b08a0461874edcaf7005092be0055e6120efc3fff55979b12aa79536f127`.

The old imputed-lactate subgroup rows are not included. `supplementary_table_s6_non_lactate.csv` retains only unaffected Task7 subgroup rows, while `supplementary_table_s6_lactate_observed.csv` contains the corrected observed-lactate analysis.

These outputs support code-to-manuscript consistency checks; they do not replace access to MIMIC-IV.
