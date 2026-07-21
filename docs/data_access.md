# Data access and restrictions

## MIMIC-IV

This study used MIMIC-IV v3.1. MIMIC-IV is a credentialed PhysioNet resource and cannot be redistributed through this repository. Users must obtain access independently and comply with all applicable training, credentialing, and data-use requirements.

## Required database schemas

The code queries tables from:

- `mimiciv_icu`
- `mimiciv_hosp`
- `mimiciv_derived`

PostgreSQL connection settings are read from local environment variables. Only placeholders are provided in `config/database.example.env`.

## Files not distributed

The following are intentionally absent:

- Raw MIMIC-IV tables or exports.
- Patient-level cohort, MAP, covariate, or outcome files.
- Actual `subject_id`, `hadm_id`, or `stay_id` values.
- Patient-level model matrices, predictions, cross-validation outputs, bootstrap outputs, or imputed datasets.
- Database credentials, hostnames, connection strings, tokens, private keys, and personal local paths.
- Manuscripts, supplementary Word files, reviewer correspondence, submission archives, and internal audit workspaces.

Users performing a full reproduction must keep all generated patient-level intermediates inside their authorized local environment and outside version control.
