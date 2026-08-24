# Recurrent early hypotension after CRRT initiation and 28-day mortality

Analysis code for the study:

> Recurrent early hypotension after continuous renal replacement therapy initiation and 28-day mortality: a MIMIC-IV landmark cohort study

## Contents

- `analysis.py` reproduces the primary adjusted marginal risks, modified Poisson risk ratios, Cox models, and piecewise Cox sensitivity analysis.
- `results/core_results.csv` contains the frozen aggregate results reported by the study.
- `requirements.txt` records the Python packages used for the final analysis.

## Data

The study used MIMIC-IV v3.1. MIMIC-IV data and patient-level derived datasets cannot be redistributed through GitHub. Researchers must obtain their own authorized access from PhysioNet and prepare the analytic cohort locally.

No patient-level data, identifiers, credentials, connection settings, or imputed patient records are included in this repository.

## Input

`analysis.py` expects a local CSV containing one row per patient in the final 6-hour landmark cohort. Required variables are (`sepsis_flag` encodes strict pre-T0 sepsis):

`pattern_low65_hourly`, `day_28_mortality`, `duration_days_from_landmark`, `event_28d_after_landmark`, `age`, `gender_male`, `charlson_comorbidity_index`, `invasive_ventilation_pre_t0`, `sepsis_flag`, `lactate_pre_t0`, `ph_pre_t0`, `creatinine_pre_t0`, `urine_output_pre_t0_24h`, `sofa_pre_t0`, `baseline_map_last`, `baseline_min_map_pre1h`, `baseline_vasopressor_use`, and `baseline_max_norepinephrine_dose_pre_t0_6h`.

The exposure is encoded as 0 = no MAP below 65 mmHg, 1 = transient MAP below 65 mmHg in one hourly bin, and 2 = recurrent MAP below 65 mmHg in two or more hourly bins. `sofa_pre_t0` must use the last `SOFA_24hours` record with `endtime <= CRRT initiation`.

## Run

```bash
python -m pip install -r requirements.txt
python analysis.py --input /path/to/analytic_cohort.csv --output reproduced_results
```

The script verifies the frozen cohort size, event count, exposure-group counts, and strict pre-initiation SOFA missingness before fitting the models.

## Expected cohort

- Final landmark cohort: 2,034 patients
- Deaths by 28 days: 1,126
- Exposure groups: 924 no MAP below 65 mmHg, 401 transient, and 709 recurrent

The public repository is intentionally limited to the analysis needed for the paper and its core aggregate results.
