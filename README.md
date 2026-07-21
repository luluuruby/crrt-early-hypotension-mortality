# Recurrent early hypotension after CRRT initiation and 28-day mortality

This repository contains the public analysis code and frozen, non-patient-level aggregate outputs for the manuscript:

> Recurrent early hypotension after continuous renal replacement therapy initiation and 28-day mortality: a MIMIC-IV landmark cohort study

## Study overview

This retrospective 6-hour landmark cohort study used MIMIC-IV v3.1 to evaluate whether the pattern of mean arterial pressure (MAP) below 65 mmHg during the first 6 hours after continuous renal replacement therapy (CRRT) initiation was associated with 28-day mortality. Exposure groups were no MAP below 65 mmHg, transient MAP below 65 mmHg in one hourly bin, and recurrent MAP below 65 mmHg in two or more hourly bins.

Recurrent MAP below 65 mmHg is interpreted as an observational prognostic marker of early hemodynamic vulnerability. It is not a causal factor, validated clinical tool, therapeutic target, or evidence for an optimal MAP target or optimal exposure window. This study does not support changing MAP targets, fluid or vasoactive therapy, net ultrafiltration, or CRRT prescriptions.

## Data source and access

The analysis requires an authorized local installation of MIMIC-IV v3.1. MIMIC-IV data cannot be redistributed through this repository. Users must independently complete the applicable PhysioNet credentialing and data-use requirements and obtain access to MIMIC-IV.

No row-level MIMIC-IV data, patient-level derived analytic data, patient identifiers, patient-level predictions, imputed patient records, database credentials, or connection strings are included. See [docs/data_access.md](docs/data_access.md).

## Repository contents

- `python/`: the frozen Python and SQL execution layout used for cohort construction, primary analyses, strict pre-T0 SOFA replacement, sensitivity analyses, final statistical corrections, and figure generation.
- `outputs/`: frozen aggregate tables and a 634-row results provenance manifest. These files contain no patient-level rows or identifiers.
- `figures/source_data/`: aggregate source data for Figures 1-4 and Supplementary Figures S1-S4. Submission figure files are not included.
- `docs/`: workflow, data-access, variable-definition, source-selection, and expected-results documentation.
- `environment/`: the final Python environment and package versions. The final correction pipeline did not use R.
- `config/`: a credential-free database configuration example.
- `qa/`: reproducibility, syntax, security, privacy, and file-manifest checks.

The final frozen implementation is Python-based. No canonical final R analysis script was identified in the frozen source chain; the R environment record is therefore marked not applicable. Historical R scripts that were superseded by the strict-SOFA Python refresh are intentionally excluded.

## Reproducibility scope

There are two supported scopes:

1. **Aggregate verification:** the included aggregate files can be checked against the manuscript values without MIMIC-IV access.
2. **Full analytic reproduction:** users with authorized MIMIC-IV v3.1 access can execute the code in the documented order to recreate the local row-level intermediates and then the aggregate outputs.

Full reproduction is not one-click. Several scripts intentionally depend on local MIMIC-derived intermediate datasets that cannot be distributed. Their required fields and execution order are documented in [docs/analysis_workflow.md](docs/analysis_workflow.md). The repository does not claim full reproducibility without MIMIC-IV access.

## Software requirements

The final corrected analyses used Python 3.13.12 with pandas 2.3.3, NumPy 2.4.4, statsmodels 0.14.6, SciPy 1.17.1, lifelines 0.30.3, Matplotlib 3.10.8, Pillow 12.2.0, psycopg 3.3.3, and patsy 1.0.2. Exact environment files are under `environment/`.

PostgreSQL access is required for cohort construction and strict pre-T0 SOFA queries. The code uses the `mimiciv_icu`, `mimiciv_hosp`, and `mimiciv_derived` schemas.

## Configure database access

Copy `config/database.example.env` to the workflow root as `.env`, replace every placeholder locally, and never commit the resulting file. The code reads `DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER`, and `DB_PASSWORD`. Alternatively, set these variables in the process environment.

## Analysis workflow

The verified execution order is described in [docs/analysis_workflow.md](docs/analysis_workflow.md). In summary:

1. Build the CRRT candidate cohort and reconcile T0.
2. Build MAP-derived hourly exposure variables and patient-level analytic intermediates locally.
3. Run the primary rescue analysis.
4. Run landmark, alternative-window, and diagnosis-code-expanded cohort modules.
5. Apply strict pre-T0 SOFA using the last `SOFA_24hours` record with `endtime <= T0` and rerun the final primary and sensitivity outputs.
6. Run the observed-lactate subgroup correction, cross-validation audit, and final MICE/calibration correction.
7. Generate figures from the final source chain.

## Expected main aggregate results

The release gate requires, after manuscript-level rounding:

- Final cohort: 2,034 patients and 1,126 deaths by 28 days.
- Exposure groups: 924 no MAP below 65 mmHg, 401 transient, and 709 recurrent; deaths were 405, 226, and 495.
- Adjusted marginal risks: 48.9%, 56.2%, and 64.1%.
- Adjusted risk differences versus no MAP below 65 mmHg: +7.3 and +15.2 percentage points.
- Modified Poisson adjusted risk ratios: 1.18 (95% CI 1.06-1.32) and 1.32 (1.19-1.45).
- Fully adjusted Cox hazard ratios: 1.27 (1.08-1.50) and 1.81 (1.56-2.10).
- Strict pre-T0 SOFA missingness in the final cohort: 9/2,034.

The complete gate is in [docs/expected_results.md](docs/expected_results.md), and the machine-readable provenance is in `outputs/frozen_results_manifest.csv`.

## Data-sharing restrictions

The aggregate outputs are provided only to verify that authorized local execution reproduces the reported results. They cannot be used to reconstruct patient trajectories. MIMIC-IV inputs and patient-level derivatives must remain in the user's authorized local environment.

## AI-assisted tools disclosure

During manuscript preparation and revision, the authors used ChatGPT for English-language editing and code-development assistance. No row-level MIMIC-IV data, patient-level derived analytic data, restricted database content, database credentials, protected health information, or identifiable patient information were provided to the tool. All variable definitions, code execution, statistical outputs, and clinical interpretations were independently reviewed and verified by the authors, who take full responsibility for the final content.

## Citation and contact

Use `CITATION.cff` to cite this repository. For questions, contact Lu Liu at `luluuruby@gmail.com`.

No software license has been selected for this frozen release. This is a non-blocking administrative item for the authors to decide.
