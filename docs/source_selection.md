# Frozen source selection

The public release was selected from explicit manifests and QA records, not file timestamps.

## Canonical chain

- The final aggregate manifest contains 634 rows: 511 `FINAL_FROZEN`, 104 `FINAL_CORRECTED`, 18 `FINAL_RETAINED_NUMERICALLY_IDENTICAL`, and 1 `LOCKED_UNAFFECTED_BY_STRICT_SOFA`.
- Task11 corrected one scope/transcription error in the earlier lock: strict pre-T0 SOFA missingness is 9/2,034 in the final landmark cohort, not 17/2,115 from the pre-landmark cohort.
- Task12 replaces the old lactate subgroup split with an observed-lactate analysis.
- The final statistical correction replaces the older MICE and calibration outputs and supplies the corrected Figure 4 and Supplementary Figure S2 source data.
- The final Figure 2 source is the Task14 synchronized source.
- The July 2026 figure builder uses these corrected sources for Figures 1-4 and Supplementary Figures S1-S4.

`outputs/frozen_results_manifest.csv` is an unchanged public copy of the final aggregate manifest. Its source SHA-256 is `5e40b08a0461874edcaf7005092be0055e6120efc3fff55979b12aa79536f127`.

## Explicit exclusions

- Earlier result locks containing superseded effect estimates, SOFA missingness scope, MICE results, calibration definitions, or lactate subgroup values.
- Patient-level extraction and analysis outputs, including fixed-fold prediction records.
- Manuscripts, supplementary Word files, reviewer responses, submission archives, internal audit renderings, and local path manifests.
- Historical figure images and submission-format figures.

The code layout is retained when it is required for dependency resolution. Historical constants used only for comparison inside frozen QA logic are not public result selections.
