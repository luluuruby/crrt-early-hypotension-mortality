# Analysis workflow

## Scope

The public code preserves the final execution layout. It is deliberately not wrapped in a synthetic `run_all` script. Full reproduction requires authorized MIMIC-IV v3.1 access and local patient-level intermediates that cannot be distributed.

Use `python/SCI_Workflow-V2/SCI_Workflow` as the workflow root. Copy `config/database.example.env` to that directory as `.env`, populate it locally, and keep it untracked.

## Execution order

1. **Candidate cohort, CRRT T0, covariates, and outcomes**
   - `studies/crrt_early_hypotension_28d_mortality/01_extraction/versions/v1/run_extraction.py`
   - SQL scripts under the adjacent `sql/` directory are numbered in execution order.
   - T0 is reconciled from procedure-events and derived CRRT timestamps. When their absolute difference is at most 60 minutes, the procedure-events timestamp is preferred; otherwise the earlier valid ICU timestamp is used.

2. **MAP audit build and exposure inputs**
   - `studies/crrt_early_hypotension_28d_mortality/01_extraction/versions/v1_1/run_ehi_audit_build.py`
   - Creates local MAP and patient-level analysis intermediates. These files are not public outputs.

3. **Primary rescue analysis**
   - `scripts/run_rescue_go_no_go_analysis.py`
   - Constructs hourly exposure patterns, primary regression inputs, and initial aggregate outputs.

4. **Landmark and expanded-cohort dependencies**
   - `python/revision_bmc_nephrology/task1_landmark_exclusions_20260708_2223/task1_reproducible_script.py`
   - `python/revision_bmc_nephrology/task2_alternative_landmark_windows_20260708_2236/task2_reproducible_script.py`
   - `python/revision_bmc_nephrology/task3_esrd_expanded_cohort_20260708_2250/task3_reproducible_script.py`

5. **Final strict pre-T0 SOFA primary refresh**
   - `python/revision_bmc_nephrology/task6_final_strict_SOFA_refresh_20260709_2113/task6_reproducible_script.py`
   - Strict SOFA is the last `mimiciv_derived.sofa.SOFA_24hours` record with `endtime <= T0`.
   - Recreates the final primary marginal risks, modified Poisson results, Cox models, piecewise Cox models, model comparison, and calibration inputs.

6. **Final strict-SOFA sensitivity refresh**
   - `python/revision_bmc_nephrology/task7_strict_SOFA_remaining_refresh_20260709_2125/task7_reproducible_script.py`
   - Recreates alternative MAP thresholds, landmark windows, diagnosis-code-expanded cohort analyses, missing-data analyses, subgroups, and restrictions.

7. **Observed-lactate subgroup correction**
   - `python/revision_bmc_nephrology/task12_lactate_subgroup_correction_20260716_164644/run_lactate_subgroup_correction.py`
   - Uses only patients with observed pre-T0 lactate for the lactate strata; missing lactate is not silently assigned to the lower stratum.

8. **Cross-validation preprocessing audit**
   - `python/revision_bmc_nephrology/task14_cv_preprocessing_audit_20260716/cv_preprocessing_audit.py`
   - Generates local out-of-fold predictions and diagnostics. Patient-level prediction output is deliberately ignored and not distributed.

9. **Final MICE and calibration corrections**
   - `python/final_statistical_corrections/run_final_statistical_corrections.py`
   - Applies the full Model 3A covariate set to MICE, preserves the fixed cross-validation folds, and uses a single offset-intercept definition for calibration-in-the-large.
   - The script also verifies historical lineage artifacts. Some comparison inputs are non-public project intermediates and must be recreated locally; the public repository does not weaken these provenance gates.

10. **Final figures**
    - `python/publication_figures_final_20260717/rebuild_all_figures.py`
    - Generates Figures 1-4 and Supplementary Figures S1-S4 from the final source chain. Submission image files are not tracked here.

## Output comparison

Compare locally generated aggregate files with `outputs/` and run `python qa/release_qa.py`. All values must pass the gate in `docs/expected_results.md` after the stated manuscript-level rounding.
