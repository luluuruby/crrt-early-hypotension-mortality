# Variable dictionary

| Variable | Definition |
| --- | --- |
| `t0` | Reconciled CRRT initiation time. Procedure-events time is preferred when the two candidate sources differ by no more than 60 minutes; otherwise the earlier valid ICU time is used. |
| `landmark_time` | `t0 + 6 hours` for the primary analysis. |
| `pattern_low65_hourly` | Three-level exposure: 0 affected hourly bins = no MAP below 65 mmHg; 1 affected bin = transient; 2-6 affected bins = recurrent. |
| `day_28_mortality` | Death by 28 days after T0; time-to-event follow-up begins at the 6-hour landmark for landmark-eligible patients. |
| `sofa_pre_t0` | Last available `SOFA_24hours` value whose `endtime <= t0`. |
| `baseline_map_last` | Nearest valid MAP before T0 according to the implemented extraction window. |
| `baseline_min_map_pre1h` | Minimum MAP during the hour before T0. |
| `baseline_vasopressor_use` | Vasoactive-agent exposure before or active at T0 according to the implemented overlap rule. |
| `baseline_max_norepinephrine_dose_pre_t0_6h` | Maximum norepinephrine-equivalent rate overlapping the 6 hours before T0, in mcg/kg/min. |
| `lactate_pre_t0` | Last observed lactate before T0 within the implemented extraction window. |
| `sepsis_flag` | Sepsis definition requiring the relevant infection/SOFA timing at or before T0. |
| `esrd_chronic_dialysis_dx` | Hospitalization-level diagnosis-code indicator used in the expanded-cohort sensitivity analysis; it does not establish timestamped maintenance-dialysis status. |

The complete Model 3A adjustment set is age, sex, Charlson comorbidity index, invasive ventilation, sepsis, lactate, pH, creatinine, urine output, strict pre-T0 SOFA, nearest baseline MAP, pre-T0 MAP nadir, baseline vasoactive-agent use, and maximum pre-T0 norepinephrine dose.
