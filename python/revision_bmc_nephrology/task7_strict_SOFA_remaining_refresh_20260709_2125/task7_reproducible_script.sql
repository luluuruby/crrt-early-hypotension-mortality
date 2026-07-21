-- Task 7 strict-SOFA remaining refresh reproducibility note
-- Main executable script: task7_reproducible_script.py
-- SOFA source: mimiciv_derived.sofa
-- Strict selection rule:

with strict_sofa as (
  select
    cohort.stay_id,
    sofa.starttime,
    sofa.endtime,
    sofa.sofa_24hours,
    row_number() over (
      partition by cohort.stay_id
      order by sofa.endtime desc, sofa.starttime desc
    ) as rn
  from task_specific_cohort cohort
  join mimiciv_derived.sofa sofa
    on sofa.stay_id = cohort.stay_id
   and sofa.endtime <= cohort.t0
)
select * from strict_sofa where rn = 1;

-- All model datasets replace sofa_pre_t0 with this selected SOFA_24hours value
-- before fitting logistic, modified Poisson, complete-case, MICE, subgroup,
-- alternative landmark-window, and expanded ESRD analyses.
