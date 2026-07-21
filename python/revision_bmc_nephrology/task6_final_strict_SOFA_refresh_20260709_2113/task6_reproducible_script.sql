-- Task 6 strict pre-T0 SOFA refresh reproducibility note
-- Main executable script: task6_reproducible_script.py
-- SOFA source: mimiciv_derived.sofa
-- endtime column available during this run: yes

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
  from final_landmark_cohort cohort
  join mimiciv_derived.sofa sofa
    on sofa.stay_id = cohort.stay_id
   and sofa.endtime <= cohort.t0
)
select *
from strict_sofa
where rn = 1;

-- Final models reuse existing Model 3A covariates and missing-data handling.
-- Only sofa_pre_t0 is replaced by strict SOFA selected with endtime <= T0.
