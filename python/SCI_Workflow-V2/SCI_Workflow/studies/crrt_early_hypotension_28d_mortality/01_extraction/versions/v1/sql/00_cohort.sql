-- Study: crrt_early_hypotension_28d_mortality
-- Stage: extraction v1
-- Purpose: Generate the core final landmark cohort with key exposure fields.
-- Notes:
-- 1. Candidate stays are defined as the union of procedureevents itemid 225802 and derived CRRT rows with eligible modes.
-- 2. T0 uses procedureevents.starttime when available and falls back to the earliest eligible derived CRRT charttime otherwise.
-- 3. ESRD and chronic dialysis exclusions use explicit diagnosis codes from the index hospitalization.
-- 4. This SQL returns the core cohort. The exported cohort_main.csv is further enriched with nearest laboratory and support variables during the extraction run.

with pe as (
  select subject_id, hadm_id, stay_id, min(starttime) as pe_t0
  from mimiciv_icu.procedureevents
  where itemid = 225802 and starttime is not null
  group by subject_id, hadm_id, stay_id
), dr as (
  select icu.subject_id, icu.hadm_id, dr.stay_id,
         min(charttime) filter (where crrt_mode in ('CVVH','CVVHD','CVVHDF')) as dr_t0,
         min(crrt_mode) filter (where crrt_mode in ('CVVH','CVVHD','CVVHDF')) as derived_mode_hint
  from mimiciv_derived.crrt dr
  join mimiciv_icu.icustays icu on dr.stay_id = icu.stay_id
  group by icu.subject_id, icu.hadm_id, dr.stay_id
), unioned as (
  select coalesce(pe.subject_id, dr.subject_id) as subject_id,
         coalesce(pe.hadm_id, dr.hadm_id) as hadm_id,
         coalesce(pe.stay_id, dr.stay_id) as stay_id,
         coalesce(pe.pe_t0, dr.dr_t0) as t0,
         case when pe.pe_t0 is not null then 'procedureevents' else 'derived_crrt' end as t0_source,
         dr.derived_mode_hint
  from pe
  full join dr on pe.stay_id = dr.stay_id
  where pe.stay_id is not null or dr.dr_t0 is not null
), enriched as (
  select u.*, icu.intime, icu.outtime, adm.admittime, adm.dischtime, adm.deathtime, adm.hospital_expire_flag,
         pat.gender, pat.dod::timestamp as dod_ts, age.age,
         case when age.age >= 18 then true else false end as adult_flag,
         case when u.t0 >= icu.intime and u.t0 < icu.outtime then true else false end as valid_t0_in_icu
  from unioned u
  join mimiciv_icu.icustays icu on u.stay_id = icu.stay_id
  left join mimiciv_hosp.admissions adm on u.hadm_id = adm.hadm_id
  left join mimiciv_hosp.patients pat on u.subject_id = pat.subject_id
  left join mimiciv_derived.age age on u.subject_id = age.subject_id and u.hadm_id = age.hadm_id
), esrd_dx as (
  select subject_id, hadm_id,
         bool_or((icd_version = 9 and btrim(icd_code) in ('5856','40391','40311','40301','40493','40492','40403','40413','V4511','V451','V560','V561','V562','V5631','V568','V4512'))
             or (icd_version = 10 and btrim(icd_code) in ('N186','I120','I132','I1311','Z992','Z4901','Z4902','Z4931','Z9115'))) as esrd_flag
  from mimiciv_hosp.diagnoses_icd
  group by subject_id, hadm_id
), eligible as (
  select e.*
  from enriched e
  left join esrd_dx dx on e.subject_id = dx.subject_id and e.hadm_id = dx.hadm_id
  where e.adult_flag and e.valid_t0_in_icu and not coalesce(dx.esrd_flag, false)
), first_only as (
  select * from (
    select *, row_number() over (partition by subject_id order by t0, stay_id) as rn
    from eligible
  ) x where rn = 1
), landmark_base as (
  select *, t0 + interval '6 hours' as landmark_time
  from first_only
  where outtime > t0 + interval '6 hours'
    and (deathtime is null or deathtime > t0 + interval '6 hours')
), map_06 as (
  select lb.stay_id,
         count(vs.mbp) as map_measurement_count_0_6h,
         count(distinct floor(extract(epoch from (vs.charttime - lb.t0))/3600.0)) as map_hour_bin_coverage_0_6h,
         min(vs.mbp) as min_map_0_6h,
         max(case when vs.mbp < 65 then 1 else 0 end) as early_hypotension,
         max(case when vs.mbp < 60 then 1 else 0 end) as early_hypotension_map60
  from landmark_base lb
  left join mimiciv_derived.vitalsign vs
    on vs.stay_id = lb.stay_id
   and vs.mbp is not null
   and vs.charttime >= lb.t0
   and vs.charttime < lb.t0 + interval '6 hours'
  group by lb.stay_id
)
select lb.subject_id,
       lb.hadm_id,
       lb.stay_id,
       lb.t0,
       lb.landmark_time,
       lb.t0_source,
       lb.derived_mode_hint,
       round(lb.age::numeric, 3) as age,
       lb.gender,
       ma.map_measurement_count_0_6h,
       ma.map_hour_bin_coverage_0_6h,
       ma.min_map_0_6h,
       coalesce(ma.early_hypotension, 0) as early_hypotension,
       coalesce(ma.early_hypotension_map60, 0) as early_hypotension_map60,
       case when lb.hospital_expire_flag = 1 then 1 else 0 end as in_hospital_mortality,
       case when coalesce(lb.deathtime, lb.dod_ts) is not null and coalesce(lb.deathtime, lb.dod_ts) < lb.t0 + interval '28 days' then 1 else 0 end as day_28_mortality,
       round((extract(epoch from (lb.outtime - lb.intime))/86400.0)::numeric, 3) as icu_length_of_stay_days,
       round((extract(epoch from (lb.dischtime - lb.admittime))/86400.0)::numeric, 3) as hospital_length_of_stay_days
from landmark_base lb
join map_06 ma on lb.stay_id = ma.stay_id and ma.map_measurement_count_0_6h > 0
order by lb.t0;
