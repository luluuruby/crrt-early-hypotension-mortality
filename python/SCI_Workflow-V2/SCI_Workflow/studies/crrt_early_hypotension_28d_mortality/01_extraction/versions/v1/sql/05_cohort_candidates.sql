-- Purpose: Export row-level candidate CRRT stays before adult, ESRD, first-stay, and landmark exclusions.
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
         pe.pe_t0,
         dr.dr_t0,
         coalesce(pe.pe_t0, dr.dr_t0) as t0,
         case when pe.pe_t0 is not null then 'procedureevents' else 'derived_crrt' end as t0_source,
         dr.derived_mode_hint
  from pe
  full join dr on pe.stay_id = dr.stay_id
  where pe.stay_id is not null or dr.dr_t0 is not null
), esrd_dx as (
  select subject_id, hadm_id,
         bool_or((icd_version = 9 and btrim(icd_code) in ('5856','40391','40311','40301','40493','40492','40403','40413','V4511','V451','V560','V561','V562','V5631','V568','V4512'))
             or (icd_version = 10 and btrim(icd_code) in ('N186','I120','I132','I1311','Z992','Z4901','Z4902','Z4931','Z9115'))) as esrd_flag
  from mimiciv_hosp.diagnoses_icd
  group by subject_id, hadm_id
)
select u.subject_id,
       u.hadm_id,
       u.stay_id,
       u.pe_t0,
       u.dr_t0,
       u.t0,
       u.t0_source,
       u.derived_mode_hint,
       icu.intime,
       icu.outtime,
       adm.admittime,
       adm.dischtime,
       adm.deathtime,
       adm.hospital_expire_flag,
       pat.gender,
       pat.dod::timestamp as dod_ts,
       age.age,
       case when age.age >= 18 then 1 else 0 end as adult_flag,
       case when u.t0 >= icu.intime and u.t0 < icu.outtime then 1 else 0 end as valid_t0_in_icu,
       case when coalesce(dx.esrd_flag, false) then 1 else 0 end as esrd_flag
from unioned u
join mimiciv_icu.icustays icu on u.stay_id = icu.stay_id
left join mimiciv_hosp.admissions adm on u.hadm_id = adm.hadm_id
left join mimiciv_hosp.patients pat on u.subject_id = pat.subject_id
left join mimiciv_derived.age age on u.subject_id = age.subject_id and u.hadm_id = age.hadm_id
left join esrd_dx dx on u.subject_id = dx.subject_id and u.hadm_id = dx.hadm_id
order by u.t0;
