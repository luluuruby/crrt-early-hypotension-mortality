-- Purpose: Evaluate MAP completeness and exposure assessability during the first 6 hours after T0.
with pe as (
  select subject_id, hadm_id, stay_id, min(starttime) as pe_t0
  from mimiciv_icu.procedureevents
  where itemid = 225802 and starttime is not null
  group by subject_id, hadm_id, stay_id
), dr as (
  select icu.subject_id, icu.hadm_id, dr.stay_id,
         min(charttime) filter (where crrt_mode in ('CVVH','CVVHD','CVVHDF')) as dr_t0
  from mimiciv_derived.crrt dr
  join mimiciv_icu.icustays icu on dr.stay_id = icu.stay_id
  group by icu.subject_id, icu.hadm_id, dr.stay_id
), unioned as (
  select coalesce(pe.subject_id, dr.subject_id) as subject_id,
         coalesce(pe.hadm_id, dr.hadm_id) as hadm_id,
         coalesce(pe.stay_id, dr.stay_id) as stay_id,
         coalesce(pe.pe_t0, dr.dr_t0) as t0
  from pe full join dr on pe.stay_id = dr.stay_id
  where pe.stay_id is not null or dr.dr_t0 is not null
), enriched as (
  select u.*, icu.intime, icu.outtime, adm.deathtime, age.age,
         case when age.age >= 18 then true else false end as adult_flag,
         case when u.t0 >= icu.intime and u.t0 < icu.outtime then true else false end as valid_t0_in_icu
  from unioned u
  join mimiciv_icu.icustays icu on u.stay_id = icu.stay_id
  left join mimiciv_hosp.admissions adm on u.hadm_id = adm.hadm_id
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
  select *
  from first_only
  where outtime > t0 + interval '6 hours'
    and (deathtime is null or deathtime > t0 + interval '6 hours')
), map_06 as (
  select lb.stay_id,
         count(vs.mbp) as map_n_0_6h,
         count(distinct floor(extract(epoch from (vs.charttime - lb.t0))/3600.0)) as hour_bins_covered
  from landmark_base lb
  left join mimiciv_derived.vitalsign vs
    on vs.stay_id = lb.stay_id
   and vs.mbp is not null
   and vs.charttime >= lb.t0
   and vs.charttime < lb.t0 + interval '6 hours'
  group by lb.stay_id
), baseline_map as (
  select lb.stay_id, count(vs.mbp) as baseline_map_n
  from landmark_base lb
  left join mimiciv_derived.vitalsign vs
    on vs.stay_id = lb.stay_id
   and vs.mbp is not null
   and vs.charttime >= lb.t0 - interval '1 hour'
   and vs.charttime < lb.t0
  group by lb.stay_id
)
select metric, value
from (
  select 'landmark_base_n' as metric, count(*)::numeric as value from landmark_base
  union all select 'map_ge_1_n', count(*)::numeric from landmark_base lb left join map_06 m on lb.stay_id = m.stay_id where coalesce(m.map_n_0_6h, 0) >= 1
  union all select 'map_ge_1_pct', round(100.0 * avg(case when coalesce(m.map_n_0_6h, 0) >= 1 then 1 else 0 end), 2)::numeric from landmark_base lb left join map_06 m on lb.stay_id = m.stay_id
  union all select 'map_ge_2_n', count(*)::numeric from landmark_base lb left join map_06 m on lb.stay_id = m.stay_id where coalesce(m.map_n_0_6h, 0) >= 2
  union all select 'map_ge_2_pct', round(100.0 * avg(case when coalesce(m.map_n_0_6h, 0) >= 2 then 1 else 0 end), 2)::numeric from landmark_base lb left join map_06 m on lb.stay_id = m.stay_id
  union all select 'baseline_map_available_n', count(*)::numeric from landmark_base lb left join baseline_map b on lb.stay_id = b.stay_id where coalesce(b.baseline_map_n, 0) > 0
  union all select 'median_map_n_0_6h', percentile_disc(0.5) within group (order by coalesce(m.map_n_0_6h, 0))::numeric from landmark_base lb left join map_06 m on lb.stay_id = m.stay_id
  union all select 'median_hour_bins_covered', percentile_disc(0.5) within group (order by coalesce(m.hour_bins_covered, 0))::numeric from landmark_base lb left join map_06 m on lb.stay_id = m.stay_id
) s
order by metric;
