-- Purpose: List ESRD and chronic dialysis diagnosis codes observed in candidate CRRT hospitalizations.
select dx.icd_version,
       btrim(dx.icd_code) as icd_code,
       di.long_title,
       count(*) as n_candidate_hadm
from mimiciv_hosp.diagnoses_icd dx
join mimiciv_hosp.d_icd_diagnoses di
  on dx.icd_version = di.icd_version and dx.icd_code = di.icd_code
join (
  select distinct hadm_id
  from (
    with pe as (
      select hadm_id, stay_id, min(starttime) as pe_t0
      from mimiciv_icu.procedureevents
      where itemid = 225802 and starttime is not null
      group by hadm_id, stay_id
    ), dr as (
      select icu.hadm_id, dr.stay_id,
             min(charttime) filter (where crrt_mode in ('CVVH','CVVHD','CVVHDF')) as dr_t0
      from mimiciv_derived.crrt dr
      join mimiciv_icu.icustays icu on dr.stay_id = icu.stay_id
      group by icu.hadm_id, dr.stay_id
    )
    select coalesce(pe.hadm_id, dr.hadm_id) as hadm_id
    from pe
    full join dr on pe.stay_id = dr.stay_id
    where pe.stay_id is not null or dr.dr_t0 is not null
  ) s
) c on dx.hadm_id = c.hadm_id
where (dx.icd_version = 9 and btrim(dx.icd_code) in ('5856','40391','40311','40301','40493','40492','40403','40413','V4511','V451','V560','V561','V562','V5631','V568','V4512'))
   or (dx.icd_version = 10 and btrim(dx.icd_code) in ('N186','I120','I132','I1311','Z992','Z4901','Z4902','Z4931','Z9115'))
group by dx.icd_version, btrim(dx.icd_code), di.long_title
order by n_candidate_hadm desc, dx.icd_version, icd_code;
