from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg

PE_ITEMIDS = (225802, 225803, 225809)
STRICT_ESRD_CODES_9 = ('5856','V4511','V451','V560','V561','V562','V5631','V568','V4512')
STRICT_ESRD_CODES_10 = ('N186','Z992','Z4901','Z4902','Z4931','Z9115')
CONSERVATIVE_ESRD_CODES_9 = STRICT_ESRD_CODES_9 + ('40391','40311','40301','40493','40492','40403','40413')
CONSERVATIVE_ESRD_CODES_10 = STRICT_ESRD_CODES_10 + ('I120','I132','I1311')
ROOT = Path.cwd()
OUT = ROOT / 'studies' / 'crrt_early_hypotension_28d_mortality' / '01_extraction' / 'versions' / 'v1' / 'outputs'
OUT.mkdir(parents=True, exist_ok=True)


def load_env(path: Path) -> dict[str, str]:
    vals = {}
    if not path.exists():
        return vals
    for raw in path.read_text(encoding='utf-8').splitlines():
        line = raw.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        k, v = line.split('=', 1)
        vals[k.strip()] = v.strip()
    return vals


def conninfo() -> str:
    env = {**load_env(ROOT / '.env'), **os.environ}
    return (
        f"host={env['DB_HOST']} port={env['DB_PORT']} dbname={env['DB_NAME']} "
        f"user={env['DB_USER']} password={env['DB_PASSWORD']}"
    )


def read_sql(conn, sql: str, params=None) -> pd.DataFrame:
    return pd.read_sql_query(sql, conn, params=params)


def to_dt(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    for col in cols:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col])
    return df


def qlist(vals: tuple[str, ...]) -> str:
    return ', '.join(f"'{v}'" for v in vals)


CANDIDATE_SQL = f"""
with pe as (
  select subject_id, hadm_id, stay_id, min(starttime) as pe_t0
  from mimiciv_icu.procedureevents
  where itemid in {PE_ITEMIDS} and starttime is not null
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
         pe.pe_t0, dr.dr_t0, dr.derived_mode_hint
  from pe
  full join dr on pe.stay_id = dr.stay_id
  where pe.stay_id is not null or dr.dr_t0 is not null
), esrd_dx as (
  select subject_id, hadm_id,
         bool_or((icd_version = 9 and btrim(icd_code) in ({qlist(STRICT_ESRD_CODES_9)})) or (icd_version = 10 and btrim(icd_code) in ({qlist(STRICT_ESRD_CODES_10)}))) as esrd_flag_strict,
         bool_or((icd_version = 9 and btrim(icd_code) in ({qlist(CONSERVATIVE_ESRD_CODES_9)})) or (icd_version = 10 and btrim(icd_code) in ({qlist(CONSERVATIVE_ESRD_CODES_10)}))) as esrd_flag_conservative
  from mimiciv_hosp.diagnoses_icd
  group by subject_id, hadm_id
)
select u.subject_id, u.hadm_id, u.stay_id, u.pe_t0, u.dr_t0, u.derived_mode_hint,
       icu.intime, icu.outtime, adm.admittime, adm.dischtime, adm.deathtime, adm.hospital_expire_flag,
       pat.gender, pat.dod::timestamp as dod_ts, age.age,
       coalesce(dx.esrd_flag_strict, false) as esrd_flag_strict,
       coalesce(dx.esrd_flag_conservative, false) as esrd_flag_conservative
from unioned u
join mimiciv_icu.icustays icu on u.stay_id = icu.stay_id
left join mimiciv_hosp.admissions adm on u.hadm_id = adm.hadm_id
left join mimiciv_hosp.patients pat on u.subject_id = pat.subject_id
left join mimiciv_derived.age age on u.subject_id = age.subject_id and u.hadm_id = age.hadm_id
left join esrd_dx dx on u.subject_id = dx.subject_id and u.hadm_id = dx.hadm_id
order by coalesce(u.pe_t0, u.dr_t0), u.stay_id
"""


def reconcile_t0(df: pd.DataFrame) -> pd.DataFrame:
    out = to_dt(df.copy(), ['pe_t0','dr_t0','intime','outtime','admittime','dischtime','deathtime','dod_ts'])
    out['adult_flag'] = (out['age'] >= 18).fillna(False).astype(int)
    out['pe_t0_valid_in_icu'] = out['pe_t0'].notna() & (out['pe_t0'] >= out['intime']) & (out['pe_t0'] < out['outtime'])
    out['dr_t0_valid_in_icu'] = out['dr_t0'].notna() & (out['dr_t0'] >= out['intime']) & (out['dr_t0'] < out['outtime'])
    out['has_both_valid_t0_sources'] = (out['pe_t0_valid_in_icu'] & out['dr_t0_valid_in_icu']).astype(int)
    diff = (out['dr_t0'] - out['pe_t0']).dt.total_seconds() / 60.0
    out['t0_discordance_minutes'] = diff
    out['t0_abs_discordance_minutes'] = diff.abs()
    out['t0_current_rule'] = out['pe_t0'].where(out['pe_t0_valid_in_icu'], out['dr_t0'].where(out['dr_t0_valid_in_icu']))
    out['t0_earliest'] = out[['pe_t0','dr_t0']].min(axis=1)
    recon, source, rule = [], [], []
    for row in out.itertuples(index=False):
        pe_valid = bool(row.pe_t0_valid_in_icu)
        dr_valid = bool(row.dr_t0_valid_in_icu)
        if pe_valid and not dr_valid:
            recon.append(row.pe_t0); source.append('procedureevents'); rule.append('procedureevents_only')
        elif dr_valid and not pe_valid:
            recon.append(row.dr_t0); source.append('derived_crrt'); rule.append('derived_only')
        elif pe_valid and dr_valid:
            if row.t0_abs_discordance_minutes <= 60:
                recon.append(row.pe_t0); source.append('procedureevents'); rule.append('prefer_procedureevents_within_60m')
            else:
                chosen = min(row.pe_t0, row.dr_t0)
                recon.append(chosen)
                source.append('procedureevents' if chosen == row.pe_t0 else 'derived_crrt')
                rule.append('earliest_of_discordant_sources_gt60m')
        else:
            recon.append(pd.NaT); source.append('missing_or_invalid'); rule.append('invalid_t0')
    out['t0'] = pd.to_datetime(recon)
    out['t0_reconciled_source'] = source
    out['t0_reconciliation_rule'] = rule
    out['invalid_t0_flag'] = out['t0'].isna().astype(int)
    out['t0_discordance_gt_5m_flag'] = (out['t0_abs_discordance_minutes'].fillna(0) > 5).astype(int)
    out['t0_discordance_gt_60m_flag'] = (out['t0_abs_discordance_minutes'].fillna(0) > 60).astype(int)
    out['t0_discordance_gt_360m_flag'] = (out['t0_abs_discordance_minutes'].fillna(0) > 360).astype(int)
    out['t0_discordance_gt_1440m_flag'] = (out['t0_abs_discordance_minutes'].fillna(0) > 1440).astype(int)
    return out


def filter_version(df: pd.DataFrame, esrd_col: str) -> pd.DataFrame:
    x = df[(df['adult_flag'] == 1) & (df['invalid_t0_flag'] == 0) & (~df[esrd_col])].copy()
    x = x.sort_values(['subject_id','t0','stay_id'])
    x['first_subject_rank'] = x.groupby('subject_id').cumcount() + 1
    x = x[x['first_subject_rank'] == 1].copy()
    x['landmark_time'] = x['t0'] + pd.Timedelta(hours=6)
    x['icu_past_6h'] = (x['outtime'] > x['landmark_time']).astype(int)
    x['alive_past_6h'] = (x['deathtime'].isna() | (x['deathtime'] > x['landmark_time'])).astype(int)
    x = x[(x['icu_past_6h'] == 1) & (x['alive_past_6h'] == 1)].copy()
    return x

def last_before(df: pd.DataFrame, id_col: str, time_col: str, value_col: str, out_name: str) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=[id_col, out_name])
    temp = df.sort_values([id_col, time_col]).groupby(id_col).tail(1)
    return temp[[id_col, value_col]].rename(columns={value_col: out_name})


def median_before(df: pd.DataFrame, id_col: str, value_col: str, out_name: str) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=[id_col, out_name])
    return df.groupby(id_col)[value_col].median().reset_index().rename(columns={value_col: out_name})


def enrich(base: pd.DataFrame, union_base: pd.DataFrame, vitals: pd.DataFrame, sofa: pd.DataFrame, vent: pd.DataFrame, vaso: pd.DataFrame, bg: pd.DataFrame, chem: pd.DataFrame, uo: pd.DataFrame, charlson: pd.DataFrame, sepsis: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cohort = base.merge(charlson.drop_duplicates('hadm_id'), on='hadm_id', how='left')
    cohort['charlson_comorbidity_index'] = cohort['charlson_comorbidity_index'].fillna(0).astype(int)
    if sepsis.empty:
        sepsis_pre_t0 = pd.DataFrame(columns=['stay_id', 'sepsis_flag'])
    else:
        sp = sepsis.merge(union_base[['stay_id','t0']].drop_duplicates('stay_id'), on='stay_id', how='inner')
        sp = to_dt(sp, ['suspected_infection_time', 'sofa_time', 't0'])
        sp['sepsis3_bool'] = sp['sepsis3'].fillna(False).astype(bool)
        sp = sp[
            sp['sepsis3_bool']
            & (sp['suspected_infection_time'] <= sp['t0'])
            & (sp['sofa_time'] <= sp['t0'])
        ]
        sepsis_pre_t0 = sp[['stay_id']].drop_duplicates().assign(sepsis_flag=1)
    cohort = cohort.merge(sepsis_pre_t0, on='stay_id', how='left')
    cohort['sepsis_flag'] = cohort['sepsis_flag'].fillna(0).astype(int)

    vit = vitals.merge(union_base[['stay_id','t0']].drop_duplicates('stay_id'), on='stay_id', how='inner')
    win06 = vit[(vit['charttime'] >= vit['t0']) & (vit['charttime'] < vit['t0'] + pd.Timedelta(hours=6))].copy()
    win06['hour_bin'] = np.floor((win06['charttime'] - win06['t0']).dt.total_seconds() / 3600.0).astype(int)
    map06 = win06.groupby('stay_id').agg(
        map_measurement_count_0_6h=('mbp','size'),
        min_map_0_6h=('mbp','min'),
        map_hour_bin_coverage_0_6h=('hour_bin','nunique'),
        early_hypotension=('mbp', lambda s: int((s < 65).any())),
        early_hypotension_map60=('mbp', lambda s: int((s < 60).any())),
    ).reset_index()
    pre1h = vit[(vit['charttime'] >= vit['t0'] - pd.Timedelta(hours=1)) & (vit['charttime'] < vit['t0'])].copy()
    baseline_last = last_before(pre1h, 'stay_id', 'charttime', 'mbp', 'baseline_map_last')
    baseline_median = median_before(pre1h, 'stay_id', 'mbp', 'baseline_map_median')

    sofa_all = sofa.merge(union_base[['stay_id','t0']].drop_duplicates('stay_id'), on='stay_id', how='inner')
    sofa_all = sofa_all[sofa_all['starttime'] < sofa_all['t0']]
    sofa_last = last_before(sofa_all, 'stay_id', 'starttime', 'sofa_24hours', 'sofa_pre_t0')

    if vent.empty:
        vent_flag = pd.DataFrame(columns=['stay_id','invasive_ventilation_pre_t0'])
    else:
        v = vent.merge(union_base[['stay_id','t0']].drop_duplicates('stay_id'), on='stay_id', how='inner')
        v['endtime_filled'] = v['endtime'].fillna(v['t0'])
        v = v[v['ventilation_status'].str.lower().str.startswith('invasive', na=False)]
        v = v[(v['starttime'] < v['t0']) & (v['endtime_filled'] > v['t0'] - pd.Timedelta(hours=6))]
        vent_flag = v[['stay_id']].drop_duplicates().assign(invasive_ventilation_pre_t0=1)

    if vaso.empty:
        vaso_flag = pd.DataFrame(columns=['stay_id','baseline_vasopressor_use'])
    else:
        drug_cols = ['dopamine','epinephrine','norepinephrine','phenylephrine','vasopressin','dobutamine','milrinone']
        va = vaso.merge(union_base[['stay_id','t0']].drop_duplicates('stay_id'), on='stay_id', how='inner')
        va['endtime_filled'] = va['endtime'].fillna(va['t0'])
        va['any_vaso'] = va[drug_cols].fillna(0).ne(0).any(axis=1)
        va = va[(va['starttime'] < va['t0']) & (va['endtime_filled'] > va['t0'] - pd.Timedelta(hours=6)) & va['any_vaso']]
        vaso_flag = va[['stay_id']].drop_duplicates().assign(baseline_vasopressor_use=1)

    if bg.empty:
        bg_last = pd.DataFrame(columns=['hadm_id','lactate_pre_t0','ph_pre_t0','bicarbonate_pre_t0'])
    else:
        b = bg.merge(union_base[['hadm_id','t0']].drop_duplicates('hadm_id'), on='hadm_id', how='inner')
        b = b[(b['charttime'] < b['t0']) & (b['charttime'] >= b['t0'] - pd.Timedelta(hours=24))].sort_values(['hadm_id','charttime'])
        bg_last = pd.DataFrame({'hadm_id': union_base['hadm_id'].drop_duplicates()})
        for src, dst in [('lactate','lactate_pre_t0'),('ph','ph_pre_t0'),('bicarbonate','bicarbonate_pre_t0')]:
            tmp = last_before(b[b[src].notna()], 'hadm_id', 'charttime', src, dst)
            bg_last = bg_last.merge(tmp, on='hadm_id', how='left')

    if chem.empty:
        chem_last = pd.DataFrame(columns=['hadm_id','creatinine_pre_t0','bun_pre_t0'])
    else:
        c = chem.merge(union_base[['hadm_id','t0']].drop_duplicates('hadm_id'), on='hadm_id', how='inner')
        c = c[(c['charttime'] < c['t0']) & (c['charttime'] >= c['t0'] - pd.Timedelta(hours=24))].sort_values(['hadm_id','charttime'])
        chem_last = pd.DataFrame({'hadm_id': union_base['hadm_id'].drop_duplicates()})
        for src, dst in [('creatinine','creatinine_pre_t0'),('bun','bun_pre_t0')]:
            tmp = last_before(c[c[src].notna()], 'hadm_id', 'charttime', src, dst)
            chem_last = chem_last.merge(tmp, on='hadm_id', how='left')

    if uo.empty:
        uo_sum = pd.DataFrame(columns=['stay_id','urine_output_pre_t0_24h'])
        uo_negative = pd.DataFrame(columns=['stay_id','urine_output_pre_t0_24h'])
    else:
        u = uo.merge(union_base[['stay_id','t0']].drop_duplicates('stay_id'), on='stay_id', how='inner')
        u = u[(u['charttime'] < u['t0']) & (u['charttime'] >= u['t0'] - pd.Timedelta(hours=24))]
        uo_sum = u.groupby('stay_id', as_index=False)['urineoutput'].sum().rename(columns={'urineoutput':'urine_output_pre_t0_24h'})
        uo_negative = uo_sum[uo_sum['urine_output_pre_t0_24h'] < 0].copy()
        uo_sum.loc[uo_sum['urine_output_pre_t0_24h'] < 0, 'urine_output_pre_t0_24h'] = np.nan

    cohort = cohort.merge(map06, on='stay_id', how='left').merge(baseline_last, on='stay_id', how='left').merge(baseline_median, on='stay_id', how='left').merge(sofa_last, on='stay_id', how='left').merge(vent_flag, on='stay_id', how='left').merge(vaso_flag, on='stay_id', how='left').merge(bg_last, on='hadm_id', how='left').merge(chem_last, on='hadm_id', how='left').merge(uo_sum, on='stay_id', how='left')
    cohort = cohort[cohort['map_measurement_count_0_6h'].fillna(0) > 0].copy()
    for col in ['map_measurement_count_0_6h','map_hour_bin_coverage_0_6h','early_hypotension','early_hypotension_map60']:
        cohort[col] = cohort[col].fillna(0).astype(int)
    cohort['baseline_vasopressor_use'] = cohort['baseline_vasopressor_use'].fillna(0).astype(int)
    cohort['invasive_ventilation_pre_t0'] = cohort['invasive_ventilation_pre_t0'].fillna(0).astype(int)
    cohort['in_hospital_mortality'] = cohort['hospital_expire_flag'].fillna(0).astype(int)
    death_time = cohort['deathtime'].where(cohort['deathtime'].notna(), cohort['dod_ts'])
    cohort['death_time_used'] = death_time
    cohort['day_28_mortality'] = (death_time.notna() & (death_time < cohort['t0'] + pd.Timedelta(days=28))).astype(int)
    cohort['icu_length_of_stay_days'] = (cohort['outtime'] - cohort['intime']).dt.total_seconds() / 86400.0
    cohort['hospital_length_of_stay_days_raw'] = (cohort['dischtime'] - cohort['admittime']).dt.total_seconds() / 86400.0
    cohort['relative_hypotension_20pct'] = np.where(cohort['baseline_map_last'].notna() & cohort['min_map_0_6h'].notna(), (cohort['min_map_0_6h'] <= 0.8 * cohort['baseline_map_last']).astype(int), np.nan)
    return cohort, uo_negative


def build_survival(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    x = df.copy()
    precise = x['deathtime']
    precise_event = precise.notna() & (precise >= x['landmark_time']) & (precise < x['t0'] + pd.Timedelta(days=28))
    date_only_28d = (x['day_28_mortality'] == 1) & precise.isna() & x['dod_ts'].notna()
    x['death_time_precise_for_survival'] = precise
    x['cox_event_observed_precise'] = precise_event.astype(int)
    x['cox_date_only_28d_flag'] = date_only_28d.astype(int)
    x['cox_analysis_time_days'] = np.where(precise_event, (precise - x['landmark_time']).dt.total_seconds() / 86400.0, 28 - 6/24)
    surv = x[x['cox_date_only_28d_flag'] == 0].copy()
    excl = x[x['cox_date_only_28d_flag'] == 1].copy()
    return surv, excl


def cohort_cols() -> list[str]:
    return ['subject_id','hadm_id','stay_id','pe_t0','dr_t0','t0_current_rule','t0_earliest','t0','landmark_time','t0_discordance_minutes','t0_abs_discordance_minutes','t0_reconciled_source','t0_reconciliation_rule','t0_discordance_gt_60m_flag','derived_mode_hint','age','gender','charlson_comorbidity_index','sepsis_flag','baseline_map_last','baseline_map_median','min_map_0_6h','map_measurement_count_0_6h','map_hour_bin_coverage_0_6h','early_hypotension','early_hypotension_map60','relative_hypotension_20pct','sofa_pre_t0','baseline_vasopressor_use','invasive_ventilation_pre_t0','lactate_pre_t0','ph_pre_t0','bicarbonate_pre_t0','creatinine_pre_t0','bun_pre_t0','urine_output_pre_t0_24h','in_hospital_mortality','day_28_mortality','death_time_used','icu_length_of_stay_days','deathtime','dod_ts','hospital_length_of_stay_days_raw','outtime','dischtime']

def stage_counts(cand: pd.DataFrame, cohort: pd.DataFrame, version: str, esrd_col: str) -> pd.DataFrame:
    adult_valid = cand[(cand['adult_flag'] == 1) & (cand['invalid_t0_flag'] == 0)]
    after_esrd = adult_valid[~adult_valid[esrd_col]].copy()
    after_esrd = after_esrd.sort_values(['subject_id','t0','stay_id'])
    after_esrd['rank'] = after_esrd.groupby('subject_id').cumcount() + 1
    first_only = after_esrd[after_esrd['rank'] == 1].copy()
    landmark = first_only.copy()
    landmark['landmark_time'] = landmark['t0'] + pd.Timedelta(hours=6)
    landmark = landmark[(landmark['outtime'] > landmark['landmark_time']) & (landmark['deathtime'].isna() | (landmark['deathtime'] > landmark['landmark_time']))]
    return pd.DataFrame([
        (version, 'candidate_union', len(cand)),
        (version, 'adult_and_valid_t0', len(adult_valid)),
        (version, f'after_{version}_esrd_exclusion', len(after_esrd)),
        (version, 'first_eligible_stay_per_subject', len(first_only)),
        (version, 'landmark_base_icu_and_alive_past_6h', len(landmark)),
        (version, 'final_with_map_in_0_6h', len(cohort)),
    ], columns=['cohort_version','stage','n'])


def map_rows(cohort: pd.DataFrame, landmark_n: int, version: str) -> pd.DataFrame:
    return pd.DataFrame([
        (version, 'landmark_base_n', landmark_n),
        (version, 'map_ge_1_n', int((cohort['map_measurement_count_0_6h'] >= 1).sum())),
        (version, 'map_ge_1_pct', round(100 * int((cohort['map_measurement_count_0_6h'] >= 1).sum()) / max(landmark_n, 1), 2)),
        (version, 'map_ge_2_n', int((cohort['map_measurement_count_0_6h'] >= 2).sum())),
        (version, 'map_ge_2_pct', round(100 * int((cohort['map_measurement_count_0_6h'] >= 2).sum()) / max(landmark_n, 1), 2)),
        (version, 'hour_bins_ge_3_n', int((cohort['map_hour_bin_coverage_0_6h'] >= 3).sum())),
        (version, 'hour_bins_ge_3_pct', round(100 * int((cohort['map_hour_bin_coverage_0_6h'] >= 3).sum()) / max(landmark_n, 1), 2)),
        (version, 'hour_bins_eq_6_n', int((cohort['map_hour_bin_coverage_0_6h'] == 6).sum())),
        (version, 'hour_bins_eq_6_pct', round(100 * int((cohort['map_hour_bin_coverage_0_6h'] == 6).sum()) / max(landmark_n, 1), 2)),
        (version, 'baseline_map_available_n', int(cohort['baseline_map_last'].notna().sum())),
        (version, 'median_map_n_0_6h', float(cohort['map_measurement_count_0_6h'].median())),
        (version, 'median_hour_bins_covered', float(cohort['map_hour_bin_coverage_0_6h'].median())),
    ], columns=['cohort_version','metric','value'])


def main() -> None:
    conn = psycopg.connect(conninfo())
    try:
        cand = reconcile_t0(read_sql(conn, CANDIDATE_SQL))
        cand.to_csv(OUT / 'cohort_candidates.csv', index=False)

        strict_base = filter_version(cand, 'esrd_flag_strict')
        conservative_base = filter_version(cand, 'esrd_flag_conservative')
        union_base = pd.concat([strict_base, conservative_base], ignore_index=True).drop_duplicates('stay_id')
        stays = union_base['stay_id'].astype(int).tolist()
        hadms = union_base['hadm_id'].astype(int).tolist()

        vitals = to_dt(read_sql(conn, 'select stay_id, charttime, mbp from mimiciv_derived.vitalsign where stay_id = any(%(s)s) and mbp is not null', {'s': stays}), ['charttime'])
        sofa = to_dt(read_sql(conn, 'select stay_id, starttime, sofa_24hours from mimiciv_derived.sofa where stay_id = any(%(s)s)', {'s': stays}), ['starttime'])
        vent = to_dt(read_sql(conn, 'select stay_id, starttime, endtime, ventilation_status from mimiciv_derived.ventilation where stay_id = any(%(s)s)', {'s': stays}), ['starttime','endtime'])
        vaso = to_dt(read_sql(conn, 'select stay_id, starttime, endtime, dopamine, epinephrine, norepinephrine, phenylephrine, vasopressin, dobutamine, milrinone from mimiciv_derived.vasoactive_agent where stay_id = any(%(s)s)', {'s': stays}), ['starttime','endtime'])
        bg = to_dt(read_sql(conn, 'select hadm_id, charttime, lactate, ph, bicarbonate from mimiciv_derived.bg where hadm_id = any(%(h)s)', {'h': hadms}), ['charttime'])
        chem = to_dt(read_sql(conn, 'select hadm_id, charttime, creatinine, bun from mimiciv_derived.chemistry where hadm_id = any(%(h)s)', {'h': hadms}), ['charttime'])
        uo = to_dt(read_sql(conn, 'select stay_id, charttime, urineoutput from mimiciv_derived.urine_output where stay_id = any(%(s)s)', {'s': stays}), ['charttime'])
        charlson = read_sql(conn, 'select hadm_id, charlson_comorbidity_index from mimiciv_derived.charlson where hadm_id = any(%(h)s)', {'h': hadms})
        sepsis = to_dt(
            read_sql(
                conn,
                'select stay_id, suspected_infection_time, sofa_time, sepsis3 from mimiciv_derived.sepsis3 where stay_id = any(%(s)s)',
                {'s': stays},
            ),
            ['suspected_infection_time','sofa_time'],
        )

        strict_raw, uo_neg = enrich(strict_base, union_base, vitals, sofa, vent, vaso, bg, chem, uo, charlson, sepsis)
        cons_raw, _ = enrich(conservative_base, union_base, vitals, sofa, vent, vaso, bg, chem, uo, charlson, sepsis)
        strict = strict_raw[cohort_cols()].copy()
        cons = cons_raw[cohort_cols()].copy()
        strict_surv, strict_surv_excl = build_survival(strict_raw)
        cons_surv, cons_surv_excl = build_survival(cons_raw)

        strict_final = strict.drop(columns=['hospital_length_of_stay_days_raw'])
        cons_final = cons.drop(columns=['hospital_length_of_stay_days_raw'])
        strict_final.to_csv(OUT / 'cohort_main.csv', index=False)
        cons_final.to_csv(OUT / 'cohort_main_conservative_esrd.csv', index=False)
        strict_surv.to_csv(OUT / 'cohort_time_to_event.csv', index=False)
        strict_surv_excl.to_csv(OUT / 'cohort_time_to_event_exclusions.csv', index=False)
        cons_surv.to_csv(OUT / 'cohort_time_to_event_conservative_esrd.csv', index=False)
        cons_surv_excl.to_csv(OUT / 'cohort_time_to_event_conservative_exclusions.csv', index=False)

        strict_stage = stage_counts(cand, strict_raw, 'strict', 'esrd_flag_strict')
        cons_stage = stage_counts(cand, cons_raw, 'conservative', 'esrd_flag_conservative')
        strict_landmark_n = int(strict_stage.loc[strict_stage['stage'] == 'landmark_base_icu_and_alive_past_6h', 'n'].iloc[0])
        cons_landmark_n = int(cons_stage.loc[cons_stage['stage'] == 'landmark_base_icu_and_alive_past_6h', 'n'].iloc[0])
        pd.concat([strict_stage, cons_stage], ignore_index=True).to_csv(OUT / 'rrt_stage_counts.csv', index=False)
        pd.concat([map_rows(strict_raw, strict_landmark_n, 'strict'), map_rows(cons_raw, cons_landmark_n, 'conservative')], ignore_index=True).to_csv(OUT / 'map_completeness.csv', index=False)
        pd.concat([
            strict_raw.groupby(['early_hypotension','day_28_mortality']).size().reset_index(name='n').assign(cohort_version='strict'),
            cons_raw.groupby(['early_hypotension','day_28_mortality']).size().reset_index(name='n').assign(cohort_version='conservative'),
        ], ignore_index=True).to_csv(OUT / 'event_counts_2x2.csv', index=False)

        both_strict = strict_raw[strict_raw['has_both_valid_t0_sources'] == 1].copy()
        both_strict[['stay_id','pe_t0','dr_t0','t0_discordance_minutes','t0_abs_discordance_minutes','t0','t0_reconciled_source','t0_reconciliation_rule']].rename(columns={'t0':'reconciled_t0','t0_reconciled_source':'reconciled_source','t0_reconciliation_rule':'reconciliation_rule'}).to_csv(OUT / 't0_conflict_review.csv', index=False)
        pd.DataFrame([
            ('strict_final_overlap_with_both_valid_sources', len(both_strict)),
            ('strict_final_abs_diff_gt_5m', int((both_strict['t0_abs_discordance_minutes'] > 5).sum())),
            ('strict_final_abs_diff_gt_60m', int((both_strict['t0_abs_discordance_minutes'] > 60).sum())),
            ('strict_final_abs_diff_gt_360m', int((both_strict['t0_abs_discordance_minutes'] > 360).sum())),
            ('strict_final_abs_diff_gt_1440m', int((both_strict['t0_abs_discordance_minutes'] > 1440).sum())),
        ], columns=['metric','n']).to_csv(OUT / 't0_discordance_summary.csv', index=False)
        strict_raw.groupby(['t0_reconciled_source','early_hypotension']).size().reset_index(name='n').to_csv(OUT / 't0_source_by_exposure.csv', index=False)

        pd.DataFrame({
            'variable': strict_final.columns,
            'missing_n': [int(strict_final[c].isna().sum()) for c in strict_final.columns],
            'missing_pct': [round(float(strict_final[c].isna().mean() * 100), 2) for c in strict_final.columns],
        }).to_csv(OUT / 'missingness_summary.csv', index=False)

        strict_raw[(strict_raw['hospital_length_of_stay_days_raw'] < strict_raw['icu_length_of_stay_days']) | ((strict_raw['dischtime'] - strict_raw['outtime']).dt.total_seconds() / 3600.0 < 0)][['subject_id','hadm_id','stay_id','admittime','dischtime','intime','outtime','hospital_length_of_stay_days_raw','icu_length_of_stay_days']].to_csv(OUT / 'hospital_los_audit.csv', index=False)
        pd.DataFrame([
            ('invalid_t0_excluded', int(cand['invalid_t0_flag'].sum())),
            ('strict_esrd_excluded', int(((cand['adult_flag'] == 1) & (cand['invalid_t0_flag'] == 0) & cand['esrd_flag_strict']).sum())),
            ('conservative_esrd_excluded', int(((cand['adult_flag'] == 1) & (cand['invalid_t0_flag'] == 0) & cand['esrd_flag_conservative']).sum())),
            ('strict_non_first_subject_stay_excluded', int(strict_stage.loc[strict_stage['stage'] == 'after_strict_esrd_exclusion', 'n'].iloc[0] - strict_stage.loc[strict_stage['stage'] == 'first_eligible_stay_per_subject', 'n'].iloc[0])),
            ('conservative_non_first_subject_stay_excluded', int(cons_stage.loc[cons_stage['stage'] == 'after_conservative_esrd_exclusion', 'n'].iloc[0] - cons_stage.loc[cons_stage['stage'] == 'first_eligible_stay_per_subject', 'n'].iloc[0])),
            ('strict_icu_or_death_before_6h_excluded', int(strict_stage.loc[strict_stage['stage'] == 'first_eligible_stay_per_subject', 'n'].iloc[0] - strict_stage.loc[strict_stage['stage'] == 'landmark_base_icu_and_alive_past_6h', 'n'].iloc[0])),
            ('conservative_icu_or_death_before_6h_excluded', int(cons_stage.loc[cons_stage['stage'] == 'first_eligible_stay_per_subject', 'n'].iloc[0] - cons_stage.loc[cons_stage['stage'] == 'landmark_base_icu_and_alive_past_6h', 'n'].iloc[0])),
            ('strict_no_map_in_0_6h_excluded', int(strict_stage.loc[strict_stage['stage'] == 'landmark_base_icu_and_alive_past_6h', 'n'].iloc[0] - strict_stage.loc[strict_stage['stage'] == 'final_with_map_in_0_6h', 'n'].iloc[0])),
            ('conservative_no_map_in_0_6h_excluded', int(cons_stage.loc[cons_stage['stage'] == 'landmark_base_icu_and_alive_past_6h', 'n'].iloc[0] - cons_stage.loc[cons_stage['stage'] == 'final_with_map_in_0_6h', 'n'].iloc[0])),
        ], columns=['reason','n']).to_csv(OUT / 'flow_exclusion_reasons.csv', index=False)
        pd.DataFrame([
            ('strict', int(((cand['adult_flag'] == 1) & (cand['invalid_t0_flag'] == 0)).sum()), int(((cand['adult_flag'] == 1) & (cand['invalid_t0_flag'] == 0) & cand['esrd_flag_strict']).sum()), len(strict_raw)),
            ('conservative', int(((cand['adult_flag'] == 1) & (cand['invalid_t0_flag'] == 0)).sum()), int(((cand['adult_flag'] == 1) & (cand['invalid_t0_flag'] == 0) & cand['esrd_flag_conservative']).sum()), len(cons_raw)),
        ], columns=['esrd_version','adult_valid_candidates','esrd_excluded','final_with_map']).to_csv(OUT / 'esrd_exclusion_compare.csv', index=False)
        uo_neg.to_csv(OUT / 'urine_output_negative_values.csv', index=False)

        dx = read_sql(conn, f"select dx.hadm_id, dx.icd_version, btrim(dx.icd_code) as icd_code, di.long_title from mimiciv_hosp.diagnoses_icd dx join mimiciv_hosp.d_icd_diagnoses di on dx.icd_version = di.icd_version and dx.icd_code = di.icd_code where dx.hadm_id = any(%(h)s) and ((dx.icd_version = 9 and btrim(dx.icd_code) in ({qlist(CONSERVATIVE_ESRD_CODES_9)})) or (dx.icd_version = 10 and btrim(dx.icd_code) in ({qlist(CONSERVATIVE_ESRD_CODES_10)})))", {'h': cand['hadm_id'].dropna().astype(int).unique().tolist()})
        if not dx.empty:
            dx['code_set'] = np.where(((dx['icd_version'] == 9) & dx['icd_code'].isin(STRICT_ESRD_CODES_9)) | ((dx['icd_version'] == 10) & dx['icd_code'].isin(STRICT_ESRD_CODES_10)), 'strict', 'conservative_only')
            dx.groupby(['icd_version','icd_code','long_title','code_set']).size().reset_index(name='n_candidate_hadm').sort_values(['n_candidate_hadm','icd_version','icd_code'], ascending=[False,True,True]).to_csv(OUT / 'esrd_candidate_codes.csv', index=False)
        else:
            pd.DataFrame(columns=['icd_version','icd_code','long_title','code_set','n_candidate_hadm']).to_csv(OUT / 'esrd_candidate_codes.csv', index=False)

        print('candidate_rows', len(cand))
        print('strict_final_rows', len(strict_raw))
        print('conservative_final_rows', len(cons_raw))
        print('strict_survival_rows', len(strict_surv))
        print('strict_survival_excluded_rows', len(strict_surv_excl))
    finally:
        conn.close()


if __name__ == '__main__':
    main()


