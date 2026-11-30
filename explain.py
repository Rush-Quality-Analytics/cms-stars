"""Analyses for the "Explain performance changes" pop-up: why a hospital's
summary score changed from the prior year to the current (predicted) year."""

import numpy as np
import pandas as pd
from scipy.stats import percentileofscore
from functools import lru_cache

import features
from app_data import main_df, what_if_df_2026, what_if_df_2027, month, year

# Measure columns used by the what-if engine in each year
WHATIF_DATA = {2026: what_if_df_2026, 2027: what_if_df_2027}

DOMAINS = ['Mortality', 'Safety of Care', 'Readmission',
           'Patient Experience', 'Timely and Effective Care']

# measure -> (label, domain), from features.py
MEASURE_INFO = {}
for _d in DOMAINS:
    for _m, _lab in zip(features.feature_dict[_d], features.feature_dict[_d + ' labels']):
        MEASURE_INFO[_m] = (_lab, _d)


# Part 4: hospitals predicted to lose one star in the predicted year because of their
# Safety of Care domain score. PROVIDER_ID is read as text and converted to the
# 'Facility ID' format, as in the data-processing code: the imputed '666666' suffix of
# VHA hospitals is replaced with their original 'F' suffix, then leading zeros are
# restored to 6 characters. Values: (star before the reduction, predicted star).
def _provider_id(p):
    p = str(p)
    if '666666' in p:
        p = p[:-6] + 'F'
    return p.zfill(6)


_reduction = pd.read_csv('dataframe_data/Hospitals_With_Star_Reduction_' + year + month + '.csv',
                         dtype={'PROVIDER_ID': str})
STAR_REDUCTION = {_provider_id(pid): (int(before), int(after)) for pid, before, after in
                  zip(_reduction['PROVIDER_ID'], _reduction['original_star'], _reduction['star_2027'])}


def _measures(yr):
    """Measures in the what-if data for a year."""
    return [c for c in WHATIF_DATA[yr].columns if c in MEASURE_INFO]


def retired_and_new(prev_yr, cur_yr):
    """Measures used in prev_yr but not cur_yr (retired), and the reverse (new)."""
    prev, cur = _measures(prev_yr), _measures(cur_yr)
    return [m for m in prev if m not in cur], [m for m in cur if m not in prev]


def _std_columns(m):
    """Standardized-score columns that hold measure m. Patient-survey measures
    were stored as star ratings before 2026 and as linear scores from 2026."""
    cols = ['std_' + m]
    if m.endswith('_LINEAR_SCORE'):
        cols.append('std_' + m.replace('_LINEAR_SCORE', '_STAR_RATING'))
    return [c for c in cols if c in main_df.columns]


def measure_history(pnum, m, first_yr, last_yr):
    """{year: standardized score} for hospital pnum and measure m, first_yr..last_yr."""
    rows = main_df[(main_df['Facility ID'] == pnum) &
                   (main_df['Release year'].between(first_yr, last_yr))]
    out = {}
    for _, r in rows.iterrows():
        vals = [r[c] for c in _std_columns(m) if pd.notna(r[c])]
        if vals:
            out[int(r['Release year'])] = float(vals[0])
    return dict(sorted(out.items()))


def _rows(pnum, measures, first_yr, last_yr):
    """One row per measure the hospital has a score on in first_yr..last_yr."""
    rows = []
    for m in measures:
        hist = measure_history(pnum, m, first_yr, last_yr)
        if not hist:
            continue
        avg = float(np.mean(list(hist.values())))
        label, domain = MEASURE_INFO[m]
        rows.append({'measure': m, 'label': label, 'domain': domain,
                     'years': list(hist.keys()), 'history': hist,
                     'average': avg, 'did_well': avg > 0})
    return rows


# A new measure counts as helping (hurting) when including it raises (lowers) the
# hospital's percentile in the measure's domain by at least this many points.
EFFECT_POINTS = 10

# Part 2: a measure must rise (improved hospital) or fall (worsened hospital) by at
# least this many points in national percentile on the measure to be included.
# Smaller moves are not treated as real improvement or worsening.
NATIONAL_POINTS = 10


def domain_percentile(pnum, domain, yr, leave_out=(), replace=()):
    """Hospital's percentile in a domain in year yr, among hospitals with a score in
    that domain. The domain is the mean of the hospital's stored standardized measure
    scores (the second standardization does not change the ranking), optionally
    leaving measures out (leave_out = [measure, ...]) or replacing the hospital's
    scores on measures (replace = [(measure, standardized score), ...])."""
    d = main_df[main_df['Release year'] == yr].set_index('Facility ID')
    if replace:
        d = d.copy()
        for m, v in replace:
            d.loc[pnum, 'std_' + m] = v
    skip = {'std_' + m for m in leave_out}
    cols = [c for c in features.feature_dict[domain + ' (std)']
            if c in d.columns and c not in skip and d[c].notna().any()]
    avg = d[cols].mean(axis=1).dropna()
    if pnum not in avg.index:
        return np.nan
    return percentileofscore(avg, avg[pnum])


def new_measure_effect(pnum, m, yr):
    """Domain percentile with and without new measure m, and whether including it
    'Helped', 'Hurt' or had 'Little effect'."""
    domain = MEASURE_INFO[m][1]
    with_m = domain_percentile(pnum, domain, yr)
    without_m = domain_percentile(pnum, domain, yr, leave_out=[m])
    change = with_m - without_m
    if pd.isna(change):
        effect = 'Little effect'
    elif change >= EFFECT_POINTS:
        effect = 'Helped'
    elif change <= -EFFECT_POINTS:
        effect = 'Hurt'
    else:
        effect = 'Little effect'
    return {'pct_with': with_m, 'pct_without': without_m, 'change': change, 'effect': effect}


def measure_set_change(pnum, prev_yr, cur_yr):
    """Part 1. Retired measures (used in prev_yr, not cur_yr), with the hospital's
    history in all years through prev_yr ('did well' = average standardized score
    above 0, i.e., better than the national average); and new measures (used in
    cur_yr, not prev_yr), with its cur_yr score and their effect on its domain
    percentile (new_measure_effect)."""
    retired, new = retired_and_new(prev_yr, cur_yr)
    first_yr = int(main_df['Release year'].min())
    new_rows = _rows(pnum, new, cur_yr, cur_yr)
    for r in new_rows:
        r.update(new_measure_effect(pnum, r['measure'], cur_yr))
    return {'retired': {'measures': retired, 'rows': _rows(pnum, retired, first_yr, prev_yr)},
            'new': {'measures': new, 'rows': new_rows}}


# ---------------------------------------------------------------------------
# Part 2: worsening of measures the hospital historically did well on
# (worsened hospitals), or improvement of measures it historically did not do
# well on (improved hospitals)
# ---------------------------------------------------------------------------
def measure_score_change(pnum, prev_yr, cur_yr, worsened):
    """Measures used in both years. For a worsened hospital: those it historically
    did well on (average standardized score, first year..prev_yr, above 0) whose
    standardized score fell from prev_yr to cur_yr. For an improved hospital: those
    it historically did not do well on (average at or below 0) whose score rose.
    Only measures whose national percentile (rounded, as shown) fell (worsened) or
    rose (improved) by NATIONAL_POINTS or more are kept.
    Effect: the hospital's cur_yr domain percentile with its actual cur_yr score vs.
    with its prev_yr standardized score kept (capped to the cur_yr range of that
    measure). 'Hurt' (worsened) if 10+ points lower; 'Helped' (improved) if 10+
    points higher; otherwise 'Little effect'."""
    first_yr = int(main_df['Release year'].min())
    prev_ms, cur_ms = _measures(prev_yr), _measures(cur_yr)
    cur_df = main_df[main_df['Release year'] == cur_yr]
    rows = []
    for m in [m for m in cur_ms if m in prev_ms]:
        hist = measure_history(pnum, m, first_yr, prev_yr)
        cur = measure_history(pnum, m, cur_yr, cur_yr)
        if prev_yr not in hist or cur_yr not in cur:
            continue
        avg = float(np.mean(list(hist.values())))
        prev_s, cur_s = hist[prev_yr], cur[cur_yr]
        if worsened and not (avg > 0 and cur_s < prev_s):
            continue
        if not worsened and not (avg <= 0 and cur_s > prev_s):
            continue
        nat_prev, nat_cur = measure_percentile(pnum, m, prev_yr), measure_percentile(pnum, m, cur_yr)
        if pd.isna(nat_prev) or pd.isna(nat_cur):
            continue
        nat_move = round(nat_cur) - round(nat_prev)
        if (-nat_move if worsened else nat_move) < NATIONAL_POINTS:
            continue
        col = 'std_' + m
        kept = float(np.clip(prev_s, cur_df[col].min(), cur_df[col].max()))
        domain = MEASURE_INFO[m][1]
        pct_kept = domain_percentile(pnum, domain, cur_yr, replace=[(m, kept)])
        pct_actual = domain_percentile(pnum, domain, cur_yr)
        change = pct_actual - pct_kept
        if worsened:
            effect = 'Hurt' if change <= -EFFECT_POINTS else 'Little effect'
        else:
            effect = 'Helped' if change >= EFFECT_POINTS else 'Little effect'
        label = MEASURE_INFO[m][0]
        rows.append({'measure': m, 'label': label, 'domain': domain, 'average': avg,
                     'prev': prev_s, 'cur': cur_s, 'kept': kept, 'pct_kept': pct_kept,
                     'nat_prev': nat_prev,
                     'nat_cur': nat_cur,
                     'pct_actual': pct_actual, 'change': change, 'effect': effect})
    return rows


# ---------------------------------------------------------------------------
# Summary-score percentile, computed the way what_if_fxn.py computes summary
# scores (standardized measures -> domain scores -> weighted summary; no star
# clustering), so that combined effects can be expressed on the summary score.
# ---------------------------------------------------------------------------
ENGINE_DOMAINS = {   # as in what_if_fxn.py (all years; measures absent in a year are skipped)
    'Mortality': ['MORT_30_AMI', 'MORT_30_CABG', 'MORT_30_COPD', 'MORT_30_HF',
                  'MORT_30_PN', 'MORT_30_STK', 'PSI_4_SURG_COMP', 'Hybrid_HWM'],
    'Readmission': ['EDAC_30_AMI', 'EDAC_30_HF', 'EDAC_30_PN', 'OP_32', 'READM_30_CABG',
                    'READM_30_COPD', 'READM_30_HIP_KNEE', 'Hybrid_HWR', 'OP_35_ADM',
                    'OP_35_ED', 'OP_36'],
    'Safety of Care': ['COMP_HIP_KNEE', 'HAI_1', 'HAI_2', 'HAI_3', 'HAI_4', 'HAI_5',
                       'HAI_6', 'PSI_90_SAFETY'],
    'Patient Experience': ['O-COMP-1', 'O-COMP-2', 'O-COMP-3', 'O-PATIENT-RATE', 'O-PATIENT-REC',
                           'H_COMP_1_LINEAR_SCORE', 'H_COMP_2_LINEAR_SCORE', 'H_COMP_3_LINEAR_SCORE',
                           'H_COMP_5_LINEAR_SCORE', 'H_COMP_6_LINEAR_SCORE', 'H_COMP_7_LINEAR_SCORE',
                           'H_CLEAN_LINEAR_SCORE', 'H_QUIET_LINEAR_SCORE', 'H_RECMND_LINEAR_SCORE',
                           'H_HSP_RATING_LINEAR_SCORE', 'H_COMP_8_LINEAR_SCORE',
                           'H_COMP_9_LINEAR_SCORE', 'H_SYMP_LINEAR_SCORE'],
    'Timely and Effective Care': ['IMM_3', 'OP_10', 'OP_13', 'OP_18B', 'SAFE_USE_OF_OPIOIDS',
                                  'OP_22', 'OP_23', 'OP_29', 'OP_8', 'SEP_1'],
}
DOMAIN_WEIGHTS = {'Mortality': 0.22, 'Readmission': 0.22, 'Safety of Care': 0.22,
                  'Patient Experience': 0.22, 'Timely and Effective Care': 0.12}
REVERSED = {'MORT_30_AMI', 'MORT_30_CABG', 'MORT_30_COPD', 'MORT_30_HF', 'MORT_30_PN', 'MORT_30_STK',
            'PSI_4_SURG_COMP', 'COMP_HIP_KNEE', 'HAI_1', 'HAI_2', 'HAI_3', 'HAI_4', 'HAI_5', 'HAI_6',
            'PSI_90_SAFETY', 'EDAC_30_AMI', 'EDAC_30_HF', 'EDAC_30_PN', 'OP_32', 'READM_30_CABG',
            'READM_30_COPD', 'READM_30_HIP_KNEE', 'Hybrid_HWR', 'Hybrid_HWM', 'OP_35_ADM', 'OP_35_ED',
            'OP_36', 'OP_22', 'OP_18B', 'OP_8', 'OP_10', 'OP_13', 'SAFE_USE_OF_OPIOIDS'}


def _z(df):
    return (df - df.mean()) / df.std(ddof=1)


@lru_cache(maxsize=None)
def engine_z(yr):
    """Standardized measure scores (higher = better) for every hospital in yr's what-if
    data, as in what_if_fxn.py. Indexed by PROVIDER_ID."""
    raw = WHATIF_DATA[yr].set_index('PROVIDER_ID')
    cols = [c for c in raw.columns if c != 'PROVIDER_ID' and raw[c].notna().sum() >= 101]
    z = _z(raw[cols].dropna(how='all'))
    flip = [c for c in cols if c in REVERSED]
    z[flip] = -z[flip]
    return z


def summary_scores(yr, pnum=None, leave_out=(), replace=()):
    """Summary scores and rated status for every hospital in yr, computed as in
    what_if_fxn.py, optionally with measures left out for all hospitals or with
    hospital pnum's standardized scores on some measures replaced
    (replace = [(measure, standardized score), ...]). Returns (summary, rated)."""
    z = engine_z(yr)
    z = z.drop(columns=[m for m in leave_out if m in z.columns])
    if replace:
        z = z.copy()
        for m, v in replace:
            z.loc[pnum, m] = v
    scores, counts = {}, {}
    for d, ms in ENGINE_DOMAINS.items():
        ms = [m for m in ms if m in z.columns]
        scores[d] = _z(z[ms].mean(axis=1))
        counts[d] = z[ms].notna().sum(axis=1)
    scores, counts = pd.DataFrame(scores), pd.DataFrame(counts)
    w = scores.notna() * pd.Series(DOMAIN_WEIGHTS)
    summary = (scores.fillna(0) * w).sum(axis=1) / w.sum(axis=1)
    enough = counts > 2
    rated = (enough.sum(axis=1) >= 3) & (enough['Mortality'] | enough['Safety of Care'])
    return summary, rated


def summary_percentile(pnum, yr, leave_out=(), replace=()):
    """Hospital's summary-score percentile among rated hospitals in yr (see summary_scores)."""
    if pnum not in engine_z(yr).index:
        return np.nan
    summary, rated = summary_scores(yr, pnum, leave_out, replace)
    s = summary[rated]
    if pnum not in s.index:
        return np.nan
    return percentileofscore(s, s[pnum])


def combined_summary_change(pnum, rows, prev_yr, cur_yr):
    """Combined effect of several measures on the hospital's cur_yr summary-score
    percentile, in percentile points. Part 2 rows (with 'kept'): actual minus the
    percentile with all of them kept at their prev_yr standardized scores (capped to
    the cur_yr range). New-measure rows: with them minus with all of them left out."""
    actual = summary_percentile(pnum, cur_yr)
    ms = [r['measure'] for r in rows]
    if 'kept' in rows[0]:
        z_prev, z_cur = engine_z(prev_yr), engine_z(cur_yr)
        rep = []
        for m in ms:
            if pnum in z_prev.index and pd.notna(z_prev.at[pnum, m]):
                rep.append((m, float(np.clip(z_prev.at[pnum, m], z_cur[m].min(), z_cur[m].max()))))
        other = summary_percentile(pnum, cur_yr, replace=rep)
    else:
        other = summary_percentile(pnum, cur_yr, leave_out=ms)
    return actual - other


def scored_measures(pnum, yr):
    """Measures used in yr on which the hospital has a score."""
    return [m for m in _measures(yr) if measure_history(pnum, m, yr, yr)]


def measure_accounting(pnum, prev_yr, cur_yr, worsened):
    """Splits every measure the hospital has a score on in cur_yr into groups that
    sum to the total: 'new' (not used in prev_yr); 'no_prev' (used in both years but
    the hospital had no prev_yr score); 'same_dir_good' / 'same_dir_poor' (moved in the
    same direction as the summary score: worsened for a worsened hospital, improved
    for an improved one; split by whether it historically did well, i.e., average
    standardized score through prev_yr above 0); 'other' (did not move that way)."""
    first_yr = int(main_df['Release year'].min())
    _, new = retired_and_new(prev_yr, cur_yr)
    counts = {'new': 0, 'no_prev': 0, 'same_dir_good': 0, 'same_dir_poor': 0, 'other': 0}
    scored = scored_measures(pnum, cur_yr)
    for m in scored:
        if m in new:
            counts['new'] += 1
            continue
        hist = measure_history(pnum, m, first_yr, prev_yr)
        if prev_yr not in hist:
            counts['no_prev'] += 1
            continue
        cur_s = measure_history(pnum, m, cur_yr, cur_yr)[cur_yr]
        moved = cur_s < hist[prev_yr] if worsened else cur_s > hist[prev_yr]
        if not moved:
            counts['other'] += 1
        elif float(np.mean(list(hist.values()))) > 0:
            counts['same_dir_good'] += 1
        else:
            counts['same_dir_poor'] += 1
    assert sum(counts.values()) == len(scored)
    counts['total'] = len(scored)
    return counts


def safety_measures(pnum, yr):
    """Safety of Care measures used in yr on which the hospital has a score."""
    return [m for m in ENGINE_DOMAINS['Safety of Care']
            if m in _measures(yr) and measure_history(pnum, m, yr, yr)]


def safety_measures_used(yr):
    """All Safety of Care measures used in yr."""
    return [m for m in ENGINE_DOMAINS['Safety of Care'] if m in _measures(yr)]


def measure_percentile(pnum, m, yr):
    """Hospital's national percentile on measure m in yr, among hospitals with a score
    on it that year (from the stored standardized scores; higher = better)."""
    d = main_df[main_df['Release year'] == yr]
    for c in _std_columns(m):
        vals = d[c].dropna()
        own = d.loc[d['Facility ID'] == pnum, c].dropna()
        if len(vals) and len(own):
            return percentileofscore(vals, own.iloc[0])
    return np.nan


# ---------------------------------------------------------------------------
# Part 3: is the change within the normal range for hospitals of similar volume?
# Same method as the "Score vs. volume" funnel plot, applied to the change from
# prev_yr to cur_yr: hospitals are ordered by volume and split into equal-size
# groups; a group's normal range is the middle 95% of its changes.
# ---------------------------------------------------------------------------
RANGE_PER_BIN, RANGE_MIN_BINS, RANGE_MAX_BINS = 50, 5, 20   # as in the funnel plot
RANGE_MIN_HOSPITALS = 30                                    # fewer -> no range


def moved_measures(pnum, prev_yr, cur_yr, worsened):
    """Measures used in both years on which the hospital's standardized score moved
    with its summary score (fell for a worsened hospital, rose for an improved one).
    Same measures as measure_accounting's 'same_dir_good' + 'same_dir_poor'."""
    out = []
    for m in [m for m in _measures(cur_yr) if m in _measures(prev_yr)]:
        p = measure_history(pnum, m, prev_yr, prev_yr)
        c = measure_history(pnum, m, cur_yr, cur_yr)
        if prev_yr in p and cur_yr in c and (c[cur_yr] < p[prev_yr] if worsened else c[cur_yr] > p[prev_yr]):
            out.append(m)
    return out


def change_range(pnum, m, prev_yr, cur_yr, den_col):
    """The hospital's change in standardized score on m (prev_yr to cur_yr) and the
    normal range of changes (2.5th-97.5th percentiles) among hospitals with similar
    cur_yr volume. None if not assessable."""
    col = 'std_' + m
    d = main_df[main_df['Release year'].isin([prev_yr, cur_yr])]
    if col not in d.columns or den_col not in d.columns:
        return None
    wide = d.pivot_table(index='Facility ID', columns='Release year', values=col)
    if prev_yr not in wide.columns or cur_yr not in wide.columns:
        return None
    den = d[d['Release year'] == cur_yr].set_index('Facility ID')[den_col]
    t = pd.DataFrame({'change': wide[cur_yr] - wide[prev_yr], 'den': den}).dropna()
    n = len(t)
    if pnum not in t.index or n < RANGE_MIN_HOSPITALS:
        return None
    n_bins = int(min(RANGE_MAX_BINS, max(RANGE_MIN_BINS, n // RANGE_PER_BIN)))
    bins = pd.qcut(t['den'].rank(method='first'), n_bins, labels=False)
    peers = t.loc[bins == bins[pnum], 'change']
    lo, hi = peers.quantile(0.025), peers.quantile(0.975)
    ch = t.at[pnum, 'change']
    return {'change': float(ch), 'lo': float(lo), 'hi': float(hi), 'within': bool(lo <= ch <= hi)}


def volume_rows(pnum, prev_yr, cur_yr, worsened, den_columns):
    """Part 3. For each measure that moved with the summary score and has a denominator
    (den_columns: measure -> [(column, label, decimals), ...]; the first is used),
    whether the hospital's change lies within the normal range for hospitals of similar
    volume. 'within' is None when no range can be set. Returns (moved, rows)."""
    moved = moved_measures(pnum, prev_yr, cur_yr, worsened)
    rows = []
    for m in moved:
        specs = [s for s in den_columns.get(m, []) if s[0] in main_df.columns]
        if not specs:
            continue
        col, lab, dec = specs[0]
        own = main_df[(main_df['Release year'] == cur_yr) & (main_df['Facility ID'] == pnum)][col].dropna()
        if own.empty:
            continue
        prev = main_df[(main_df['Release year'] == prev_yr) & (main_df['Facility ID'] == pnum)][col].dropna()
        row = {'measure': m, 'label': MEASURE_INFO[m][0], 'den_label': lab, 'den': float(own.iloc[0]),
               'den_prev': float(prev.iloc[0]) if len(prev) else np.nan,
               'change': np.nan, 'lo': np.nan, 'hi': np.nan, 'within': None, 'kept': None}
        r = change_range(pnum, m, prev_yr, cur_yr, col)
        if r:
            row.update(r)
        rows.append(row)
    return moved, rows


# ---------------------------------------------------------------------------
# Part 5: new national baseline for the infection measures (HAI_1-HAI_6). From the
# 2027 release, CMS compares each hospital's infections with the number predicted
# from 2022 national data instead of 2015 data. The effect is inferred by estimating
# each hospital's 2027 SIRs on the old (2015) baseline and recomputing percentiles.
# ---------------------------------------------------------------------------
REBASELINE_YEAR = 2027   # first release year whose infection measures use the 2022 baseline
HAI_MEASURES = ['HAI_1', 'HAI_2', 'HAI_3', 'HAI_4', 'HAI_5', 'HAI_6']


def _num(s):
    return pd.to_numeric(s, errors='coerce')


@lru_cache(maxsize=None)
def rebaseline_factors(yr):
    """For each infection measure m: (factors, median). factors: each hospital's yr
    predicted cases per unit of exposure divided by its yr-1 value (Series indexed by
    Facility ID; hospitals with predicted cases and exposure above 0 in both years).
    median: the national median of the factors. A hospital's SIR on the old baseline is
    estimated as its reported yr SIR x its factor (the median when it has none), i.e.,
    observed cases / (yr exposure x its yr-1 predicted cases per unit of exposure)."""
    out = {}
    for m in HAI_MEASURES:
        rate = {}
        for y in (yr - 1, yr):
            d = main_df[main_df['Release year'] == y].set_index('Facility ID')
            p, v = _num(d[m + '_DEN_PRED']), _num(d[m + '_DEN_VOL'])
            ok = (p > 0) & (v > 0)
            rate[y] = p[ok] / v[ok]
        f = (rate[yr] / rate[yr - 1]).dropna()
        out[m] = (f, float(f.median()))
    return out


@lru_cache(maxsize=None)
def old_baseline_z(yr):
    """Standardized measure scores (higher = better), as in engine_z, with every
    hospital's infection-measure SIRs replaced by their old-baseline estimates."""
    raw = WHATIF_DATA[yr].copy()
    fids = raw['PROVIDER_ID'].map(_provider_id)
    for m, (f, med) in rebaseline_factors(yr).items():
        if m in raw.columns:
            raw[m] = _num(raw[m]).values * fids.map(f).fillna(med).values
    raw = raw.set_index('PROVIDER_ID')
    cols = [c for c in raw.columns if raw[c].notna().sum() >= 101]
    z = _z(raw[cols].dropna(how='all'))
    flip = [c for c in cols if c in REVERSED]
    z[flip] = -z[flip]
    return z


def _domains_and_summary(z):
    """Domain scores, summary scores and rated status from standardized measure
    scores z, computed as in summary_scores."""
    scores, counts = {}, {}
    for d, ms in ENGINE_DOMAINS.items():
        ms = [m for m in ms if m in z.columns]
        scores[d] = _z(z[ms].mean(axis=1))
        counts[d] = z[ms].notna().sum(axis=1)
    scores, counts = pd.DataFrame(scores), pd.DataFrame(counts)
    w = scores.notna() * pd.Series(DOMAIN_WEIGHTS)
    summary = (scores.fillna(0) * w).sum(axis=1) / w.sum(axis=1)
    enough = counts > 2
    rated = (enough.sum(axis=1) >= 3) & (enough['Mortality'] | enough['Safety of Care'])
    return scores, summary, rated


def _safety_and_summary_pct(pnum, z):
    """Hospital's Safety of Care percentile (among hospitals with a Safety of Care
    score) and summary-score percentile (among rated hospitals) from z."""
    if pnum not in z.index:
        return np.nan, np.nan
    scores, summary, rated = _domains_and_summary(z)
    safety = scores['Safety of Care'].dropna()
    s = summary[rated]
    return (percentileofscore(safety, safety[pnum]) if pnum in safety.index else np.nan,
            percentileofscore(s, s[pnum]) if pnum in s.index else np.nan)


def rebaseline_effect(pnum, yr):
    """Part 5 for hospital pnum in yr. 'rows': one per infection measure the hospital has
    a yr score on, with observed cases (SIR x predicted, rounded), predicted cases on the
    new baseline (reported) and old baseline (estimated; 'median' True when the national
    median factor was used), and the hospital's national percentile on the measure on
    each baseline (among hospitals with a yr score on it, as in measure_percentile).
    'missing': infection measures it has no yr score on. 'safety' and 'summary':
    (old-baseline percentile, new-baseline percentile)."""
    factors = rebaseline_factors(yr)
    d = main_df[main_df['Release year'] == yr].set_index('Facility ID')
    rows, missing = [], []
    for m in HAI_MEASURES:
        if m not in _measures(yr):
            continue
        sir = _num(d[m]).dropna()
        if pnum not in sir.index:
            missing.append(m)
            continue
        f, med = factors[m]
        own_f = f.get(pnum, np.nan)
        use_median = pd.isna(own_f)
        fac = f.reindex(sir.index).fillna(med)
        old = sir * fac
        pred = float(_num(d.at[pnum, m + '_DEN_PRED']))
        rows.append({'measure': m, 'label': MEASURE_INFO[m][0],
                     'observed': round(float(sir[pnum]) * pred),
                     'pred_new': pred,
                     'pred_old': pred / (med if use_median else own_f),
                     'median': bool(use_median),
                     'nat_new': percentileofscore(-sir, -sir[pnum]),
                     'nat_old': percentileofscore(-old, -old[pnum])})
    safety_new, summary_new = _safety_and_summary_pct(pnum, engine_z(yr))
    safety_old, summary_old = _safety_and_summary_pct(pnum, old_baseline_z(yr))
    return {'rows': rows, 'missing': missing,
            'safety': (safety_old, safety_new), 'summary': (summary_old, summary_new),
            'medians': {m: med for m, (_, med) in factors.items() if m in _measures(yr)}}
