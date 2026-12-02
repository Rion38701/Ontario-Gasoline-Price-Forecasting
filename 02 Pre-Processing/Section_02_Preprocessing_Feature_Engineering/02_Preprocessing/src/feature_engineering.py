"""Temporal, reproducible forecasting feature construction for Ontario gasoline prices.

Research project: News-Augmented Hybrid Machine Learning Framework for Regional
Gasoline Price Forecasting. MENG-4040-0NA, Fall 2026.
Authors: Rion Rodrigues and Daud Adhami.

Inputs: Section 01 processed government records; no synthetic observational data.
Outputs: Ontario-only and EIA-augmented, next-week supervised learning datasets.
All transformations retain historical missingness and enforce weekly time ordering.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from hashlib import sha256
from pathlib import Path
import json
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


CUTOFF = pd.Timestamp('2026-11-30')
ONTARIO_PRICE = 'Price_cad_cents_per_litre'
US_PRICE = 'Price_usd_per_gallon'

# Preserves separate Ontario market levels; none of the Ontario output prices
# is substituted by an EIA price or currency-converted without an FX record.
REGIONS = [
    'United States',
    'East Coast (PADD 1)',
    'Midwest (PADD 2)',
    'Gulf Coast (PADD 3)',
    'Rocky Mountain (PADD 4)',
    'West Coast (PADD 5)',
]
REGION_CODES = {
    'United States': 'US',
    'East Coast (PADD 1)': 'East_Coast',
    'Midwest (PADD 2)': 'Midwest',
    'Gulf Coast (PADD 3)': 'Gulf_Coast',
    'Rocky Mountain (PADD 4)': 'Rocky_Mountain',
    'West Coast (PADD 5)': 'West_Coast',
}

ONTARIO_FEATURES = [
    'Price_current', 'Price_lag_1', 'Price_lag_2', 'Price_lag_4',
    'Price_lag_8', 'Trailing_mean_4', 'Trailing_mean_8',
    'Trailing_std_4', 'Change_1wk', 'Change_4wk',
    'Week_sin', 'Week_cos',
]
EIA_FEATURES = [
    f'EIA_{code}_{feat}'
    for code in REGION_CODES.values()
    for feat in ('lag_1', 'change_1wk_lag_1', 'change_4wk_lag_1')
]
BASE_COLUMNS = ['Week_Monday', 'Target_Week', 'Market', 'Target_next_week']


@dataclass(frozen=True)
class Setup:
    cutoff: str = '2026-11-30'
    train_fraction: float = 0.70
    validation_fraction: float = 0.15
    min_joint_weeks: int = 52


def sha256_file(path: Path) -> str:
    digest = sha256()
    with Path(path).open('rb') as fh:
        for chunk in iter(lambda: fh.read(2 ** 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def locate_section01_data(project_root: Path) -> tuple[Path, Path]:
    """Find both Section 01 outputs, including nested user project layouts.

    Never silently choose between multiple source snapshots.
    """
    root = Path(project_root).resolve()
    on_name = 'ontario_regular_gasoline_weekly.csv'
    us_name = 'eia_us_regional_regular_gasoline_weekly.csv'
    candidate_pairs = []
    for on in root.rglob(on_name):
        if any(s in on.parts for s in ('.ipynb_checkpoints', '__pycache__', '.git')):
            continue
        us = on.parent / us_name
        if us.is_file():
            candidate_pairs.append((on.resolve(), us.resolve()))
    if not candidate_pairs:
        raise FileNotFoundError(
            'Section 01 processed CSV files could not be located beneath '\
            + str(root) + '. Expected files with names '\
            + on_name + ' and ' + us_name + ' in the same data/processed directory. '
            'Execute Section 01 on official source records first.'
        )
    if len(candidate_pairs) > 1:
        raise ValueError('Several Section 01 output pairs were found. '
                         'Select a unique, verified snapshot before processing:\n' +
                         '\n'.join(str(x[0].parent) for x in candidate_pairs))
    return candidate_pairs[0]


def _validated_dates(frame: pd.DataFrame, columns: list[str], source: str) -> pd.DataFrame:
    absent = set(columns) - set(frame.columns)
    if absent:
        raise ValueError(f'{source}: Missing columns {sorted(absent)}; found {list(frame.columns)}')
    copy = frame.copy()
    copy['Week_Monday'] = pd.to_datetime(copy['Week_Monday'], errors='coerce').dt.normalize()
    if copy['Week_Monday'].isna().any():
        raise ValueError(f'{source}: Missing or unparseable Week_Monday values.')
    if (copy['Week_Monday'].dt.weekday != 0).any():
        raise ValueError(f'{source}: Week_Monday values must be Mondays.')
    copy = copy.loc[copy['Week_Monday'] <= CUTOFF].copy()
    return copy


def prepare_ontario_features(ontario: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Create next-week targets on a complete weekly calendar for each city.

    Missing weeks remain NaN; no forward fill, interpolation, or zero imputation.
    Therefore shift(-1) never skips a missing calendar week to make an incorrect
    multi-week target appear to be a one-week target.
    """
    df = _validated_dates(ontario,
          ['Week_Monday', 'Market', 'Market_Type', ONTARIO_PRICE], 'Ontario')
    df['Market'] = df['Market'].astype(str).str.strip()
    df = df.loc[df['Market_Type'].astype(str).str.casefold() == 'city'].copy()
    if df.empty:
        raise ValueError('Ontario source has no city-level observations; check Section 01 Market_Type.')
    df[ONTARIO_PRICE] = pd.to_numeric(df[ONTARIO_PRICE], errors='coerce')
    invalid = df[ONTARIO_PRICE].isna() | ~df[ONTARIO_PRICE].between(0.01, 500)
    if invalid.any():
        raise ValueError('Section 01 Ontario data contain invalid/nonpositive city prices.')
    # Source may provide several survey dates within one Monday-anchored week.
    dup_count = int(df.duplicated(['Week_Monday', 'Market']).sum())
    df = df.groupby(['Week_Monday','Market'], as_index=False)[ONTARIO_PRICE].mean()
    pieces, series_meta = [], []
    for market, part in df.groupby('Market', sort=True):
        ts = part.set_index('Week_Monday')[ONTARIO_PRICE].sort_index()
        complete_weeks = pd.date_range(ts.index.min(), ts.index.max(), freq='W-MON')
        table = ts.reindex(complete_weeks).to_frame('Price_current')
        table.index.name = 'Week_Monday'
        table['Market'] = market
        for lag in (1, 2, 4, 8):
            table[f'Price_lag_{lag}'] = table['Price_current'].shift(lag)
        for window in (4, 8):
            table[f'Trailing_mean_{window}'] = table['Price_current'].rolling(window, min_periods=window).mean()
        table['Trailing_std_4'] = table['Price_current'].rolling(4, min_periods=4).std()
        table['Change_1wk'] = table['Price_current'].div(table['Price_lag_1']).sub(1)
        table['Change_4wk'] = table['Price_current'].div(table['Price_lag_4']).sub(1)
        iso_week = table.index.isocalendar().week.to_numpy(dtype=float)
        table['Week_sin'] = np.sin(2 * np.pi * iso_week / 53)
        table['Week_cos'] = np.cos(2 * np.pi * iso_week / 53)
        table['Target_next_week'] = table['Price_current'].shift(-1)
        table['Target_Week'] = table.index + pd.Timedelta(days=7)
        series_meta.append({
            'Market': market, 'First_observed_week': ts.index.min(),
            'Last_observed_week': ts.index.max(),
            'Observed_weeks': int(ts.notna().sum()),
            'Calendar_weeks': int(len(complete_weeks)),
            'Missing_calendar_weeks': int(table['Price_current'].isna().sum()),
        })
        pieces.append(table.reset_index())
    all_calendar = pd.concat(pieces, ignore_index=True).sort_values(['Market','Week_Monday'])
    valid = all_calendar.dropna(subset=ONTARIO_FEATURES + ['Target_next_week']).copy()
    valid = valid.loc[valid['Target_Week'] <= CUTOFF].copy()
    if valid.empty:
        raise ValueError('No Ontario observations have full lag history and a valid next-week target.')
    if valid.duplicated(['Week_Monday', 'Market']).any():
        raise AssertionError('Duplicate model-ready market-weeks.')
    if not (valid['Target_Week'] == valid['Week_Monday'] + pd.Timedelta(days=7)).all():
        raise AssertionError('Target is not exactly one calendar week ahead.')
    meta = {
        'input_rows_city': int(len(df)),
        'city_markets': int(df['Market'].nunique()),
        'source_duplicate_city_weeks_averaged': dup_count,
        'weekly_calendar_rows': int(len(all_calendar)),
        'full_history_feature_rows': int(len(valid)),
        'dropped_rows_insufficient_history_or_missing_target': int(len(all_calendar)-len(valid)),
        'coverage_by_market': pd.DataFrame(series_meta),
    }
    return valid.reset_index(drop=True), meta


def prepare_eia_features(eia: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Lag every U.S. covariate by at least one weekly observation.

    At Ontario forecast origin t, use EIA week t-1 or earlier only. If
    publication-time metadata are not supplied, this is a conservative weekly
    date convention, not proof of real-time availability for every publication.
    """
    df = _validated_dates(eia,
          ['Week_Monday', 'Region', US_PRICE], 'EIA')
    df['Region'] = df['Region'].astype(str).str.strip()
    df[US_PRICE] = pd.to_numeric(df[US_PRICE], errors='coerce')
    bad = df[US_PRICE].isna() | ~df[US_PRICE].between(0.01, 15)
    if bad.any():
        raise ValueError('Section 01 EIA data contain invalid/nonpositive regional prices.')
    df = df.loc[df['Region'].isin(REGIONS)].copy()
    missing_regions = sorted(set(REGIONS) - set(df['Region']))
    if missing_regions:
        raise ValueError('Missing official EIA regions: ' + str(missing_regions))
    duplicates = df.duplicated(['Week_Monday','Region'])
    if duplicates.any():
        raise ValueError('Duplicate EIA Region/Week_Monday records; investigate source.')
    wide = df.pivot(index='Week_Monday', columns='Region', values=US_PRICE).sort_index()
    full_weeks = pd.date_range(wide.index.min(), wide.index.max(), freq='W-MON')
    wide = wide.reindex(full_weeks)
    table = pd.DataFrame(index=wide.index)
    table.index.name = 'Week_Monday'
    for region in REGIONS:
        code = REGION_CODES[region]
        price = wide[region]
        # Already lagged by one calendar week at the prediction origin.
        table[f'EIA_{code}_lag_1'] = price.shift(1)
        table[f'EIA_{code}_change_1wk_lag_1'] = price.shift(1).div(price.shift(2)).sub(1)
        table[f'EIA_{code}_change_4wk_lag_1'] = price.shift(1).div(price.shift(5)).sub(1)
    table = table.reset_index()
    meta = {'regions': REGIONS, 'first_calendar_week': str(full_weeks.min().date()),
            'last_calendar_week': str(full_weeks.max().date()),
            'complete_region_feature_weeks': int(table[EIA_FEATURES].notna().all(axis=1).sum()),
            'calendar_weeks': int(len(table))}
    return table, meta


def build_model_frames(ontario: pd.DataFrame, eia: pd.DataFrame, setup: Setup = Setup()):
    if setup.cutoff != CUTOFF.strftime('%Y-%m-%d'):
        raise ValueError('A modified cutoff requires a separately reviewed research snapshot.')
    base, on_meta = prepare_ontario_features(ontario)
    us, us_meta = prepare_eia_features(eia)
    joint = base.merge(us, on='Week_Monday', how='left', validate='many_to_one')
    aligned = joint.dropna(subset=EIA_FEATURES).copy()
    aligned = aligned.sort_values(['Target_Week','Market']).reset_index(drop=True)
    if aligned.empty:
        raise ValueError('No matched observations exist after lagging the EIA features.')
    shared_weeks = int(aligned['Target_Week'].nunique())
    if shared_weeks < setup.min_joint_weeks:
        raise ValueError(f'Only {shared_weeks} matched target weeks; minimum is {setup.min_joint_weeks}.')
    # Paired models use the SAME market-weeks. Ontario-only full is supplementary.
    base_aligned = aligned[BASE_COLUMNS + ONTARIO_FEATURES].copy()
    extended = aligned[BASE_COLUMNS + ONTARIO_FEATURES + EIA_FEATURES].copy()
    full = base[BASE_COLUMNS + ONTARIO_FEATURES].sort_values(['Target_Week','Market']).reset_index(drop=True)
    keys = ['Week_Monday','Target_Week','Market','Target_next_week']
    if not base_aligned[keys].equals(extended[keys]):
        raise AssertionError('Paired model observation keys/targets differ.')
    coverage = aligned.groupby('Market')['Target_Week'].agg(['count','min','max']).reset_index()
    meta = {
        'ontario': on_meta,
        'eia': us_meta,
        'full_ontario_rows': int(len(full)),
        'paired_rows': int(len(extended)),
        'paired_target_weeks': shared_weeks,
        'retention_fraction_ontario_in_paired': round(len(extended)/len(full), 6),
        'paired_coverage_by_market': coverage,
    }
    return full, base_aligned, extended, meta


def temporal_cutoffs(df: pd.DataFrame, setup: Setup = Setup()) -> tuple[pd.Timestamp, pd.Timestamp]:
    dates = pd.DatetimeIndex(sorted(pd.to_datetime(df['Target_Week']).unique()))
    n = len(dates)
    if n < setup.min_joint_weeks:
        raise ValueError(f'At least {setup.min_joint_weeks} distinct target weeks are needed; got {n}')
    if not (0 < setup.train_fraction < 1 and 0 < setup.validation_fraction < 1):
        raise ValueError('Train and validation fractions must be between 0 and 1.')
    n_train = int(np.floor(n * setup.train_fraction))
    n_val = int(np.floor(n * setup.validation_fraction))
    n_test = n - n_train - n_val
    if min(n_train,n_val,n_test) < 4:
        raise ValueError('Each temporal partition needs at least four distinct target weeks.')
    return dates[n_train-1], dates[n_train+n_val-1]


def split_by_target_week(df: pd.DataFrame, train_end: pd.Timestamp, val_end: pd.Timestamp):
    key = pd.to_datetime(df['Target_Week'])
    parts = {
        'train': df.loc[key <= train_end].copy(),
        'validation': df.loc[(key > train_end) & (key <= val_end)].copy(),
        'test': df.loc[key > val_end].copy(),
    }
    for label, part in parts.items():
        if part.empty:
            raise ValueError(f'{label} is empty under established chronological boundaries.')
    assert parts['train']['Target_Week'].max() < parts['validation']['Target_Week'].min()
    assert parts['validation']['Target_Week'].max() < parts['test']['Target_Week'].min()
    return parts


def prepare_partitions(full: pd.DataFrame, base: pd.DataFrame, extended: pd.DataFrame,
                       setup: Setup = Setup()):
    # Shared splits from matched data; this is the matched A/B comparison population.
    train_end, val_end = temporal_cutoffs(extended, setup)
    matched_base = split_by_target_week(base, train_end, val_end)
    matched_ext = split_by_target_week(extended, train_end, val_end)
    for part in ('train','validation','test'):
        a,b = matched_base[part],matched_ext[part]
        assert a[BASE_COLUMNS].equals(b[BASE_COLUMNS])
    full_train_end, full_val_end = temporal_cutoffs(full, setup)
    full_base = split_by_target_week(full, full_train_end, full_val_end)
    boundaries = {
        'matched': {'train_end_target_week': str(train_end.date()),
                    'validation_end_target_week': str(val_end.date())},
        'full_ontario_only': {'train_end_target_week': str(full_train_end.date()),
                              'validation_end_target_week': str(full_val_end.date())},
    }
    return {'ontario_only_full':full_base,'ontario_only_matched':matched_base,
            'cross_regional_matched':matched_ext}, boundaries


def frame_audit(frames: dict, parts: dict, meta: dict, boundaries: dict):
    summaries = []
    for variant, split in parts.items():
        for name, frame in split.items():
            summaries.append({
                'dataset': variant,
                'split': name,
                'rows': int(len(frame)),
                'markets': int(frame['Market'].nunique()),
                'target_weeks': int(frame['Target_Week'].nunique()),
                'first_target_week': str(frame['Target_Week'].min().date()),
                'last_target_week': str(frame['Target_Week'].max().date()),
                'target_mean_cad_cents_litre': float(frame['Target_next_week'].mean()),
            })
    return pd.DataFrame(summaries)


def output_feature_registry() -> pd.DataFrame:
    rows = [
        {'feature': 'Week_Monday', 'origin': 'Ontario calendar', 'availability': 'Prediction origin t', 'role': 'identifier'},
        {'feature': 'Target_Week', 'origin': 'Ontario calendar', 'availability': 't + 7 days', 'role': 'label timestamp'},
        {'feature': 'Market', 'origin': 'Ontario source', 'availability': 'Known at t', 'role': 'categorical identifier'},
        {'feature': 'Target_next_week', 'origin': 'Ontario source', 'availability': 'Observed in following week t + 1', 'role': 'prediction target'},
    ]
    for name in ONTARIO_FEATURES:
        rows.append({'feature': name, 'origin':'Ontario survey',
                     'availability':'Observed by Ontario origin week t or before', 'role':'numeric predictor'})
    for name in EIA_FEATURES:
        rows.append({'feature': name, 'origin':'EIA weekly survey',
                     'availability':'Dated at t-1 or earlier; publication lag requires separate audit',
                     'role':'numeric external predictor'})
    return pd.DataFrame(rows)


def export_all(stage_root: Path, input_paths: tuple[Path,Path],
               full: pd.DataFrame, base: pd.DataFrame, extended: pd.DataFrame,
               parts: dict, boundaries: dict, meta: dict, setup: Setup = Setup()):
    stage = Path(stage_root)
    data_dir = stage / 'data' / 'model_ready'
    tables_dir = stage / 'outputs' / 'tables'
    reports_dir = stage / 'outputs' / 'reports'
    for d in (data_dir,tables_dir,reports_dir):
        d.mkdir(parents=True,exist_ok=True)
    files = []
    for variant, group in parts.items():
        for name, part in group.items():
            path = data_dir / f'{variant}_{name}.csv'
            part.to_csv(path,index=False,date_format='%Y-%m-%d',float_format='%.10g')
            files.append(str(path.relative_to(stage)))
    report = frame_audit({'full':full,'base':base,'extended':extended},parts,meta,boundaries)
    report.to_csv(tables_dir/'table_01_chronological_splits.csv',index=False)
    meta['ontario']['coverage_by_market'].to_csv(tables_dir/'table_02_ontario_weekly_coverage.csv',index=False)
    meta['paired_coverage_by_market'].to_csv(tables_dir/'table_03_matched_market_coverage.csv',index=False)
    reg = output_feature_registry()
    reg.to_csv(tables_dir/'table_04_feature_registry.csv',index=False)
    mapping = {
        'authors':['Rion Rodrigues','Daud Adhami'],
        'course':'MENG-4040-0NA',
        'section':'02 — Data Preprocessing and Feature Engineering',
        'research_cutoff':setup.cutoff,
        'data_sources':[{'path_relative_to_project':str(Path(p).resolve().relative_to(stage.parent.resolve())).replace('\\', '/'),
                         'sha256':sha256_file(p)} for p in input_paths],
        'partition_boundaries':boundaries,
        'model_features':{'ontario_only':ONTARIO_FEATURES,
                          'cross_regional':ONTARIO_FEATURES+EIA_FEATURES,
                          'categorical':['Market']},
        'observation_counts':{'ontario_full':len(full),'matched':len(base)},
        'imputation':'None; no replacement of missing source values',
        'eia_release_assumption':(
            'EIA information is lagged by a whole calendar week. A publication timestamp '
            'audit remains necessary before claiming fully point-in-time features.'),
        'output_files':files,
    }
    (reports_dir/'feature_engineering_manifest.json').write_text(json.dumps(mapping,indent=2,default=str),encoding='utf-8')
    return report, reg, mapping


def generate_figures(stage_root: Path, base: pd.DataFrame, extended: pd.DataFrame,
                     splits: dict) -> list[Path]:
    folder = Path(stage_root) / 'outputs' / 'figures'
    folder.mkdir(parents=True,exist_ok=True)
    files=[]
    # Figure 1: documented target-available observations, per forecast week.
    counts = base.groupby('Target_Week').size()
    fig,ax=plt.subplots(figsize=(10,4))
    ax.plot(counts.index, counts.to_numpy(), linewidth=1.3)
    ax.set(title='Figure 1. Ontario city observations with valid one-week targets',
           xlabel='Target week (Monday)',ylabel='City observations')
    ax.grid(alpha=.2)
    fig.tight_layout(); out=folder/'figure_01_target_coverage.png'; fig.savefig(out,dpi=180); plt.close(fig);files.append(out)
    # Figure 2: training/validation/test time boundaries for the matched population.
    by_week = extended.groupby('Target_Week').size()
    train_end=pd.Timestamp(splits['matched']['train_end_target_week'])
    val_end=pd.Timestamp(splits['matched']['validation_end_target_week'])
    fig,ax=plt.subplots(figsize=(10,4))
    ax.plot(by_week.index,by_week.values, linewidth=1.2)
    ax.axvline(train_end,linestyle='--',label='Training ends')
    ax.axvline(val_end,linestyle=':',label='Validation ends')
    ax.set(title='Figure 2. Chronological partitions of matched Ontario/U.S. observations',
           xlabel='Target week (Monday)',ylabel='Matched city observations')
    ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();out=folder/'figure_02_temporal_partitions.png';fig.savefig(out,dpi=180);plt.close(fig);files.append(out)
    # Figure 3: trailing features from observed city-level values; no forecasts.
    counts_market=base['Market'].value_counts()
    market='Toronto' if 'Toronto' in counts_market.index else counts_market.index[0]
    d=base[base['Market']==market].sort_values('Week_Monday').tail(104)
    fig,ax=plt.subplots(figsize=(10,4))
    ax.plot(d['Week_Monday'],d['Price_current'],label='Observed current week')
    ax.plot(d['Week_Monday'],d['Trailing_mean_4'],label='Four-week trailing mean',alpha=.75,linestyle='--')
    ax.set(title=f'Figure 3. Observed values and trailing model feature ({market})',
           xlabel='Calendar date',ylabel='CAD cents per litre')
    ax.legend(); ax.grid(alpha=.2)
    fig.tight_layout();out=folder/'figure_03_prediction_origin_target.png';fig.savefig(out,dpi=180);plt.close(fig);files.append(out)
    return files


def interpret_summary(meta:dict, report:pd.DataFrame, boundaries:dict) -> str:
    n=int(meta['full_ontario_rows']); paired=int(meta['paired_rows'])
    cities=int(meta['ontario']['city_markets'])
    paired_weeks=int(meta['paired_target_weeks'])
    b=boundaries['matched']
    return (
        '### Computed dataset construction results\n\n'
        f'The Ontario-only feature matrix contains **{n:,}** valid city-week targets across '
        f'**{cities}** observed city markets. Requiring complete, conservative one-week-lagged '
        f'U.S. covariates yields **{paired:,}** matched city-week observations spanning '
        f'**{paired_weeks:,}** distinct target weeks. The common-market comparison uses '
        f'training target weeks through **{b["train_end_target_week"]}**, validation weeks '
        f'through **{b["validation_end_target_week"]}**, and subsequent weeks as the test set. '
        'Missing weekly source values have not been imputed; retention and coverage '
        'are detailed in the output tables. These results document feature availability, '
        'not predictive accuracy; model fitting and statistical comparison occur in the next stage.'
    )
