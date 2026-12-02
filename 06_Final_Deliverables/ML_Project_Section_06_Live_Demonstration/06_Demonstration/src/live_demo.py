"""Live, reproducible inference demonstration for MENG-4040-0NA.

The project consumes government-derived Section 01/02 data and fitted Section
03/04 pipelines. It never uses a saved prediction as the basis of inference.
All reported currency outputs are CAD per litre converted from model CAD cents/L.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Optional
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

ON_FEATURES = [
    'Price_current', 'Price_lag_1', 'Price_lag_2', 'Price_lag_4',
    'Price_lag_8', 'Trailing_mean_4', 'Trailing_mean_8',
    'Trailing_std_4', 'Change_1wk', 'Change_4wk', 'Week_sin', 'Week_cos',
]
US_REGIONS = ['US', 'East_Coast', 'Midwest', 'Gulf_Coast', 'Rocky_Mountain', 'West_Coast']
US_FEATURES = [
    f'EIA_{r}_{field}'
    for r in US_REGIONS
    for field in ('lag_1', 'change_1wk_lag_1', 'change_4wk_lag_1')
]
REGION_NAMES = {
    'United States': 'US',
    'East Coast (PADD 1)': 'East_Coast',
    'Midwest (PADD 2)': 'Midwest',
    'Gulf Coast (PADD 3)': 'Gulf_Coast',
    'Rocky Mountain (PADD 4)': 'Rocky_Mountain',
    'West Coast (PADD 5)': 'West_Coast',
}
NEWS_FEATURES = [
    'News_GKG_Headlines', 'News_GKG_ThemesCount', 'News_SampleCoverage',
    'News_LLM_Articles', 'News_LLM_ImpactMean', 'News_LLM_ImpactAbsMean',
    'News_LLM_Supply', 'News_LLM_Demand', 'News_LLM_Geopolitics', 'News_LLM_Coverage',
]
MODELS = {
    'persistence': 'Persistence (last observed week)',
    'on_linear': 'Linear Regression — Ontario only',
    'us_linear': 'Linear Regression — Ontario + U.S.',
    'news_hybrid': 'News-augmented model — experimental (historical only)',
}


def normalize_name(s: str) -> str:
    return ''.join(c for c in str(s).casefold() if c.isalnum())


def find_project_root(stage: Path) -> Path:
    stage = Path(stage).resolve()
    match = [p for p in [stage, *stage.parents] if normalize_name(p.name) == 'mlproject']
    if len(match) != 1:
        raise FileNotFoundError('Place 06_Demonstration somewhere beneath the existing ML Project folder.')
    return match[0]


def unique_file(root: Path, filename: str, containing: Optional[str] = None, required: bool = True):
    candidates = []
    for p in Path(root).rglob(filename):
        lower_parts = [s.lower() for s in p.parts]
        if any(s in lower_parts for s in ('.ipynb_checkpoints', '__pycache__', 'tests', 'archive_pre_corrected_llm')):
            continue
        if containing and containing not in str(p).lower():
            continue
        candidates.append(p.resolve())
    candidates = sorted(set(candidates))
    if not candidates and required:
        raise FileNotFoundError(f'Required {filename} not found within {root}. Confirm the relevant earlier section was run.')
    if len(candidates) > 1:
        raise ValueError(f'Multiple copies of {filename} found; remove duplicate study exports:\n' + '\n'.join(map(str, candidates)))
    return candidates[0] if candidates else None


def sha256_file(path: Path):
    h = sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class Assets:
    project_root: Path
    stage_root: Path
    model_ready: Path
    on_raw: Path
    us_raw: Path
    on_model: Path
    us_model: Path
    holdout_scores: Optional[Path]
    news_model: Optional[Path]
    news_weekly: Optional[Path]
    news_test_predictions: Optional[Path]


def discover_assets(stage: Path) -> Assets:
    stage = Path(stage).resolve()
    root = find_project_root(stage)
    reference = unique_file(root, 'cross_regional_matched_train.csv', containing='02')
    ready = reference.parent
    files = [f'{variant}_{split}.csv' for variant in ('cross_regional_matched', 'ontario_only_matched')
             for split in ('train', 'validation', 'test')]
    if not all((ready / f).is_file() for f in files):
        raise FileNotFoundError('Section 02 dataset directory is incomplete: ' + str(ready))
    on_raw = unique_file(root, 'ontario_regular_gasoline_weekly.csv', containing='01')
    us_raw = unique_file(root, 'eia_us_regional_regular_gasoline_weekly.csv', containing='01')
    if on_raw.parent != us_raw.parent:
        raise ValueError('Ontario and EIA sources were not found together in the Section 01 data snapshot.')
    on_model = unique_file(root, 'ontario_only_matched__linear_regression.joblib', containing='03')
    us_model = unique_file(root, 'cross_regional_matched__linear_regression.joblib', containing='03')
    scores = unique_file(root, 'table_04_holdout_test_metrics.csv', containing='03', required=False)
    news_model = unique_file(root, '04_ontario_plus_us_plus_gkg_plus_llm.joblib', containing='04', required=False)
    news_weekly = unique_file(root, 'news_weekly_features.csv', containing='04', required=False)
    news_predictions = unique_file(root, 'matched_news_era_predictions.csv', containing='04', required=False)
    # Only expose news if all model and provenance artifacts exist.
    if not all([news_model, news_weekly, news_predictions]):
        news_model = news_weekly = news_predictions = None
    return Assets(root, stage, ready, on_raw, us_raw, on_model, us_model,
                  scores, news_model, news_weekly, news_predictions)


def parse_weekly(frame: pd.DataFrame, price_col: str):
    df = frame.copy()
    df['Week_Monday'] = pd.to_datetime(df['Week_Monday'], errors='coerce').dt.normalize()
    if df['Week_Monday'].isna().any() or (df['Week_Monday'].dt.weekday != 0).any():
        raise ValueError('Invalid weekly Monday dates in source snapshot.')
    df[price_col] = pd.to_numeric(df[price_col], errors='coerce')
    return df


def load_source_history(assets: Assets):
    on = parse_weekly(pd.read_csv(assets.on_raw), 'Price_cad_cents_per_litre')
    us = parse_weekly(pd.read_csv(assets.us_raw), 'Price_usd_per_gallon')
    on = on[on['Market_Type'].astype(str).str.casefold() == 'city'].copy()
    if on.empty:
        raise ValueError('No city-level Ontario prices in original processed source.')
    on = on.groupby(['Week_Monday', 'Market'], as_index=False)['Price_cad_cents_per_litre'].mean()
    if on.duplicated(['Week_Monday', 'Market']).any():
        raise ValueError('Ontario source duplicate observations remain.')
    us = us.loc[us['Region'].isin(REGION_NAMES)].copy()
    if us.duplicated(['Week_Monday', 'Region']).any():
        raise ValueError('EIA source contains duplicate weekly regions.')
    return on, us


def make_latest_row(on: pd.DataFrame, us: pd.DataFrame, market: str,
                    cutoff: Optional[pd.Timestamp] = None) -> pd.DataFrame:
    """Compute true next-week features, including unrewarded/unlabeled latest week.

    Ontario trailing windows include the current observation (identical to
    Section 02). U.S. fields refer exclusively to origin week t-1 or earlier.
    Missing weekly records are NOT forward-filled or silently interpolated.
    """
    cutoff = pd.Timestamp.today().normalize() if cutoff is None else pd.Timestamp(cutoff).normalize()
    local = on[(on['Market'] == market) & (on['Week_Monday'] <= cutoff)].copy()
    if local.empty:
        raise ValueError(f'No observed weekly gasoline prices for {market}.')
    ts = local.groupby('Week_Monday')['Price_cad_cents_per_litre'].mean().sort_index()
    origin = ts.index.max()
    weeks = pd.date_range(origin - pd.Timedelta(weeks=8), origin, freq='W-MON')
    observed = ts.reindex(weeks)
    if observed.isna().any():
        raise ValueError(f'Missing Ontario weeks in the latest 9-week history for {market}; no imputation used.')
    vals = observed.to_numpy(dtype=float)
    now = float(vals[-1])
    if not np.isfinite(vals).all() or (vals <= 0).any():
        raise ValueError('Source prices must be positive finite numbers.')
    feature = {
        'Week_Monday': origin,
        'Target_Week': origin + pd.Timedelta(days=7),
        'Market': market,
        'Price_current': now,
        'Price_lag_1': vals[-2],
        'Price_lag_2': vals[-3],
        'Price_lag_4': vals[-5],
        'Price_lag_8': vals[-9],
        'Trailing_mean_4': float(np.mean(vals[-4:])),
        'Trailing_mean_8': float(np.mean(vals[-8:])),
        'Trailing_std_4': float(np.std(vals[-4:], ddof=1)),
        'Change_1wk': now / vals[-2] - 1,
        'Change_4wk': now / vals[-5] - 1,
    }
    iso_week = float(origin.isocalendar().week)
    feature['Week_sin'] = float(np.sin(2 * np.pi * iso_week / 53))
    feature['Week_cos'] = float(np.cos(2 * np.pi * iso_week / 53))

    table = us.pivot(index='Week_Monday', columns='Region', values='Price_usd_per_gallon')
    for region, code in REGION_NAMES.items():
        prices = []
        for lag in (1, 2, 5):
            stamp = origin - pd.Timedelta(weeks=lag)
            value = table.at[stamp, region] if stamp in table.index and region in table.columns else np.nan
            prices.append(value)
        p1, p2, p5 = prices
        for name, value in [
            (f'EIA_{code}_lag_1', p1),
            (f'EIA_{code}_change_1wk_lag_1', p1 / p2 - 1 if p2 and pd.notna(p2) else np.nan),
            (f'EIA_{code}_change_4wk_lag_1', p1 / p5 - 1 if p5 and pd.notna(p5) else np.nan),
        ]:
            feature[name] = float(value) if pd.notna(value) else np.nan
    return pd.DataFrame([feature])


def load_test_frames(assets: Assets):
    on_test = pd.read_csv(assets.model_ready / 'ontario_only_matched_test.csv', low_memory=False)
    us_test = pd.read_csv(assets.model_ready / 'cross_regional_matched_test.csv', low_memory=False)
    for df in (on_test, us_test):
        for date in ('Week_Monday', 'Target_Week'):
            df[date] = pd.to_datetime(df[date]).dt.normalize()
        if df.duplicated(['Target_Week', 'Market']).any():
            raise ValueError('Duplicate held-out market-week rows.')
    keys = ['Week_Monday', 'Target_Week', 'Market', 'Target_next_week']
    if not on_test[keys].equals(us_test[keys]):
        raise ValueError('Section 02 heldout files are not paired on identical target rows.')
    return on_test, us_test


def load_news_features(assets: Assets):
    if assets.news_model is None:
        return None, set()
    weekly = pd.read_csv(assets.news_weekly)
    weekly['Week_Monday'] = pd.to_datetime(weekly['Week_Monday']).dt.normalize()
    if weekly['Week_Monday'].duplicated().any():
        raise ValueError('Duplicate news feature weeks in Section 04 output.')
    if 'News_LLM_Coverage' not in weekly.columns and 'News_LLM_Articles' in weekly:
        weekly['News_LLM_Coverage'] = (pd.to_numeric(weekly['News_LLM_Articles'], errors='coerce') > 0).astype(float)
    expected = NEWS_FEATURES
    if not set(expected).issubset(weekly.columns):
        raise ValueError('Section 04 weekly news features are missing: ' + str(set(expected) - set(weekly.columns)))
    allowed = pd.read_csv(assets.news_test_predictions, usecols=['Target_Week', 'Market'])
    allowed['Target_Week'] = pd.to_datetime(allowed['Target_Week']).dt.normalize()
    return weekly, set(zip(allowed['Target_Week'], allowed['Market']))


def _read_model(path: Path):
    result = joblib.load(path)
    if not hasattr(result, 'predict'):
        raise TypeError(f'{path} is not a fitted sklearn prediction pipeline.')
    return result


class ForecastEngine:
    def __init__(self, assets: Assets):
        self.assets = assets
        self.on_test, self.us_test = load_test_frames(assets)
        self.ontario_raw, self.us_raw = load_source_history(assets)
        self.news_weekly, self.news_keys = load_news_features(assets)
        self.model_cache = {}
        self.forward_cache = {}

    def available_markets(self):
        return sorted(set(self.us_test['Market']) & set(self.ontario_raw['Market']))

    def supported_models(self, mode):
        keys = ['persistence', 'on_linear', 'us_linear']
        if mode == 'historical' and self.assets.news_model is not None:
            keys.append('news_hybrid')
        return keys

    def dates_for(self, market: str, model: str):
        dates = sorted(self.us_test.loc[self.us_test['Market'] == market, 'Target_Week'].unique())
        if model == 'news_hybrid':
            dates = [d for d in dates if (pd.Timestamp(d), market) in self.news_keys]
        return [pd.Timestamp(d) for d in dates]

    def _model(self, key: str):
        if key not in self.model_cache:
            paths = {
                'on_linear': self.assets.on_model,
                'us_linear': self.assets.us_model,
                'news_hybrid': self.assets.news_model,
            }
            if key not in paths or paths[key] is None:
                raise ValueError(f'Model {key} not available in this study snapshot.')
            self.model_cache[key] = _read_model(paths[key])
        return self.model_cache[key]

    def _forward_model(self, key: str):
        """Train forward-facing copy using ALL labeled historical Section 02 rows.

        This is intentionally distinct from locked historical test evaluation:
        refitting on former test rows is permissible for future inference, but
        the historical results must still use the original locked model.
        """
        if key in self.forward_cache:
            return self.forward_cache[key]
        if key not in ('on_linear', 'us_linear'):
            raise ValueError('Forward refitting supported for saved linear models only.')
        variant = 'ontario_only_matched' if key == 'on_linear' else 'cross_regional_matched'
        files = [self.assets.model_ready / f'{variant}_{split}.csv' for split in ('train','validation','test')]
        hashes = [sha256_file(p) for p in files]
        h = sha256((''.join(hashes) + sha256_file(self.assets.on_model if key == 'on_linear' else self.assets.us_model)).encode()).hexdigest()
        path = self.assets.stage_root / 'outputs' / 'models' / f'forward_refit_{key}.joblib'
        manifest_path = self.assets.stage_root / 'outputs' / 'models' / f'forward_refit_{key}.json'
        if path.is_file() and manifest_path.is_file():
            metadata = json.loads(manifest_path.read_text(encoding='utf-8'))
            if metadata.get('input_digest') == h:
                fitted = _read_model(path)
                self.forward_cache[key] = fitted
                return fitted
        table = pd.concat([pd.read_csv(p, low_memory=False) for p in files], ignore_index=True)
        cols = ON_FEATURES + (US_FEATURES if key == 'us_linear' else []) + ['Market']
        if not np.isfinite(table[cols[:-1]].to_numpy(dtype=float)).all():
            raise ValueError('Nonfinite features in labeled training observations.')
        template = _read_model(self.assets.on_model if key == 'on_linear' else self.assets.us_model)
        fitted = clone(template)
        fitted.fit(table[cols], table['Target_next_week'].to_numpy(dtype=float))
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(fitted, path, compress=3)
        metadata = {
            'method': 'prospective-only refit on all historically labeled Section 02 observations',
            'model': key, 'rows': len(table), 'latest_labeled_target_week': str(pd.to_datetime(table['Target_Week']).max().date()),
            'input_digest': h, 'source_files': [str(p.relative_to(self.assets.project_root)) for p in files],
            'not_valid_as_new_historical_holdout_evidence': True,
        }
        manifest_path.write_text(json.dumps(metadata, indent=2), encoding='utf-8')
        self.forward_cache[key] = fitted
        return fitted

    def _historical_frame(self, market: str, target_week: pd.Timestamp, key: str):
        data = self.on_test if key == 'on_linear' else self.us_test
        rows = data[(data['Market'] == market) & (data['Target_Week'] == target_week)]
        if len(rows) != 1:
            raise ValueError('Historical market-week not found in held-out dataset.')
        frame = rows.copy()
        if key == 'news_hybrid':
            if (target_week, market) not in self.news_keys:
                raise ValueError('Selected date is not in the Section 04 historical holdout sample.')
            added = self.news_weekly.loc[self.news_weekly['Week_Monday'] == frame.iloc[0]['Week_Monday']]
            if len(added) != 1:
                raise ValueError('No matching, dated news features for chosen forecast origin.')
            for col in NEWS_FEATURES:
                frame[col] = float(added.iloc[0][col])
        return frame

    def historical(self, market: str, target_week, key: str) -> dict:
        target_week = pd.Timestamp(target_week).normalize()
        if key not in self.supported_models('historical'):
            raise ValueError('Unsupported historical forecasting model.')
        row = self._historical_frame(market, target_week, key)
        actual = float(row.iloc[0]['Target_next_week'])
        features = row.drop(columns=['Target_next_week', 'Target_Week', 'Week_Monday'], errors='ignore')
        if key == 'persistence':
            pred = float(row.iloc[0]['Price_current'])
        else:
            pred = float(self._model(key).predict(features)[0])
        context = self.us_test[self.us_test['Market'] == market].copy().sort_values('Target_Week')
        context = context[context['Target_Week'] <= target_week].tail(20)
        return {
            'mode': 'historical', 'market': market, 'model': key,
            'origin': pd.Timestamp(row.iloc[0]['Week_Monday']), 'target': target_week,
            'pred_cents': pred, 'actual_cents': actual, 'abs_error_cents': abs(pred - actual),
            'baseline_cents': float(row.iloc[0]['Price_current']),
            'context': context[['Target_Week', 'Target_next_week']].copy(),
            'llm_news_covered': bool(float(row.iloc[0].get('News_LLM_Coverage', 0)) > 0) if key == 'news_hybrid' else None,
        }

    def latest(self, market: str, key: str) -> dict:
        if key not in ('persistence', 'on_linear', 'us_linear'):
            raise ValueError('Experimental news model requires dated Section 04 news input; historical comparison only.')
        row = make_latest_row(self.ontario_raw, self.us_raw, market)
        if key == 'us_linear' and not np.isfinite(row[US_FEATURES].to_numpy(dtype=float)).all():
            raise ValueError('Latest U.S. observations are incomplete for the required prior weeks. Select the Ontario-only model.')
        features = row[ON_FEATURES + (US_FEATURES if key == 'us_linear' else []) + ['Market']]
        if key == 'persistence':
            pred = float(row.iloc[0]['Price_current'])
        else:
            pred = float(self._forward_model(key).predict(features)[0])
        origin = pd.Timestamp(row.iloc[0]['Week_Monday'])
        context = self.ontario_raw[(self.ontario_raw['Market'] == market) &
                                  (self.ontario_raw['Week_Monday'] <= origin)].copy()
        context = context.sort_values('Week_Monday').tail(20)
        return {
            'mode': 'latest', 'market': market, 'model': key,
            'origin': origin, 'target': pd.Timestamp(row.iloc[0]['Target_Week']),
            'pred_cents': pred, 'actual_cents': None, 'abs_error_cents': None,
            'baseline_cents': float(row.iloc[0]['Price_current']),
            'context': context[['Week_Monday', 'Price_cad_cents_per_litre']].copy(),
            'llm_news_covered': None,
        }

    def stress_test(self, market: str, key: str) -> dict:
        """Ex-post failure-case selection; never used to fit or choose models."""
        if key == 'news_hybrid':
            subset = self.us_test[(self.us_test['Market'] == market) &
                    self.us_test.apply(lambda r: (pd.Timestamp(r['Target_Week']), market) in self.news_keys, axis=1)]
        else:
            subset = self.us_test[self.us_test['Market'] == market]
        if subset.empty:
            raise ValueError('No eligible historical stress-test weeks.')
        ix = (subset['Target_next_week'] - subset['Price_current']).abs().idxmax()
        target = subset.loc[ix, 'Target_Week']
        result = self.historical(market, target, key)
        result['stress_description'] = 'Ex-post largest absolute week-on-week change among held-out weeks for this market.'
        result['observed_change_cents'] = float(subset.loc[ix, 'Target_next_week'] - subset.loc[ix, 'Price_current'])
        return result


def save_forecast_record(stage_root: Path, result: dict) -> Path:
    """Append an inference audit record. Never treat the log as training data."""
    destination = Path(stage_root) / 'outputs' / 'inference_log.csv'
    destination.parent.mkdir(parents=True, exist_ok=True)
    row = {
        'generated_at_utc': pd.Timestamp.now(tz='UTC').isoformat(),
        'mode': result['mode'], 'market': result['market'],
        'model': result['model'],
        'origin_week': str(pd.Timestamp(result['origin']).date()),
        'target_week': str(pd.Timestamp(result['target']).date()),
        'prediction_cents_per_litre': result['pred_cents'],
        'prediction_CAD_per_litre': result['pred_cents'] / 100,
        'reference_actual_cents_per_litre': result['actual_cents'],
        'absolute_error_cents_per_litre': result['abs_error_cents'],
        'history_refit_for_future_only': result['mode'] == 'latest' and result['model'] not in ('persistence',),
        'forecast_is_new_inference': True,
    }
    table = pd.DataFrame([row])
    if destination.is_file():
        table.to_csv(destination, mode='a', header=False, index=False)
    else:
        table.to_csv(destination, index=False)
    return destination
