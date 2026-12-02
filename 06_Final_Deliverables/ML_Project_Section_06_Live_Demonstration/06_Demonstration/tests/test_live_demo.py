"""Isolated tests of code behavior; generated fixtures are never project observations."""
import sys
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).parents[1]))
from src.live_demo import (
    ON_FEATURES, US_FEATURES, REGION_NAMES,
    discover_assets, ForecastEngine, make_latest_row, save_forecast_record,
)


def fit_simple(data, fields):
    prep = ColumnTransformer([
        ('num', StandardScaler(), fields),
        ('market', OneHotEncoder(handle_unknown='ignore'), ['Market'])
    ])
    pipe = Pipeline([('preprocessing', prep), ('regressor', LinearRegression())])
    pipe.fit(data[fields + ['Market']], data['Target_next_week'])
    return pipe


class TestLiveDemo(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name) / 'ML Project'
        self.root = root
        self.stage = root / '06_Demonstration'
        self.stage.mkdir(parents=True)
        source_dir = root / '01 Data Collection' / 'data' / 'processed'
        source_dir.mkdir(parents=True)
        ready = root / '02 Pre-Processing' / 'data' / 'model_ready'
        ready.mkdir(parents=True)
        models = root / '03_ML_Models' / 'outputs' / 'models'
        models.mkdir(parents=True)
        dates = pd.date_range('2025-01-06', periods=42, freq='W-MON')
        reg_rows = []
        source_rows = []
        for region, code in REGION_NAMES.items():
            for i, date in enumerate(dates):
                reg_rows.append({'Week_Monday': date, 'Region': region,
                                 'Price_usd_per_gallon': 3.0 + .01 * i + .1 * len(code)})
        self.us_source = pd.DataFrame(reg_rows)
        self.us_source.to_csv(source_dir / 'eia_us_regional_regular_gasoline_weekly.csv', index=False)
        for market, level in [('Toronto West/Ouest', 0), ('Ottawa', 7)]:
            for i, date in enumerate(dates):
                source_rows.append({'Week_Monday': date, 'Market': market,
                                    'Market_Type': 'city', 'Price_cad_cents_per_litre': 138 + level + i * .3})
        self.on_source = pd.DataFrame(source_rows)
        self.on_source.to_csv(source_dir / 'ontario_regular_gasoline_weekly.csv', index=False)
        merged = []
        for market, part in self.on_source.groupby('Market'):
            p = part.set_index('Week_Monday')['Price_cad_cents_per_litre']
            for i in range(10, len(dates) - 1):
                date = dates[i]
                r = make_latest_row(self.on_source, self.us_source, market, cutoff=date).iloc[0].to_dict()
                r['Target_next_week'] = p.at[dates[i + 1]]
                merged.append(r)
        full = pd.DataFrame(merged).sort_values(['Target_Week','Market']).reset_index(drop=True)
        targets = sorted(full['Target_Week'].unique())
        sets = {'train': targets[:17], 'validation': targets[17:24], 'test': targets[24:]}
        for variant in ('ontario_only_matched', 'cross_regional_matched'):
            for split, dates_ in sets.items():
                df = full[full['Target_Week'].isin(dates_)].copy()
                fields = ON_FEATURES + (US_FEATURES if variant == 'cross_regional_matched' else [])
                df = df[['Week_Monday', 'Target_Week', 'Market', 'Target_next_week'] + fields]
                df.to_csv(ready / f'{variant}_{split}.csv', index=False)
            fields = ON_FEATURES + (US_FEATURES if variant == 'cross_regional_matched' else [])
            trainval = full[full['Target_Week'].isin(sets['train'] + sets['validation'])]
            pipe = fit_simple(trainval, fields)
            joblib.dump(pipe, models / (f'{variant}__linear_regression.joblib'))

    def test_can_load_saved_models_and_predict_actual_from_feature_rows(self):
        assets = discover_assets(self.stage)
        engine = ForecastEngine(assets)
        d = engine.dates_for('Ottawa', 'us_linear')[-1]
        result = engine.historical('Ottawa', d, 'us_linear')
        self.assertEqual(result['mode'], 'historical')
        self.assertTrue(np.isfinite(result['pred_cents']))
        self.assertAlmostEqual(result['actual_cents'], float(engine.us_test[(engine.us_test['Market']=='Ottawa') &
                                                                 (engine.us_test['Target_Week']==d)]['Target_next_week'].iloc[0]))
        self.assertTrue((self.stage / 'outputs').exists() is False)
        log = save_forecast_record(self.stage, result)
        self.assertTrue(log.is_file())
        self.assertTrue(bool(pd.read_csv(log).iloc[0]['forecast_is_new_inference']))

    def test_prospective_row_and_refitted_model(self):
        engine = ForecastEngine(discover_assets(self.stage))
        result = engine.latest('Toronto West/Ouest', 'us_linear')
        self.assertEqual(result['target'], self.on_source['Week_Monday'].max() + pd.Timedelta(days=7))
        self.assertIsNone(result['actual_cents'])
        self.assertTrue(np.isfinite(result['pred_cents']))
        path = self.stage / 'outputs' / 'models' / 'forward_refit_us_linear.joblib'
        self.assertTrue(path.is_file())
        second = engine.latest('Toronto West/Ouest', 'us_linear')
        self.assertAlmostEqual(result['pred_cents'], second['pred_cents'])

    def test_latest_ontario_features_correct(self):
        row = make_latest_row(self.on_source, self.us_source, 'Ottawa').iloc[0]
        self.assertAlmostEqual(row['Trailing_mean_8'], 138+7 + .3 * np.mean(np.arange(34,42)))
        self.assertAlmostEqual(row['Price_lag_1'], 138+7+40*.3)
        self.assertAlmostEqual(row['EIA_US_lag_1'], 3+.01*40+.1*len('US'))
        self.assertAlmostEqual(row['Trailing_std_4'], pd.Series(np.array([38,39,40,41])*.3).std())
        self.assertEqual(row['Target_Week']-row['Week_Monday'], pd.Timedelta(days=7))

    def test_missing_weeks_are_not_imputed(self):
        missing = self.on_source[~((self.on_source['Week_Monday'] ==
                                    self.on_source['Week_Monday'].max() - pd.Timedelta(weeks=2)) &
                                   (self.on_source['Market'] == 'Ottawa'))]
        with self.assertRaisesRegex(ValueError, 'Missing Ontario weeks'):
            make_latest_row(missing, self.us_source, 'Ottawa')

    def test_stress_test(self):
        engine = ForecastEngine(discover_assets(self.stage))
        result = engine.stress_test('Ottawa', 'on_linear')
        self.assertEqual(result['mode'], 'historical')
        self.assertIn('observed_change_cents', result)


if __name__ == '__main__':
    unittest.main(verbosity=2)
