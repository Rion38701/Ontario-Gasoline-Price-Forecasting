"""Deterministic software tests; synthetic fixtures are not research observations."""
from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.feature_engineering import (
    REGIONS, EIA_FEATURES, ONTARIO_FEATURES, CUTOFF,
    prepare_ontario_features, prepare_eia_features,
    build_model_frames, prepare_partitions,
)


def make_fixture():
    weeks = pd.date_range('2020-01-06', periods=165, freq='W-MON')
    on = []
    us = []
    for i,w in enumerate(weeks):
        for market, base in [('Toronto',120),('Ottawa',115)]:
            if market == 'Toronto' and i == 48:
                continue  # deliberate missing calendar week
            on.append({'Week_Monday':w,'Date':w,'Market':market,'Market_Type':'City',
                       'Price_cad_cents_per_litre':base+i*.1+np.sin(i/8)})
        on.append({'Week_Monday':w,'Market':'Ontario Average','Market_Type':'Aggregate',
                   'Price_cad_cents_per_litre':130+i*.1})
        for j,region in enumerate(REGIONS):
            us.append({'Week_Monday':w,'Date':w,'Region':region,
                       'Price_usd_per_gallon':2.4+j*.05+i*.003})
    return pd.DataFrame(on),pd.DataFrame(us)


class Section02Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ontario,cls.eia = make_fixture()

    def test_future_target_is_next_calendar_week_not_next_observation(self):
        base, meta = prepare_ontario_features(self.ontario)
        assert 'Ontario Average' not in set(base.Market)
        # 47 -> 48 is a missing week and may not be treated as 47 -> 49.
        self.assertFalse(((base.Market=='Toronto') &
                          (base.Week_Monday==pd.Timestamp('2020-11-30'))).any())
        self.assertTrue((base.Target_Week-base.Week_Monday==pd.Timedelta(days=7)).all())
        self.assertEqual(meta['city_markets'],2)

    def test_us_features_are_one_week_or_more_behind(self):
        eia_features,_ = prepare_eia_features(self.eia)
        # At origin 2020-02-17, regional value comes from 2020-02-10.
        date = pd.Timestamp('2020-02-17')
        features = eia_features.set_index('Week_Monday').loc[date]
        source = self.eia[(self.eia.Week_Monday==date-pd.Timedelta(days=7)) &
                          (self.eia.Region=='United States')]
        self.assertAlmostEqual(features['EIA_US_lag_1'],float(source.iloc[0].Price_usd_per_gallon))
        self.assertTrue(all(c in eia_features.columns for c in EIA_FEATURES))

    def test_paired_comparisons_use_identical_targets_and_dates(self):
        full,base,ext,meta=build_model_frames(self.ontario,self.eia)
        self.assertEqual(len(base),len(ext))
        self.assertEqual(set(ONTARIO_FEATURES).issubset(base.columns),True)
        self.assertTrue(base[['Week_Monday','Target_Week','Market','Target_next_week']].equals(
            ext[['Week_Monday','Target_Week','Market','Target_next_week']]))
        parts,bounds=prepare_partitions(full,base,ext)
        self.assertLess(pd.Timestamp(bounds['matched']['train_end_target_week']),
                        pd.Timestamp(bounds['matched']['validation_end_target_week']))
        for split in ('train','validation','test'):
            a=parts['ontario_only_matched'][split]
            b=parts['cross_regional_matched'][split]
            self.assertTrue(a[['Market','Week_Monday','Target_next_week']].equals(
                            b[['Market','Week_Monday','Target_next_week']]))
            self.assertFalse(b.isna().any().any())
            self.assertTrue((b.Target_Week<=CUTOFF).all())

    def test_no_bad_lookahead_across_missing_prices(self):
        missing=pd.Timestamp('2020-12-07')
        modified=self.ontario.copy()
        # Drop Ottawa week 2020-12-07, and ensure preceding week no label.
        modified=modified.loc[~((modified.Market=='Ottawa') & (modified.Week_Monday==missing))]
        features,_ = prepare_ontario_features(modified)
        self.assertFalse(((features.Market=='Ottawa') &
                          (features.Week_Monday==missing-pd.Timedelta(days=7))).any())

if __name__=='__main__':
    unittest.main()
