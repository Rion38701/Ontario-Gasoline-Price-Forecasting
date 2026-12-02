"""Isolated software tests; synthetic fixtures are never empirical project data."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

STAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(STAGE))
from src.model_development import (ONTARIO_FEATURES,EIA_FEATURES,VARIANTS,SPLITS,
    ExperimentConfig,locate_section02_data,load_and_validate,metrics,make_model,
    choose_settings,feature_columns)


def fixture(tmp:Path,weeks:int=90,market_count:int=2):
    folder=tmp/'ML Project'/'02 Pre-Processing'/'nested'/'02_Preprocessing'/'data'/'model_ready'
    folder.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(7)
    dates=pd.date_range('2022-01-03', periods=weeks+1,freq='W-MON')
    markets=['Toronto','Ottawa','London'][:market_count]
    rows=[]
    for k,market in enumerate(markets):
        baseline=120+k*5
        prices=baseline+np.arange(weeks+1)*.06+3*np.sin(np.arange(weeks+1)/10)+rng.normal(0,0.3,weeks+1)
        for i in range(8,weeks):
            d={'Week_Monday':dates[i], 'Target_Week':dates[i+1],
               'Market':market, 'Target_next_week':prices[i+1],
               'Price_current':prices[i]}
            for lag in [1,2,4,8]:d[f'Price_lag_{lag}']=prices[i-lag]
            for window in [4,8]:d[f'Trailing_mean_{window}']=prices[i-window+1:i+1].mean()
            d['Trailing_std_4']=prices[i-3:i+1].std(ddof=1)
            d['Change_1wk']=prices[i]/prices[i-1]-1
            d['Change_4wk']=prices[i]/prices[i-4]-1
            d['Week_sin']=np.sin(2*np.pi*dates[i].isocalendar().week/53)
            d['Week_cos']=np.cos(2*np.pi*dates[i].isocalendar().week/53)
            for z,name in enumerate(EIA_FEATURES):
                d[name]=2.4+.02*z+.001*i+(.002*np.sin(i/4))
            rows.append(d)
    frame=pd.DataFrame(rows)
    week_sort=sorted(frame['Target_Week'].unique())
    n=len(week_sort); tr=week_sort[int(.7*n)-1]; val=week_sort[int(.85*n)-1]
    for variant in VARIANTS:
        columns=['Week_Monday','Target_Week','Market','Target_next_week']+ONTARIO_FEATURES
        if variant == 'cross_regional_matched': columns+=EIA_FEATURES
        for split,mask in {
            'train':frame['Target_Week']<=tr,
            'validation':(frame['Target_Week']>tr)&(frame['Target_Week']<=val),
            'test':frame['Target_Week']>val,
        }.items():
            frame.loc[mask,columns].to_csv(folder/f'{variant}_{split}.csv',index=False)
    return tmp/'ML Project'


class ModelDevelopmentTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=fixture(Path(self.tmp.name))
        self.paths=locate_section02_data(self.root)
        self.data,self.audit=load_and_validate(self.paths)
    def tearDown(self):self.tmp.cleanup()
    def test_reproducible_and_paired(self):
        self.assertEqual(len(self.audit),6)
        for split in SPLITS:
            a=self.data[VARIANTS[0]][split]
            b=self.data[VARIANTS[1]][split]
            self.assertTrue(a[['Week_Monday','Target_Week','Market','Target_next_week']].equals(
                b[['Week_Monday','Target_Week','Market','Target_next_week']]))
    def test_no_future_target_and_temporal_partitions(self):
        for v in VARIANTS:
            a=self.data[v]
            self.assertLess(a['train']['Target_Week'].max(),a['validation']['Target_Week'].min())
            self.assertLess(a['validation']['Target_Week'].max(),a['test']['Target_Week'].min())
            for part in SPLITS:
                self.assertTrue(((a[part]['Target_Week']-a[part]['Week_Monday']).dt.days==7).all())
    def test_metrics_and_persistence(self):
        s=metrics([2,4,6],[1,4,7])
        self.assertAlmostEqual(s['MAE'],2/3)
        self.assertAlmostEqual(s['RMSE'],np.sqrt(2/3))
    def test_model_pipeline(self):
        v=VARIANTS[0]
        model=make_model('Linear Regression','standard',v)
        tr=self.data[v]['train']; va=self.data[v]['validation']
        model.fit(tr[feature_columns(v)],tr['Target_next_week'])
        preds=model.predict(va[feature_columns(v)])
        self.assertTrue(np.isfinite(preds).all())
    def test_choose_by_validation_only(self):
        frame=pd.DataFrame([
            {'Variant':'ontario_only_matched','Family':'Random Forest','Setting':'A','MAE':9,'RMSE':10},
            {'Variant':'ontario_only_matched','Family':'Random Forest','Setting':'B','MAE':2,'RMSE':3}
        ])
        self.assertEqual(choose_settings(frame).iloc[0]['Setting'],'B')
    def test_duplicate_data_detection(self):
        folder=self.paths[VARIANTS[0]]['train'].parent
        duplicate=self.root/'backup'
        duplicate.mkdir()
        for variant in VARIANTS:
            for split in SPLITS:
                src=folder/f'{variant}_{split}.csv';dst=duplicate/src.name
                dst.write_bytes(src.read_bytes())
        with self.assertRaises(ValueError):locate_section02_data(self.root)

if __name__=='__main__':unittest.main()
