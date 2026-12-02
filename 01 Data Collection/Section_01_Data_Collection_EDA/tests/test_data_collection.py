"""Small deterministic fixtures for code validation; not research observations."""
import json
import tempfile
import unittest
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from src.data_collection import (prepare_ontario, prepare_eia, prepare_contrast,
                                  file_sha256, EIA_SERIES)

class TestSection01(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_ontario_labels_and_missing_prices(self):
        path = self.root/'ontario.csv'
        pd.DataFrame({
            'Date':['2026-01-05','2026-01-12','2026-01-05','2026-01-12'],
            'Fuel Type':['Regular Unleaded Gasoline','Regular Unleaded Gasoline',
                         'Premium Unleaded Gasoline','Premium Unleaded Gasoline'],
            'Toronto':[150.2,152.6,176.7,177.8],
            'Ottawa':[140.0,0,169.2,170.4],
            'Ontario Average':[145.0,148.0,172.0,173.0]
        }).to_csv(path,index=False)
        out, quality, _ = prepare_ontario(path)
        self.assertEqual(len(out),5)
        self.assertEqual(quality['invalid_or_missing_market_prices'],1)
        self.assertEqual(out['Market_Type'].eq('Aggregate').sum(),2)
        self.assertEqual(out.loc[out.Market.eq('Toronto'), 'Price_cad_cents_per_litre'].max(), 152.6)

    def test_eia_series_and_units(self):
        files=[]
        for area,sid in EIA_SERIES.items():
            p=self.root/(sid+'.json')
            p.write_text(json.dumps({'response':{'data':[
                {'period':'2026-01-05','value': '3.123'},
                {'period':'2026-01-12','value': '3.456'}]}}))
            files.append(p)
        out,diag=prepare_eia(files)
        self.assertEqual(out['Region'].nunique(),6)
        self.assertEqual(len(out),12)
        self.assertAlmostEqual(out.Price_usd_per_gallon.iloc[0],3.123)

    def test_hash_repeatable(self):
        f=self.root/'a.txt'
        f.write_text('official original bytes')
        self.assertEqual(file_sha256(f),file_sha256(f))

if __name__ == '__main__':
    unittest.main()
