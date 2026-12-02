"""Isolated software tests; synthetic fixtures are never published as study results."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.evaluation import (
    EvaluationConfig, block_bootstrap_paired, normalize_predictions,
    match_pairs, run_section05
)


def fixture_project(tmp_path:Path, include_news:bool=True)->Path:
    project=tmp_path/'ML Project'
    stage=project/'05_Evaluation'
    stage.mkdir(parents=True)
    s03=project/'03_ML_Models'/'outputs'/'predictions'
    s03.mkdir(parents=True)
    weeks=pd.date_range('2026-04-06',periods=20,freq='W-MON')
    markets=['Toronto','Ottawa','London']
    rows=[]
    for v in ['ontario_only_matched','cross_regional_matched']:
        for f in ['Persistence','Linear Regression','Random Forest','Gradient Boosting','Neural Network']:
            for j,week in enumerate(weeks):
                for k,market in enumerate(markets):
                    actual=160+.1*j+1.5*k+np.sin(j/3)
                    base=actual+(1 if j%2 else -1)*2.3
                    errfactor={'Persistence':2.3,'Linear Regression':1.7,
                               'Random Forest':1.35,'Gradient Boosting':1.20,'Neural Network':1.4}[f]
                    if v=='cross_regional_matched' and f!='Persistence':errfactor-=.18
                    predicted=base if f=='Persistence' else actual+(1 if j%2 else -1)*errfactor
                    rows.append({'Variant':v,'Family':f,'Setting':'test fixture',
                        'Week_Monday':week,'Target_Week':week+pd.Timedelta(days=7),
                        'Market':market,'Actual':actual,'Prediction':predicted,'Error':predicted-actual})
    pd.DataFrame(rows).to_csv(s03/'holdout_test_predictions.csv',index=False)
    val=project/'03_ML_Models'/'outputs'/'tables'
    val.mkdir(parents=True)
    pd.DataFrame([
      {'Variant':'cross_regional_matched','Family':'Gradient Boosting','MAE':1.0},
      {'Variant':'cross_regional_matched','Family':'Random Forest','MAE':1.2},
      {'Variant':'ontario_only_matched','Family':'Gradient Boosting','MAE':1.4},
    ]).to_csv(val/'table_03_validation_selected_settings.csv',index=False)
    src=project/'02_Preprocessing'/'data'/'model_ready'
    src.mkdir(parents=True)
    test=[]
    for week in weeks:
        for k,market in enumerate(markets):
            actual=160+.1*weeks.get_loc(week)+1.5*k+np.sin(weeks.get_loc(week)/3)
            test.append({'Week_Monday':week,'Target_Week':week+pd.Timedelta(days=7),
                         'Market':market,'Price_current':actual+1,'Target_next_week':actual})
    pd.DataFrame(test).to_csv(src/'cross_regional_matched_test.csv',index=False)
    train=pd.DataFrame(test).copy()
    train['Target_Week']=train['Target_Week']-pd.Timedelta(days=260)
    train['Price_current']=train['Price_current']+np.linspace(-1.5,1.5,len(train))
    train.to_csv(src/'cross_regional_matched_train.csv',index=False)
    if include_news:
        s04=project/'04_LLM_News_Integration'/'outputs'/'predictions'
        s04.mkdir(parents=True)
        newsweeks=weeks[-12:]
        variants=['Persistence','Ontario only','Ontario + US',
                  'Ontario + US + GKG','Ontario + US + GKG + LLM']
        rows=[]
        for v in variants:
            for j,week in enumerate(newsweeks):
                for k,market in enumerate(markets):
                    a=170+.1*j+1.2*k+np.sin(j/3)
                    factor= {'Persistence':2.0,'Ontario only':1.4,'Ontario + US':1.3,
                             'Ontario + US + GKG':1.2,'Ontario + US + GKG + LLM':1.1}[v]
                    rows.append({'Variant':v,'Week_Monday':week,'Target_Week':week+pd.Timedelta(days=7),
                                 'Market':market,'Actual':a,'Predicted':a+(1 if j%2 else -1)*factor})
        pd.DataFrame(rows).to_csv(s04/'matched_news_era_predictions.csv',index=False)
        proc=project/'04_LLM_News_Integration'/'data'/'processed'
        proc.mkdir(parents=True)
        pd.DataFrame([{'Week_Monday':week,'News_LLM_Articles':1 if i<3 else 0}
                      for i,week in enumerate(newsweeks)]).to_csv(proc/'news_weekly_features.csv',index=False)
    return stage


def test_block_bootstrap_reproducible():
    dates=pd.date_range('2025-01-06',periods=24,freq='W-MON')
    m=pd.DataFrame({'Target_Week':dates,'Improvement':np.cos(np.arange(24))+.2})
    cfg=EvaluationConfig(bootstrap_repetitions=300)
    assert block_bootstrap_paired(m,cfg)==block_bootstrap_paired(m,cfg)


def test_pairing_rejects_mismatched_targets():
    base=pd.DataFrame({'Variant':['left','right'], 'Family':['model','model'],
                       'Target_Week':[pd.Timestamp('2026-01-05')]*2,
                       'Market':['Toronto']*2,'Actual':[180,181],
                       'AbsError':[2.,1.], 'Error':[2.,1.]})
    with pytest.raises(ValueError,match='different true target'):
        match_pairs(base,'left','right','model','model')


def test_rejects_invalid_forecast_horizon(tmp_path):
    file=tmp_path/'pred.csv'
    pd.DataFrame([{'Variant':'v','Family':'f','Week_Monday':'2026-01-05',
                   'Target_Week':'2026-01-19','Market':'Toronto','Actual':150,'Prediction':151}]).to_csv(file,index=False)
    with pytest.raises(ValueError,match='one week apart'):
        normalize_predictions(file,'Section 03')


def test_full_workflow_with_news(tmp_path):
    stage=fixture_project(tmp_path,True)
    result=run_section05(stage,EvaluationConfig(bootstrap_repetitions=80))
    assert len(result['paired03'])==5
    assert len(result['paired04'])==3
    assert result['family03']=='Gradient Boosting'
    assert not result['coverage']['Sufficient_for_inference']
    assert result['paired04'].iloc[-1]['Status']=='exploratory_only_sparse_llm_coverage_and_reviewed_test'
    assert len(result['figures'])==5
    assert result['exports']['manifest'].is_file()


def test_full_workflow_without_news(tmp_path):
    stage=fixture_project(tmp_path,False)
    result=run_section05(stage,EvaluationConfig(bootstrap_repetitions=80))
    assert result['pred04'] is None
    assert result['paired04'].empty
    assert len(result['figures'])==4
    assert 'not available' in result['exports']['empirical_summary'].read_text().lower()


def test_section04_corrected_archived_inputs_ignored(tmp_path):
    """The corrected project retains older news artifacts for provenance."""
    from src.evaluation import locate_inputs
    stage=fixture_project(tmp_path,True)
    project=stage.parent
    original=project/'04_LLM_News_Integration'/'outputs'/'predictions'/'matched_news_era_predictions.csv'
    backup=project/'04_LLM_News_Integration'/'outputs'/'archive_pre_corrected_llm'/'predictions'/'matched_news_era_predictions.csv'
    backup.parent.mkdir(parents=True)
    backup.write_bytes(original.read_bytes())
    proc=project/'04_LLM_News_Integration'/'data'/'processed'
    rows=[{'Week_Monday':week,'status':'valid','category':'other','impact':0}
          for week in pd.date_range('2026-04-06',periods=4,freq='W-MON')]
    v3=proc/'llm_extracted_headlines_v3.csv'
    pd.DataFrame(rows).to_csv(v3,index=False)
    inputs=locate_inputs(project)
    assert inputs['s04_predictions']==original
    assert inputs['s04_llm_labels']==v3
    result=run_section05(stage,EvaluationConfig(bootstrap_repetitions=80))
    assert result['coverage']['Nonzero_valid_impact_labels']==0
    assert pd.isna(result['paired04']['Approx_P_value']).all()
    assert result['paired04']['Status'].str.contains('exploratory').all()
