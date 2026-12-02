"""Section 05: held-out gasoline-price forecast evaluation.

This module ONLY evaluates saved, source-derived test predictions from
Sections 03 and 04. It never trains, selects, or substitutes models on the test
period. Section 04 news-era evaluation is optional until its actual exported
predictions become available. Sections 03/04 have different test windows and
must not be compared directly on raw error scores.

Course MENG-4040-0NA; Rion Rodrigues and Daud Adhami; Weijing Ma.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from hashlib import sha256
from pathlib import Path
from typing import Optional
import json
import platform
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score

S03_BASE = 'ontario_only_matched'
S03_US = 'cross_regional_matched'
S04_BASE = 'Ontario only'
S04_US = 'Ontario + US'
S04_GKG = 'Ontario + US + GKG'
S04_LLM = 'Ontario + US + GKG + LLM'
CUTOFF = pd.Timestamp('2026-11-30')
KEYS = ['Target_Week', 'Market']

@dataclass(frozen=True)
class EvaluationConfig:
    random_state: int = 42
    bootstrap_repetitions: int = 2000
    bootstrap_block_weeks: int = 4
    minimum_bootstrap_weeks: int = 8
    interval_level: float = .95
    low_llm_coverage_threshold: float = .25
    minimum_llm_covered_test_weeks: int = 8
    extreme_week_threshold_quantile: float = .90
    research_cutoff: str = '2026-11-30'


def hash_file(path: Path) -> str:
    digest=sha256()
    with Path(path).open('rb') as fh:
        for part in iter(lambda:fh.read(1024*1024),b''):
            digest.update(part)
    return digest.hexdigest()


def find_project_root(stage:Path) -> Path:
    stage=Path(stage).resolve()
    for p in [stage,*stage.parents]:
        if ''.join(x for x in p.name.lower() if x.isalnum()) == 'mlproject':
            return p
    return stage.parent


def find_one(project_root:Path, filename:str, section_number:str, required=True)->Optional[Path]:
    root=Path(project_root).resolve()
    hits=[]
    for path in root.rglob(filename):
        if not path.is_file(): continue
        rel=path.relative_to(root)
        segments=[segment.lower() for segment in rel.parts]
        if any(part in ('tests', '.ipynb_checkpoints', '__pycache__', '.git') for part in segments):
            continue
        # Section 04 archives previous experiments under outputs/archive_pre_corrected_llm.
        # Do not treat these research backups as active experiment outputs.
        if any(part.startswith(('archive', 'backup', 'old_outputs')) for part in segments):
            continue
        if not any(part.startswith(section_number) for part in segments): continue
        hits.append(path.resolve())
    hits=sorted(set(hits))
    if len(hits)>1:
        raise ValueError(f'Ambiguous {section_number} output {filename}: '+ '; '.join(map(str,hits)))
    if not hits and required:
        raise FileNotFoundError(f'Required Section {section_number} file not found below {root}: {filename}. '
             'Complete that section’s final export cell first.')
    return hits[0] if hits else None


def locate_inputs(project_root:Path)->dict:
    found={
      's03_predictions':find_one(project_root,'holdout_test_predictions.csv','03',True),
      's03_validation':find_one(project_root,'table_03_validation_selected_settings.csv','03',True),
      's03_holdout_table':find_one(project_root,'table_04_holdout_test_metrics.csv','03',False),
      's04_predictions':find_one(project_root,'matched_news_era_predictions.csv','04',False),
      's04_news_features':find_one(project_root,'news_weekly_features.csv','04',False),
      's04_llm_labels':(find_one(project_root,'llm_extracted_headlines_v3.csv','04',False)
                         or find_one(project_root,'table_02_llm_event_extraction_audit.csv','04',False)),
      's04_sampling_manifest':find_one(project_root,'section04_llm_sampling_manifest_v3.json','04',False),
      's04_gdelt_coverage':find_one(project_root,'table_01_gdelt_sampling_coverage.csv','04',False),
      's02_train':find_one(project_root,'cross_regional_matched_train.csv','02',False),
      's02_test':find_one(project_root,'cross_regional_matched_test.csv','02',False),
    }
    return found


def normalize_predictions(path:Path, study:str)->pd.DataFrame:
    original=pd.read_csv(path,low_memory=False)
    pred_col='Prediction' if study=='Section 03' else 'Predicted'
    required={'Target_Week','Week_Monday','Market','Variant','Actual',pred_col}
    if study=='Section 03':required.add('Family')
    absent=required.difference(original.columns)
    if absent:raise ValueError(f'{path.name} lacks required columns: {sorted(absent)}')
    d=original.copy()
    d=d.rename(columns={pred_col:'Forecast'})
    if 'Family' not in d:d['Family']='validation_selected_family'
    for col in ('Target_Week','Week_Monday'):
        d[col]=pd.to_datetime(d[col],errors='raise').dt.normalize()
    if d[['Market','Variant','Family']].isna().any().any():raise ValueError('Missing market/model identifiers')
    d['Market']=d['Market'].astype(str).str.strip()
    for col in ('Forecast','Actual'):
        d[col]=pd.to_numeric(d[col],errors='raise')
    if not np.isfinite(d[['Actual','Forecast']].to_numpy()).all():raise ValueError('Missing/nonfinite predictions')
    if (d['Actual']<=0).any():raise ValueError('Actual prices must be positive')
    if (d['Target_Week'] != d['Week_Monday']+pd.Timedelta(days=7)).any():
        raise ValueError('Forecast origin and target date are not exactly one week apart')
    if (d['Target_Week']>CUTOFF).any():raise ValueError('Test dates exceed the study cutoff')
    if d.duplicated(['Variant','Family',*KEYS]).any():raise ValueError('Duplicate predictions by model and market-week')
    d['Error']=d['Forecast']-d['Actual']
    d['AbsError']=np.abs(d['Error'])
    d['SqError']=d['Error']**2
    d['Study']=study
    # Every model must predict the same exact observed population within a study.
    reference=None
    for _,subset in d.groupby(['Variant','Family']):
        target=subset[KEYS+['Actual']].sort_values(KEYS).reset_index(drop=True)
        if reference is None:reference=target
        elif not reference.equals(target):
            raise ValueError(f'{study}: compared models do not share identical market-weeks and targets')
    return d.sort_values(['Variant','Family',*KEYS]).reset_index(drop=True)


def score_models(pred:pd.DataFrame)->pd.DataFrame:
    rows=[]
    for (study,variant,family),d in pred.groupby(['Study','Variant','Family'],sort=True):
        y=d['Actual'].to_numpy()
        p=d['Forecast'].to_numpy()
        rows.append({'Study':study,'Variant':variant,'Family':family,
           'N_market_weeks':len(d),'N_weeks':d['Target_Week'].nunique(),
           'MAE':float(np.mean(abs(y-p))),'RMSE':float(np.sqrt(np.mean((y-p)**2))),
           'R2':float(r2_score(y,p)) if len(d)>1 else np.nan,
           'Signed_Bias':float(np.mean(p-y)),
           'P90_AbsoluteError':float(np.quantile(abs(y-p),.90))})
    return pd.DataFrame(rows)


def match_pairs(pred:pd.DataFrame, left_variant:str, right_variant:str,
                left_family:Optional[str]=None,right_family:Optional[str]=None)->pd.DataFrame:
    a=pred[pred['Variant']==left_variant].copy()
    b=pred[pred['Variant']==right_variant].copy()
    if left_family is not None:a=a[a['Family']==left_family]
    if right_family is not None:b=b[b['Family']==right_family]
    if a.empty or b.empty:raise ValueError('One comparison arm is missing')
    if a.duplicated(KEYS).any() or b.duplicated(KEYS).any():
        raise ValueError('Comparison must select precisely one model for each variant')
    merged=a[KEYS+['Actual','AbsError','Error']].merge(
      b[KEYS+['Actual','AbsError','Error']],on=KEYS,validate='one_to_one',
      suffixes=('_reference','_extended'),how='outer',indicator=True)
    if not merged['_merge'].eq('both').all():raise ValueError('Comparison arms have different test rows')
    if not np.allclose(merged['Actual_reference'],merged['Actual_extended'],rtol=0,atol=1e-9):
        raise ValueError('Comparison arms have different true target prices')
    merged['Improvement']=(merged['AbsError_reference']-merged['AbsError_extended'])
    return merged.sort_values(KEYS).reset_index(drop=True)


def block_bootstrap_paired(merged:pd.DataFrame,cfg:EvaluationConfig,
                           seed_offset:int=0)->dict:
    # Aggregate per market-week onto one value per target week, then resample
    # whole contiguous WEEK blocks: shared market disturbances remain paired.
    weekly=(merged.groupby('Target_Week',sort=True)['Improvement'].mean().to_numpy(dtype=float))
    n=len(weekly)
    mean=float(np.mean(weekly))
    if n<cfg.minimum_bootstrap_weeks:
        return {'N_weeks':n,'Weekly_Mean_Improvement':mean,
                'CI_Lower':np.nan,'CI_Upper':np.nan,'Approx_P_value':np.nan,
                'Status':'insufficient_weeks'}
    length=min(cfg.bootstrap_block_weeks,max(1,n//2))
    if length<1:raise ValueError('Invalid bootstrap block length')
    rng=np.random.default_rng(cfg.random_state+seed_offset)
    bootstrap=np.empty(cfg.bootstrap_repetitions)
    # Circular overlapping blocks preserve short-range temporal structure.
    for rep in range(cfg.bootstrap_repetitions):
        starts=rng.integers(0,n,size=int(np.ceil(n/length)))
        idx=np.concatenate([(start+np.arange(length))%n for start in starts])[:n]
        bootstrap[rep]=weekly[idx].mean()
    tail=(1-cfg.interval_level)/2
    lo,hi=np.quantile(bootstrap,[tail,1-tail])
    centered=bootstrap-mean
    # Two-sided null-centered bootstrap tail probability (approximation).
    p=(1+np.sum(np.abs(centered)>=abs(mean)))/(cfg.bootstrap_repetitions+1)
    return {'N_weeks':n,'Weekly_Mean_Improvement':mean,
            'CI_Lower':float(lo),'CI_Upper':float(hi),
            'Approx_P_value':float(p),'Status':'evaluated'}


def holm_adjust(pvalues:list[float])->list[float]:
    arr=np.asarray(pvalues,dtype=float)
    out=np.full(len(arr),np.nan)
    ids=np.flatnonzero(np.isfinite(arr))
    if not len(ids):return out.tolist()
    ordered=ids[np.argsort(arr[ids])]
    step=[]
    for k,i in enumerate(ordered):step.append((len(ordered)-k)*arr[i])
    fixed=np.maximum.accumulate(step)
    out[ordered]=np.minimum(1,fixed)
    return out.tolist()


def comparison_record(pred:pd.DataFrame,reference:str,extended:str,
                      cfg:EvaluationConfig, left_family=None,right_family=None,
                      analysis:str='',seed_offset:int=0,enable_inference=True)->dict:
    matched=match_pairs(pred,reference,extended,left_family,right_family)
    stat=block_bootstrap_paired(matched,cfg,seed_offset)
    out={'Study':pred['Study'].iloc[0],'Contrast':analysis or f'{reference} vs {extended}',
         'Reference':reference,'Extended':extended,
         'Reference_family':left_family or '', 'Extended_family':right_family or '',
         'N_market_weeks':len(matched),
         'Reference_MAE':float(matched.AbsError_reference.mean()),
         'Extended_MAE':float(matched.AbsError_extended.mean()),
         'MAE_Reduction':float(matched.Improvement.mean()),**stat}
    if not enable_inference:
        out.update({'CI_Lower':np.nan,'CI_Upper':np.nan,'Approx_P_value':np.nan,
                    'Status':'descriptive_only_insufficient_annotation_coverage'})
    return out


def choose_validation_family(validation_path:Path)->tuple[str,pd.DataFrame]:
    d=pd.read_csv(validation_path)
    expected={'Variant','Family','MAE'}
    if not expected.issubset(d):raise ValueError('Section 03 validation table incomplete')
    candidates=d[(d['Variant']==S03_US)&(d['Family']!='Persistence')].copy()
    if candidates.empty:raise ValueError('No cross-regional validation-selected model family')
    family=str(candidates.sort_values(['MAE','Family']).iloc[0]['Family'])
    return family,candidates


def news_coverage(inputs:dict, pred04:Optional[pd.DataFrame],cfg:EvaluationConfig)->dict:
    status={'Section_04_available':pred04 is not None,
            'LLM_labels_file_available':inputs.get('s04_llm_labels') is not None,
            'Test_origin_weeks':0,'LLM_labeled_test_weeks':0,
            'LLM_test_week_coverage_fraction':0.0,
            'Total_schema_valid_labels':None,'Total_attempted_labels':None,
            'Distinct_valid_impact_values':None,'Nonzero_valid_impact_labels':None,
            'Sufficient_for_inference':False,'Coverage_note':'Section 04 outputs not available'}
    if pred04 is None:return status
    weeks=sorted(pred04['Week_Monday'].drop_duplicates())
    status['Test_origin_weeks']=len(weeks)
    path=inputs.get('s04_news_features')
    if path is None:
        status['Coverage_note']='No source-backed Section 04 weekly coverage table; LLM inference disabled'
        return status
    week_df=pd.read_csv(path)
    if not {'Week_Monday','News_LLM_Articles'}.issubset(week_df):
        status['Coverage_note']='No LLM coverage column available; inference disabled'
        return status
    week_df['Week_Monday']=pd.to_datetime(week_df.Week_Monday,errors='raise').dt.normalize()
    if week_df.Week_Monday.duplicated().any():raise ValueError('Duplicate news origin week rows')
    lweek=week_df.set_index('Week_Monday')['News_LLM_Articles'].reindex(weeks).fillna(0)
    observed=int((lweek>0).sum())
    status['LLM_labeled_test_weeks']=observed
    status['LLM_test_week_coverage_fraction']=observed/len(weeks) if weeks else 0.0
    if inputs.get('s04_llm_labels') is not None:
        labels=pd.read_csv(inputs['s04_llm_labels'])
        if 'status' in labels:
            status['Total_attempted_labels']=len(labels)
            valid_labels=labels.loc[labels['status'].eq('valid')]
            status['Total_schema_valid_labels']=len(valid_labels)
            if 'impact' in valid_labels:
                numeric_impact=pd.to_numeric(valid_labels['impact'],errors='coerce').dropna()
                status['Distinct_valid_impact_values']=int(numeric_impact.nunique())
                status['Nonzero_valid_impact_labels']=int(numeric_impact.ne(0).sum())
    enough=(observed>=cfg.minimum_llm_covered_test_weeks and
            status['LLM_test_week_coverage_fraction']>=cfg.low_llm_coverage_threshold)
    status['Sufficient_for_inference']=bool(enough)
    status['Coverage_note']=('Limited news sample: descriptive LLM ablation only'
                  if not enough else 'Predefined coverage screening satisfied; conclusions remain associative')
    if status['Nonzero_valid_impact_labels']==0 and status['Total_schema_valid_labels']:
        status['Coverage_note'] += '; all current-version LLM directional impact labels equal zero' 
    return status


def comparisons_03(pred03:pd.DataFrame,cfg:EvaluationConfig)->pd.DataFrame:
    families=sorted(pred03['Family'].unique())
    records=[]
    for j,family in enumerate(families):
        records.append(comparison_record(pred03,S03_BASE,S03_US,cfg,family,family,
                           f'U.S. features within {family}',j))
    a=pd.DataFrame(records)
    a['Holm_Approx_P']=holm_adjust(a['Approx_P_value'].tolist())
    return a


def persistence_contrasts_03(pred03:pd.DataFrame,cfg:EvaluationConfig)->pd.DataFrame:
    families=sorted(set(pred03['Family'])-{'Persistence'})
    records=[]
    for j,f in enumerate(families):
        # Same feature variant; persistence forecast is repeated across variants.
        records.append(comparison_record(pred03,S03_US,S03_US,cfg,'Persistence',f,
                       f'{f} vs persistence (Ontario+U.S.)',100+j))
    d=pd.DataFrame(records)
    d['Holm_Approx_P']=holm_adjust(d['Approx_P_value'].tolist())
    return d


def comparisons_04(pred04:pd.DataFrame,cfg:EvaluationConfig,coverage:dict)->pd.DataFrame:
    # The corrected Section 04 analysis reuses a test interval whose initial
    # results had already been inspected. These are exploratory comparisons,
    # not confirmatory hypothesis tests; deliberately do not report p-values.
    contrasts=[(S04_BASE,S04_US,'U.S. regional inputs'),
               (S04_US,S04_GKG,'GDELT metadata'),
               (S04_GKG,S04_LLM,'LLM-derived event annotations')]
    records=[]
    for j,(a,b,name) in enumerate(contrasts):
        record=comparison_record(pred04,a,b,cfg,analysis=name,
                                 seed_offset=200+j,enable_inference=False)
        record['Status']='exploratory_only_previously_reviewed_test_period'
        if j==2 and not coverage['Sufficient_for_inference']:
            record['Status']='exploratory_only_sparse_llm_coverage_and_reviewed_test'
        records.append(record)
    d=pd.DataFrame(records)
    d['Holm_Approx_P']=np.nan
    return d


def city_diagnostics(pred03:pd.DataFrame,family:str)->tuple[pd.DataFrame,pd.DataFrame]:
    d=pred03[(pred03.Variant==S03_US)&(pred03.Family==family)].copy()
    rows=[]
    for market,g in d.groupby('Market',sort=True):
        err=g.Error.to_numpy()
        rows.append({'Market':market,'N_market_weeks':len(g),
                     'MAE':float(np.mean(abs(err))),
                     'RMSE':float(np.sqrt(np.mean(err**2))),
                     'Signed_Bias':float(np.mean(err)),
                     'P90_AbsoluteError':float(np.quantile(abs(err),.9))})
    result=pd.DataFrame(rows).sort_values('MAE').reset_index(drop=True)
    if result.empty:raise ValueError('No market results for validation-selected family')
    summary=pd.DataFrame([{
        'Family_selected_from_validation':family,
        'N_markets':len(result),
        'Min_Market_MAE':float(result.MAE.min()),
        'Max_Market_MAE':float(result.MAE.max()),
        'Market_MAE_Gap':float(result.MAE.max()-result.MAE.min()),
        'Max_Min_Market_MAE_Ratio':(float(result.MAE.max()/result.MAE.min())
                   if float(result.MAE.min())>0 else np.nan),
    }])
    return result,summary


def large_error_table(pred03:pd.DataFrame,family:str,n:int=15)->pd.DataFrame:
    d=pred03[(pred03.Variant==S03_US)&(pred03.Family==family)]
    return d.nlargest(n,'AbsError')[['Target_Week','Market','Actual','Forecast','Error','AbsError']].reset_index(drop=True)


def volatility_diagnostics(pred03:pd.DataFrame,family:str,inputs:dict,cfg:EvaluationConfig)->tuple[pd.DataFrame,str]:
    tr=inputs.get('s02_train');te=inputs.get('s02_test')
    if not tr or not te:
        return pd.DataFrame(), 'Section 02 training/test snapshots unavailable: volatility diagnostic not estimated.'
    train=pd.read_csv(tr)
    test=pd.read_csv(te)
    for name,table in (('train',train),('test',test)):
        needed={'Target_Week','Market','Price_current','Target_next_week'}
        if not needed.issubset(table):raise ValueError(f'Section 02 {name} file lacks required regime columns')
        table['Target_Week']=pd.to_datetime(table.Target_Week,errors='raise').dt.normalize()
    threshold=float(np.quantile(abs(train.Target_next_week-train.Price_current),
                                 cfg.extreme_week_threshold_quantile))
    if threshold<=0:return pd.DataFrame(),'Volatility threshold is nonpositive; diagnostic omitted.'
    reference=pred03[(pred03.Variant==S03_US)&(pred03.Family.isin(['Persistence',family]))]
    linked=reference.merge(test[KEYS+['Price_current']],on=KEYS,validate='many_to_one',how='left')
    if linked.Price_current.isna().any():raise ValueError('Section 02 test snapshot disagrees with Section 03 test observations')
    linked['Absolute_Observed_Weekly_Change']=(linked.Actual-linked.Price_current).abs()
    linked['Regime']=np.where(linked.Absolute_Observed_Weekly_Change>=threshold,
                              'High realized price movement','Other weeks')
    rows=[]
    for (fam,regime),g in linked.groupby(['Family','Regime']):
        rows.append({'Family':fam,'Regime':regime,'Train_Derived_90thPercentile_Threshold':threshold,
                     'N_market_weeks':len(g),'MAE':float(g.AbsError.mean()),
                     'RMSE':float(np.sqrt(np.mean(g.Error**2)))})
    return pd.DataFrame(rows),('High-change group uses a cutoff defined solely from Section 02 training prices; '
              'realized change groups are ex post failure diagnostics, not forecasting features.')


def plot_03(stage:Path,scores:pd.DataFrame,comps:pd.DataFrame,cities:pd.DataFrame,
            pred03:pd.DataFrame,family:str)->list[Path]:
    out=Path(stage)/'outputs'/'figures';out.mkdir(parents=True,exist_ok=True)
    paths=[]
    view=scores[(scores.Study=='Section 03')&(scores.Variant==S03_US)]
    fig,ax=plt.subplots(figsize=(9,4.5))
    ax.bar(view.Family,view.MAE)
    ax.set(title='Figure 1. Held-out Ontario forecast MAE by model family',
           ylabel='MAE (CAD cents/litre)')
    ax.tick_params(axis='x',rotation=20);ax.grid(axis='y',alpha=.2)
    fig.tight_layout();p=out/'figure_01_holdout_mae.png';fig.savefig(p,dpi=170);plt.close(fig);paths.append(p)
    fig,ax=plt.subplots(figsize=(9,4.5))
    x=np.arange(len(comps))
    means=comps.MAE_Reduction.to_numpy()
    lo=comps.CI_Lower.to_numpy();hi=comps.CI_Upper.to_numpy()
    valid=np.isfinite(lo)&np.isfinite(hi)
    ax.bar(x,means)
    if valid.any():
        ax.errorbar(x[valid],means[valid],yerr=[means[valid]-lo[valid],hi[valid]-means[valid]],
                    fmt='none',ecolor='black',capsize=3)
    ax.axhline(0,color='black',linewidth=1)
    ax.set(xticks=x,xticklabels=comps.Reference_family.tolist(),
           ylabel='MAE reduction (CAD cents/litre)',
           title='Figure 2. U.S. feature ablation: week-block confidence intervals')
    ax.tick_params(axis='x',rotation=16);ax.grid(axis='y',alpha=.2)
    fig.tight_layout();p=out/'figure_02_us_ablation_ci.png';fig.savefig(p,dpi=170);plt.close(fig);paths.append(p)
    fig,ax=plt.subplots(figsize=(9,max(4.2,0.35*len(cities)+1)))
    ax.barh(cities.Market,cities.MAE)
    ax.set(title=f'Figure 3. Ontario market-level prediction error ({family})',
           xlabel='MAE (CAD cents/litre)')
    ax.grid(axis='x',alpha=.2)
    fig.tight_layout();p=out/'figure_03_city_mae.png';fig.savefig(p,dpi=170);plt.close(fig);paths.append(p)
    city='Toronto' if 'Toronto' in set(cities.Market) else cities.Market.iloc[0]
    a=pred03[(pred03.Variant==S03_US)&(pred03.Family==family)&(pred03.Market==city)].sort_values('Target_Week')
    fig,ax=plt.subplots(figsize=(11,4.5))
    ax.plot(a.Target_Week,a.Actual,label='Observed',linewidth=1.8)
    ax.plot(a.Target_Week,a.Forecast,label='Validation-selected model',linewidth=1.2)
    ax.set(title=f'Figure 4. Held-out forecast errors through time ({city})',
           ylabel='Gasoline price (CAD cents/litre)',xlabel='Target week')
    ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();p=out/'figure_04_actual_vs_predicted.png';fig.savefig(p,dpi=170);plt.close(fig);paths.append(p)
    return paths


def plot_04(stage:Path,comp04:pd.DataFrame,coverage:dict)->list[Path]:
    out=Path(stage)/'outputs'/'figures';out.mkdir(parents=True,exist_ok=True)
    fig,ax=plt.subplots(figsize=(9,4.6))
    x=np.arange(len(comp04))
    ax.bar(x,comp04.MAE_Reduction)
    ax.axhline(0,color='black',lw=1)
    ax.set(xticks=x,xticklabels=comp04.Contrast.tolist(),
          title='Figure 5. News-era paired feature ablation effects',
          ylabel='Paired test MAE reduction (CAD cents/litre)')
    ax.tick_params(axis='x',rotation=18)
    ax.grid(axis='y',alpha=.2)
    fig.tight_layout();p=out/'figure_05_news_era_ablation.png';fig.savefig(p,dpi=170);plt.close(fig)
    return [p]


def export_all(stage:Path,inputs:dict,config:EvaluationConfig,analysis:dict)->dict:
    stage=Path(stage);tables=stage/'outputs'/'tables';reports=stage/'outputs'/'reports'
    tables.mkdir(parents=True,exist_ok=True);reports.mkdir(parents=True,exist_ok=True)
    files={}
    names={
      'metrics03':'table_01_section03_holdout_performance.csv',
      'paired03':'table_02_section03_us_ablation_bootstrap.csv',
      'baseline03':'table_03_section03_vs_persistence.csv',
      'city03':'table_04_market_level_error_audit.csv',
      'citysummary':'table_05_market_disparity_summary.csv',
      'largest03':'table_06_largest_forecast_errors.csv',
      'volatility':'table_07_regime_stress_test.csv',
      'metrics04':'table_08_section04_news_era_performance.csv',
      'paired04':'table_09_news_era_ablation_bootstrap.csv',
    }
    for key,name in names.items():
        value=analysis.get(key)
        if isinstance(value,pd.DataFrame) and not value.empty:
            f=tables/name;value.to_csv(f,index=False,float_format='%.10g',date_format='%Y-%m-%d');files[key]=f
    manifest={
      'study':'A News-Augmented Hybrid Machine Learning Framework for Regional Gasoline Price Forecasting',
      'section':'05 — Performance Evaluation, Statistical Validation and Regional Audit',
      'researchers':['Rion Rodrigues','Daud Adhami'],
      'course':'MENG-4040-0NA','professor':'Weijing Ma',
      'configuration':asdict(config),
      'source_files':[{ 'logical_name':key, 'relative_path':str(path.relative_to(find_project_root(stage))).replace('\\','/'),
                        'sha256':hash_file(path)} for key,path in inputs.items() if path is not None],
      'analysis_availability':{
          'Section_03':'complete_from_recorded_predictions',
          'Section_04':('complete_from_recorded_predictions' if analysis.get('pred04') is not None
                        else 'pending_recorded_predictions'),
          'LLM_evidence_coverage':analysis['coverage'],
      },
      'statistical_method':'Section 03: equal-weighted weekly differences, 4-week circular moving-block bootstrap (2000 draws), approximate null-centered p-values and Holm adjustment. Corrected Section 04: descriptive paired MAE contrasts only because the test period was previously inspected; no confirmatory p-values.',
      'design_note':'Section 03 and Section 04 use non-identical historical test windows; their MAE values are not directly comparable.',
      'outputs':[str(p.relative_to(stage)).replace('\\','/') for p in files.values()],
      'figures':[str(p.relative_to(stage)).replace('\\','/') for p in analysis['figures']],
      'environment':{'python':platform.python_version(),'pandas':pd.__version__,'numpy':np.__version__},
    }
    dest=reports/'section05_evaluation_manifest.json'
    dest.write_text(json.dumps(manifest,indent=2,default=str),encoding='utf8')
    # All textual findings are strictly data-derived.
    chosen=analysis['family03']
    t=analysis['metrics03'].set_index(['Variant','Family'])
    p=t.loc[(S03_US,'Persistence')]
    f=t.loc[(S03_US,chosen)]
    disparity=analysis['citysummary'].iloc[0]
    text=(
       '# Section 05 — Statistical Evaluation and Error Analysis\n\n'
       '## Study design\n'
       'The Section 03 and Section 04 studies use separate chronological held-out intervals. '
       'All statistical comparisons reported here pair models evaluated on identical observed market-weeks '
       'within the same study. Statistical procedures do not re-fit models or use the test set for model selection.\n\n'
       '## Section 03: Original-price-study holdout\n'
       f'The persistence model achieved MAE {p.MAE:.3f} and RMSE {p.RMSE:.3f} CAD cents/litre. '
       f'The model family chosen by the pre-existing validation record ({chosen}) achieved MAE '
       f'{f.MAE:.3f} and RMSE {f.RMSE:.3f} on {int(f.N_market_weeks):,} held-out market-weeks. '
       f'Across {int(disparity.N_markets)} Ontario markets, the minimum and maximum MAE were '
       f'{disparity.Min_Market_MAE:.3f} and {disparity.Max_Market_MAE:.3f} CAD cents/litre, '
       f'respectively (gap {disparity.Market_MAE_Gap:.3f}). These group-level differences '
       'describe unequal predictive reliability across locations; they do not demonstrate '
       'demographic bias or establish a causal mechanism.\n\n'
       '## Inferential protocol\n'
       'For pre-specified same-market-week comparisons, the difference in absolute errors is '
       'averaged within each target week and bootstrapped using four-week circular blocks to '
       'partially retain serial dependence. The 95% percentile intervals and null-centered '
       'approximate p values are reported with Holm adjustments. Observed estimates and '
       'confidence intervals remain conditional on this chosen block length and holdout period.\n\n'
    )
    if analysis.get('pred04') is None:
        text+=('## Section 04: news-era evaluation status\n'
           'The Section 04 matched news-era prediction artifact was not found. Therefore, '
           'the news and LLM feature-ablation results are **not available** in this submission. '
           'No news-induced performance improvement is claimed. The existing Section 03 results '
           'remain valid independent of this unfinished analysis.\n\n')
    else:
        d=analysis['paired04'].set_index('Contrast')
        v=d.loc['LLM-derived event annotations']
        c=analysis['coverage']
        text+=('## Section 04: news-era ablation\n'
           f'The news-era matched sample included {int(v.N_market_weeks):,} market-week rows '
           f'across {int(v.N_weeks)} held-out weeks. Adding LLM-derived features to GDELT '
           f'metadata changed MAE by {v.MAE_Reduction:+.3f} CAD cents/litre '
           '(positive means the full model has lower error). '
           f'Valid LLM annotations were available in {c["LLM_labeled_test_weeks"]} of '
           f'{c["Test_origin_weeks"]} held-out forecast-origin weeks. '
           f'{c["Coverage_note"]}. Corrected Section 04 provides a separate annotation coverage '
           'indicator, but missing LLM labels still carry zero-valued derived features; zeros are '
           'not evidence of neutral real-world news. The corrected Section 04 analysis was performed '
           'after initial inspection of the same test interval and remains exploratory rather than '
           'a fresh confirmatory test. These observations are associations, not causal estimates.\n\n')
    text+=('## Interpretation and ethics\n'
        'Large absolute errors and realized large price changes are analyzed descriptively; '
        'the high-change threshold is obtained from training-period labels only. '
        'Regional disparity is assessed using error rates per Ontario market, not protected-class demographics. '
        'The project should not be used as an authoritative retail-price quote or consumer financial guidance, '
        'especially when rapid supply shocks or missing news coverage occur.\n')
    report_path=reports/'section05_empirical_summary.md'
    report_path.write_text(text,encoding='utf8')
    return {'manifest':dest,'empirical_summary':report_path,'tables':files}


def run_section05(stage:Path,cfg:EvaluationConfig=EvaluationConfig())->dict:
    stage=Path(stage).resolve()
    root=find_project_root(stage)
    inputs=locate_inputs(root)
    pred03=normalize_predictions(inputs['s03_predictions'],'Section 03')
    family,validation=choose_validation_family(inputs['s03_validation'])
    if family not in set(pred03.Family):raise ValueError('Validation-selected family not in Section 03 test predictions')
    metrics03=score_models(pred03)
    paired03=comparisons_03(pred03,cfg)
    baseline03=persistence_contrasts_03(pred03,cfg)
    city03,citysummary=city_diagnostics(pred03,family)
    largest03=large_error_table(pred03,family)
    volatility,vol_note=volatility_diagnostics(pred03,family,inputs,cfg)
    pred04=None
    metrics04=pd.DataFrame()
    paired04=pd.DataFrame()
    if inputs['s04_predictions'] is not None:
        pred04=normalize_predictions(inputs['s04_predictions'],'Section 04')
        expected={'Persistence',S04_BASE,S04_US,S04_GKG,S04_LLM}
        if not expected.issubset(set(pred04.Variant)):
            raise ValueError('Section 04 test artifact does not contain all pre-specified ablation variants')
        metrics04=score_models(pred04)
    coverage=news_coverage(inputs,pred04,cfg)
    if pred04 is not None:
        paired04=comparisons_04(pred04,cfg,coverage)
    figures=plot_03(stage,metrics03,paired03,city03,pred03,family)
    if pred04 is not None:figures+=plot_04(stage,paired04,coverage)
    analysis={'pred03':pred03,'metrics03':metrics03,'paired03':paired03,
              'baseline03':baseline03,'family03':family,'validation03':validation,
              'city03':city03,'citysummary':citysummary,'largest03':largest03,
              'volatility':volatility,'volatility_note':vol_note,
              'pred04':pred04,'metrics04':metrics04,'paired04':paired04,
              'coverage':coverage,'figures':figures,'inputs':inputs}
    analysis['exports']=export_all(stage,inputs,cfg,analysis)
    return analysis
