"""Reproducible, point-in-time constrained model-development experiments.

Project: A News-Augmented Hybrid Machine Learning Framework for Regional
Gasoline Price Forecasting. MENG-4040-0NA, Fall 2026.
Researchers: Rion Rodrigues and Daud Adhami.

Section 03 compares Ontario-only and Ontario-plus-U.S. price predictors using
exactly matching city-weeks. The Section 02 datasets and partitions are never
modified. No forecasts are reported until actual data have been loaded.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from hashlib import sha256
from pathlib import Path
import json
import os
import platform
import time
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = 'Target_next_week'
DATE_COLUMNS = ('Week_Monday', 'Target_Week')
KEY_COLUMNS = ['Week_Monday', 'Target_Week', 'Market', TARGET]
ONTARIO_FEATURES = [
    'Price_current', 'Price_lag_1', 'Price_lag_2', 'Price_lag_4',
    'Price_lag_8', 'Trailing_mean_4', 'Trailing_mean_8',
    'Trailing_std_4', 'Change_1wk', 'Change_4wk',
    'Week_sin', 'Week_cos',
]
EIA_REGIONS = ['US','East_Coast','Midwest','Gulf_Coast','Rocky_Mountain','West_Coast']
EIA_FEATURES = [
    f'EIA_{region}_{item}'
    for region in EIA_REGIONS
    for item in ('lag_1', 'change_1wk_lag_1', 'change_4wk_lag_1')
]
VARIANTS = ['ontario_only_matched','cross_regional_matched']
SPLITS = ['train','validation','test']

@dataclass(frozen=True)
class ExperimentConfig:
    random_state: int = 42
    selection_metric: str = 'MAE'
    data_cutoff: str = '2026-11-30'
    max_train_val_model_configs: int = 7


def file_sha256(path: Path) -> str:
    h = sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def _normalized_name(x: str) -> str:
    return ''.join(ch for ch in x.lower() if ch.isalnum())


def find_project_root(stage_root: Path) -> Path:
    """Find an ancestor named ML Project; otherwise use stage parent."""
    stage = Path(stage_root).resolve()
    for candidate in [stage,*stage.parents]:
        if _normalized_name(candidate.name) == 'mlproject':
            return candidate
    return stage.parent


def locate_section02_data(project_root: Path) -> dict:
    """Find the unique Section 02 dataset directory within nested user folders.

    Never silently choose among snapshots or synthetic fixtures.
    """
    root = Path(project_root).resolve()
    required = [f'{variant}_{split}.csv' for variant in VARIANTS for split in SPLITS]
    optional = [f'ontario_only_full_{split}.csv' for split in SPLITS]
    locations = []
    for train in root.rglob('ontario_only_matched_train.csv'):
        if any(piece in {'.git', '.ipynb_checkpoints', '__pycache__', 'tests'} for piece in train.parts):
            continue
        folder = train.parent
        if all((folder / f).is_file() for f in required):
            locations.append(folder.resolve())
    locations = list(dict.fromkeys(locations))
    if not locations:
        raise FileNotFoundError(
            'Section 02 model-ready CSVs were not found below '+str(root)
            +'. Required: '+', '.join(required)
            +'. Run the completed Section 02 export cell before Section 03.'
        )
    if len(locations)!=1:
        raise ValueError('Multiple Section 02 dataset directories found. Select one verified snapshot: '+
                         '; '.join(str(p) for p in locations))
    folder=locations[0]
    paths = {variant:{split:folder/f'{variant}_{split}.csv' for split in SPLITS} for variant in VARIANTS}
    paths['ontario_only_full']={split:folder/f'ontario_only_full_{split}.csv' for split in SPLITS if (folder/f'ontario_only_full_{split}.csv').is_file()}
    return paths


def _read_validate(path: Path, numeric_features: list[str]) -> pd.DataFrame:
    df=pd.read_csv(path,low_memory=False)
    required = set(KEY_COLUMNS+numeric_features)
    absent=sorted(required-set(df.columns))
    if absent:
        raise ValueError(f'{path.name}: missing features/columns {absent}')
    for col in DATE_COLUMNS:
        df[col]=pd.to_datetime(df[col],errors='coerce').dt.normalize()
        if df[col].isna().any():
            raise ValueError(f'{path.name}: invalid date in {col}')
        if (df[col].dt.weekday != 0).any():
            raise ValueError(f'{path.name}: weekly dates must be Mondays')
    if not (df['Target_Week'] == df['Week_Monday']+pd.Timedelta(days=7)).all():
        raise ValueError(f'{path.name}: target must be exactly one calendar week ahead')
    if df.duplicated(['Target_Week','Market']).any():
        raise ValueError(f'{path.name}: duplicate market-target week')
    df['Market']=df['Market'].astype(str).str.strip()
    if df['Market'].eq('').any() or df['Market'].eq('nan').any():
        raise ValueError(f'{path.name}: invalid market label')
    for col in numeric_features+[TARGET]:
        df[col]=pd.to_numeric(df[col],errors='coerce')
    numeric=df[numeric_features+[TARGET]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError(f'{path.name}: missing or nonfinite predictors/targets')
    if not (df[TARGET]>0).all():
        raise ValueError(f'{path.name}: target prices must be positive')
    if not (df['Price_current']>0).all():
        raise ValueError(f'{path.name}: current prices must be positive')
    if (df['Target_Week']>pd.Timestamp('2026-11-30')).any():
        raise ValueError(f'{path.name}: target data newer than study cutoff')
    return df.sort_values(['Target_Week','Market']).reset_index(drop=True)


def load_and_validate(paths:dict) -> tuple[dict, pd.DataFrame]:
    data={}
    audit=[]
    for variant in VARIANTS:
        cols=ONTARIO_FEATURES+(EIA_FEATURES if variant=='cross_regional_matched' else [])
        data[variant]={}
        for split in SPLITS:
            p=paths[variant][split]
            frame=_read_validate(p,cols)
            if frame.empty:
                raise ValueError(f'{p.name}: empty data split')
            data[variant][split]=frame
            audit.append({
                'Variant':variant,'Split':split,'Observations':len(frame),
                'Ontario_markets':int(frame['Market'].nunique()),
                'Distinct_target_weeks':int(frame['Target_Week'].nunique()),
                'First_target_week':str(frame['Target_Week'].min().date()),
                'Last_target_week':str(frame['Target_Week'].max().date()),
            })
        x=data[variant]
        if not (x['train']['Target_Week'].max()<x['validation']['Target_Week'].min()
                and x['validation']['Target_Week'].max()<x['test']['Target_Week'].min()):
            raise ValueError(f'{variant}: temporal train-validation-test overlap')
    for split in SPLITS:
        left=data[VARIANTS[0]][split][KEY_COLUMNS]
        right=data[VARIANTS[1]][split][KEY_COLUMNS]
        if not left.equals(right):
            raise ValueError(f'Paired baseline and extended {split} observations do not match exactly')
    return data,pd.DataFrame(audit)


def metrics(y_true, y_pred) -> dict:
    actual=np.asarray(y_true,dtype=float)
    predicted=np.asarray(y_pred,dtype=float)
    if actual.shape != predicted.shape or len(actual)==0:
        raise ValueError('Metric arrays must have same nonzero length')
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError('Metric input contains nonfinite values')
    return {
        'MAE':float(mean_absolute_error(actual,predicted)),
        'RMSE':float(np.sqrt(mean_squared_error(actual,predicted))),
        'R2':float(r2_score(actual,predicted)),
        'Bias':float(np.mean(predicted-actual)),
    }


def feature_columns(variant:str)->list[str]:
    if variant not in VARIANTS:
        raise ValueError('Unknown variant '+variant)
    return ONTARIO_FEATURES+(EIA_FEATURES if variant=='cross_regional_matched' else [])+['Market']


def _pipeline(estimator, variant:str, scaled:bool) -> Pipeline:
    numeric=feature_columns(variant)[:-1]
    transformer = ColumnTransformer(
        [('num',StandardScaler() if scaled else 'passthrough',numeric),
         ('market',OneHotEncoder(handle_unknown='ignore',sparse_output=False),['Market'])],
        remainder='drop', sparse_threshold=0.0,
    )
    return Pipeline([('preprocessing',transformer),('regressor',estimator)])


def make_model(family:str, setting:str, variant:str, seed:int=42):
    if family=='Linear Regression':
        if setting!='standard':raise ValueError('Unknown linear setting')
        return _pipeline(LinearRegression(),variant,True)
    if family=='Random Forest':
        choices={
            'moderate_depth':dict(n_estimators=120,max_depth=12,min_samples_leaf=4),
            'greater_depth':dict(n_estimators=160,max_depth=20,min_samples_leaf=2),
        }
        if setting not in choices: raise ValueError('Unknown forest setting')
        return _pipeline(RandomForestRegressor(**choices[setting],random_state=seed,n_jobs=-1),variant,False)
    if family=='Gradient Boosting':
        choices={
            'moderate_regularization':dict(max_iter=120,max_leaf_nodes=15,l2_regularization=2.0,learning_rate=.06),
            'more_flexible':dict(max_iter=180,max_leaf_nodes=31,l2_regularization=.5,learning_rate=.06),
        }
        if setting not in choices: raise ValueError('Unknown gradient-boosting setting')
        return _pipeline(HistGradientBoostingRegressor(**choices[setting],random_state=seed,early_stopping=False),variant,False)
    if family=='Neural Network':
        choices={
            'single_hidden_layer':dict(hidden_layer_sizes=(24,),alpha=.02,max_iter=220),
            'two_hidden_layers':dict(hidden_layer_sizes=(32,16),alpha=.05,max_iter=260),
        }
        if setting not in choices: raise ValueError('Unknown neural-network setting')
        net = MLPRegressor(**choices[setting],activation='relu',solver='adam',learning_rate_init=.002,
                           early_stopping=False,tol=1e-4,n_iter_no_change=20,random_state=seed)
        # Scale both input variables and the training target for neural-network conditioning.
        return TransformedTargetRegressor(regressor=_pipeline(net,variant,True),transformer=StandardScaler())
    raise ValueError(f'Unknown model family: {family}')

MODEL_GRID = {
    'Linear Regression':['standard'],
    'Random Forest':['moderate_depth','greater_depth'],
    'Gradient Boosting':['moderate_regularization','more_flexible'],
    'Neural Network':['single_hidden_layer','two_hidden_layers'],
}


def candidate_validation(data:dict, config:ExperimentConfig=ExperimentConfig()) -> tuple[pd.DataFrame,pd.DataFrame]:
    """Choose hyperparameters using TRAIN->VALIDATION only (test never read)."""
    results=[]
    forecasts=[]
    for variant in VARIANTS:
        tr=data[variant]['train']
        va=data[variant]['validation']
        feats=feature_columns(variant)
        # Persistence is a valid no-fit forecasting benchmark.
        base_pred=va['Price_current'].to_numpy(dtype=float)
        score=metrics(va[TARGET],base_pred)
        results.append({'Variant':variant,'Family':'Persistence','Setting':'current_week_price',
                        'Training_seconds':0.0,'Validation_rows':len(va),**score})
        forecasts.append(pd.DataFrame({
            'Variant':variant,'Family':'Persistence','Setting':'current_week_price',
            'Target_Week':va['Target_Week'],'Market':va['Market'],
            'Actual':va[TARGET].to_numpy(),'Prediction':base_pred,
        }))
        for family, settings in MODEL_GRID.items():
            for setting in settings:
                model=make_model(family,setting,variant,config.random_state)
                start=time.perf_counter()
                with warnings.catch_warnings():
                    warnings.filterwarnings('ignore',category=ConvergenceWarning)
                    model.fit(tr[feats],tr[TARGET])
                elapsed=time.perf_counter()-start
                pred=model.predict(va[feats])
                score=metrics(va[TARGET],pred)
                results.append({'Variant':variant,'Family':family,'Setting':setting,
                                'Training_seconds':elapsed,'Validation_rows':len(va),**score})
                forecasts.append(pd.DataFrame({
                    'Variant':variant,'Family':family,'Setting':setting,
                    'Target_Week':va['Target_Week'],'Market':va['Market'],
                    'Actual':va[TARGET].to_numpy(),'Prediction':pred,
                }))
    return pd.DataFrame(results),pd.concat(forecasts,ignore_index=True)


def choose_settings(validation_results:pd.DataFrame) -> pd.DataFrame:
    """For each family/feature variant, keep lowest validation MAE, then RMSE."""
    fitted=validation_results.loc[validation_results['Family']!='Persistence'].copy()
    chosen=(fitted.sort_values(['Variant','Family','MAE','RMSE','Setting'])
                .drop_duplicates(['Variant','Family'])
                .sort_values(['Variant','Family']).reset_index(drop=True))
    return chosen


def final_holdout_evaluation(data:dict, chosen:pd.DataFrame,
                             stage_root:Path,config:ExperimentConfig=ExperimentConfig()):
    """Refit chosen settings on train+validation, then evaluate held-out test exactly once."""
    predictions=[]
    scores=[]
    saved=[]
    model_dir=Path(stage_root)/'outputs'/'models'
    model_dir.mkdir(parents=True,exist_ok=True)
    for variant in VARIANTS:
        tr=data[variant]['train']
        va=data[variant]['validation']
        te=data[variant]['test']
        train_val=pd.concat([tr,va],ignore_index=True)
        feats=feature_columns(variant)
        for family, setting in [('Persistence','current_week_price')]+[
            (r.Family,r.Setting) for r in chosen[chosen['Variant']==variant].itertuples(index=False)
        ]:
            start=time.perf_counter()
            if family=='Persistence':
                pred=te['Price_current'].to_numpy(dtype=float)
                elapsed=0.0
            else:
                model=make_model(family,setting,variant,config.random_state)
                with warnings.catch_warnings():
                    warnings.filterwarnings('ignore',category=ConvergenceWarning)
                    model.fit(train_val[feats],train_val[TARGET])
                elapsed=time.perf_counter()-start
                pred=model.predict(te[feats])
                filename=f'{variant}__{family.lower().replace(" ","_")}.joblib'
                path=model_dir/filename
                joblib.dump(model,path,compress=3)
                saved.append(path)
            score=metrics(te[TARGET],pred)
            scores.append({'Variant':variant,'Family':family,'Setting':setting,
                           'Test_rows':len(te),'Training_seconds':elapsed,**score})
            predictions.append(pd.DataFrame({
                'Variant':variant,'Family':family,'Setting':setting,
                'Week_Monday':te['Week_Monday'].values,
                'Target_Week':te['Target_Week'].values,
                'Market':te['Market'].values,
                'Actual':te[TARGET].to_numpy(dtype=float),
                'Prediction':np.asarray(pred,dtype=float),
                'Error':np.asarray(pred,dtype=float)-te[TARGET].to_numpy(dtype=float),
            }))
    return pd.DataFrame(scores),pd.concat(predictions,ignore_index=True),saved


def paired_comparison(test_results:pd.DataFrame) -> pd.DataFrame:
    """Compare same family on exactly the same Ontario targets and weeks."""
    left=test_results.loc[test_results['Variant']==VARIANTS[0]].set_index('Family')
    right=test_results.loc[test_results['Variant']==VARIANTS[1]].set_index('Family')
    rows=[]
    for family in ['Persistence',*MODEL_GRID]:
        if family not in left.index or family not in right.index:
            raise ValueError(f'Cannot compare missing family: {family}')
        a,b=left.loc[family],right.loc[family]
        if int(a['Test_rows'])!=int(b['Test_rows']):
            raise AssertionError('Paired comparisons must share identical test sample count')
        rows.append({'Family':family,'Ontario_only_MAE':float(a['MAE']),
                     'Ontario_plus_EIA_MAE':float(b['MAE']),
                     'MAE_improvement_with_EIA':float(a['MAE']-b['MAE']),
                     'Ontario_only_RMSE':float(a['RMSE']),
                     'Ontario_plus_EIA_RMSE':float(b['RMSE']),
                     'RMSE_improvement_with_EIA':float(a['RMSE']-b['RMSE']),
                     'Test_rows':int(a['Test_rows'])})
    return pd.DataFrame(rows)


def market_errors(predictions:pd.DataFrame) -> pd.DataFrame:
    rows=[]
    for (variant,family,market), group in predictions.groupby(['Variant','Family','Market'],sort=True):
        err=group['Prediction'].to_numpy()-group['Actual'].to_numpy()
        rows.append({'Variant':variant,'Family':family,'Market':market,
                     'Observations':len(group),'MAE':float(np.mean(np.abs(err))),
                     'RMSE':float(np.sqrt(np.mean(err**2))),
                     'Bias':float(np.mean(err))})
    return pd.DataFrame(rows)


def render_figures(stage_root:Path, scores:pd.DataFrame, paired:pd.DataFrame,
                   predictions:pd.DataFrame, city_errors:pd.DataFrame)->list[Path]:
    out_dir=Path(stage_root)/'outputs'/'figures'
    out_dir.mkdir(parents=True,exist_ok=True)
    outputs=[]
    # Figure 1. Matched test errors by algorithm and feature family.
    fig,ax=plt.subplots(figsize=(11,5))
    families=['Persistence',*MODEL_GRID]
    xx=np.arange(len(families))
    width=.38
    for j,variant in enumerate(VARIANTS):
        vec=scores.set_index(['Variant','Family']).loc[[(variant,f) for f in families],'MAE'].to_numpy()
        ax.bar(xx+(j-.5)*width,vec,width,label='Ontario+U.S. regions' if j else 'Ontario-only')
    ax.set(xticks=xx,xticklabels=families, ylabel='Test MAE (Canadian cents per litre)',
           title='Figure 1. Matched holdout error by forecasting model')
    ax.tick_params(axis='x',rotation=14)
    ax.legend();ax.grid(axis='y',alpha=.2)
    fig.tight_layout();p=out_dir/'figure_01_holdout_model_mae.png';fig.savefig(p,dpi=170);plt.close(fig);outputs.append(p)
    # Figure 2. Added international features improve only if measured delta > 0.
    fig,ax=plt.subplots(figsize=(10,4.5))
    ax.bar(paired['Family'],paired['MAE_improvement_with_EIA'])
    ax.axhline(0,linewidth=1)
    ax.set(title='Figure 2. Test MAE reduction from U.S. price features (positive = improvement)',
           ylabel='Ontario-only MAE − Ontario+U.S. MAE (cents per litre)')
    ax.tick_params(axis='x',rotation=14);ax.grid(axis='y',alpha=.2)
    fig.tight_layout();p=out_dir/'figure_02_cross_regional_ablation.png';fig.savefig(p,dpi=170);plt.close(fig);outputs.append(p)
    # Figure 3. Actual and predicted prices over time for an observed city.
    city='Toronto' if 'Toronto' in set(predictions['Market']) else predictions['Market'].iloc[0]
    example=predictions[(predictions['Market']==city)&(predictions['Variant']=='cross_regional_matched')]
    # Fixed illustrative family; the visual is not selected using test errors.
    illustrative_family='Gradient Boosting'
    df=example[example['Family']==illustrative_family].sort_values('Target_Week')
    fig,ax=plt.subplots(figsize=(11,4.5))
    ax.plot(df['Target_Week'],df['Actual'],label='Observed Ontario regular gasoline',linewidth=1.6)
    ax.plot(df['Target_Week'],df['Prediction'],label=f'Model prediction ({illustrative_family})',linewidth=1.2)
    ax.set(title=f'Figure 3. Held-out weekly gasoline prices and forecasts ({city})',
           xlabel='Target week',ylabel='CAD cents per litre')
    ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();p=out_dir/'figure_03_city_forecasts.png';fig.savefig(p,dpi=170);plt.close(fig);outputs.append(p)
    # Figure 4. Regional MAE of validation-selected cross-regional neural network.
    summary=city_errors[(city_errors['Variant']=='cross_regional_matched') &
                        (city_errors['Family']=='Neural Network')].sort_values('MAE')
    fig,ax=plt.subplots(figsize=(10,max(4,0.3*len(summary)+1)))
    ax.barh(summary['Market'],summary['MAE'])
    ax.set(title='Figure 4. City-level test MAE of cross-regional neural network',
           xlabel='MAE (Canadian cents per litre)')
    ax.grid(axis='x',alpha=.2)
    fig.tight_layout();p=out_dir/'figure_04_regional_error_diagnostics.png';fig.savefig(p,dpi=170);plt.close(fig);outputs.append(p)
    return outputs


def write_outputs(stage_root:Path, paths:dict, audit:pd.DataFrame,validation:pd.DataFrame,
                  chosen:pd.DataFrame,test_scores:pd.DataFrame,preds:pd.DataFrame,
                  paired:pd.DataFrame,markets:pd.DataFrame,config:ExperimentConfig,
                  trained_files:list[Path], figures:list[Path]):
    stage=Path(stage_root)
    tables=stage/'outputs'/'tables'
    reports=stage/'outputs'/'reports'
    pred_dir=stage/'outputs'/'predictions'
    for folder in (tables,reports,pred_dir):folder.mkdir(parents=True,exist_ok=True)
    output_paths={
        'dataset_audit':tables/'table_01_section02_input_audit.csv',
        'validation_candidates':tables/'table_02_validation_candidates.csv',
        'selected_hyperparameters':tables/'table_03_validation_selected_settings.csv',
        'holdout_test':tables/'table_04_holdout_test_metrics.csv',
        'cross_regional_ablation':tables/'table_05_cross_regional_ablation.csv',
        'city_errors':tables/'table_06_city_level_errors.csv',
        'test_predictions':pred_dir/'holdout_test_predictions.csv',
    }
    for key,df in zip(output_paths,list([audit,validation,chosen,test_scores,paired,markets,preds])):
        df.to_csv(output_paths[key],index=False,float_format='%.10g',date_format='%Y-%m-%d')
    project_root=find_project_root(stage)
    source_records=[]
    for variant in VARIANTS:
        for split in SPLITS:
            p=paths[variant][split]
            source_records.append({
                'variant':variant,'split':split,'path_relative_to_project':os.path.relpath(p,project_root).replace('\\','/'),
                'sha256':file_sha256(p),'rows':int(len(pd.read_csv(p,usecols=[TARGET]))),
            })
    manifest={
        'title':'Section 03 — Machine Learning Model Development',
        'research_project':'News-Augmented Hybrid Machine Learning Framework for Regional Gasoline Price Forecasting',
        'researchers':['Rion Rodrigues','Daud Adhami'],
        'course':'MENG-4040-0NA','professor':'Weijing Ma',
        'research_cutoff':config.data_cutoff,
        'environment':{'python':platform.python_version(),'pandas':pd.__version__,'scikit_learn':sklearn.__version__},
        'research_rules':{
            'target':'Ontario regular gasoline price at t+1 in CAD cents/litre',
            'validation':'Hyperparameters selected using temporally later validation set only',
            'test':'Final untouched chronological held-out weeks; no test-set selection',
            'fitting':'Preprocessors fit on training data only during selection; refit on train+validation for holdout',
            'international_ablation':'Matched Ontario market-weeks in both variant test datasets',
            'eia_publication_audit':'Conservative one-week lag in Section 02; historical release-time audit outstanding',
        },
        'candidate_hyperparameters':MODEL_GRID,
        'configuration':asdict(config),
        'data_sources':source_records,
        'selected_models':chosen[['Variant','Family','Setting','MAE','RMSE']].to_dict(orient='records'),
        'artifacts':[str(p.relative_to(stage)).replace('\\','/') for p in [*output_paths.values(),*trained_files,*figures]],
    }
    (reports/'model_development_manifest.json').write_text(json.dumps(manifest,indent=2,default=str),encoding='utf-8')
    # Empirical prose is data-derived; no synthetic results or unsubstantiated improvement claims.
    pres=test_scores[(test_scores['Variant']=='cross_regional_matched') &
                     (test_scores['Family']=='Persistence')].iloc[0]
    selected=chosen[(chosen['Variant']=='cross_regional_matched')].sort_values('MAE').iloc[0]
    tested=test_scores[(test_scores['Variant']=='cross_regional_matched') &
                       (test_scores['Family']==selected['Family'])].iloc[0]
    compare=paired[paired['Family']==selected['Family']].iloc[0]
    direction='decreased' if compare['MAE_improvement_with_EIA']>0 else 'increased or remained unchanged'
    summary=(
        '# Section 03 — Observed Machine Learning Results\n\n'
        'Test performance below is computed from the original government-data-derived Section 02 data, '
        'not from synthetic data or visual inspection.\n\n'
        f'The Ontario+U.S. matched population had {int(tested["Test_rows"]):,} held-out city-week observations. '
        f'The persistence baseline achieved a test MAE of {pres["MAE"]:.3f} Canadian cents per litre '
        f'and an RMSE of {pres["RMSE"]:.3f}. '
        f'The lowest-validation-MAE advanced family for Ontario+U.S. was '
        f'{selected["Family"]} ({selected["Setting"]}), with a held-out test MAE of {tested["MAE"]:.3f} '
        f'and RMSE of {tested["RMSE"]:.3f}. '
        f'In the identical-observation comparison for that family, including lagged U.S. features '
        f'{direction} the test MAE by {abs(float(compare["MAE_improvement_with_EIA"])):.3f} '
        'Canadian cents per litre relative to the corresponding Ontario-only model. '
        'This is a descriptive difference, not a statistically significant result; formal inference '
        'and event/news ablations are reserved for Sections 04–05.\n\n'
        'The forecasting systems use observed week-t Ontario prices and U.S. observations dated week t−1 or older. '
        'The records do not prove historical real-time publication availability. '
        'Test comparisons should be interpreted as forecasting benchmarks, not causal claims about market linkages.'
    )
    (reports/'section03_results_summary.md').write_text(summary,encoding='utf-8')
    return manifest,summary,output_paths
