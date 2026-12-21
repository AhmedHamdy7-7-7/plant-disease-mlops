"""Retrospective local imports. Never start training or rewrite source artifacts."""
import os,sys,time,json,math,sqlite3,hashlib
from pathlib import Path
os.environ.update(MLFLOW_DISABLE_TELEMETRY='true',MLFLOW_DISABLE_AGENT_HINT='1',MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR='false',MLFLOW_HTTP_REQUEST_MAX_RETRIES='1')
from field_review import E,OUT,XAI,verify
from v2_artifacts import PROJECT,BASE,STAGE2,SEAL,MODELS,FINAL,RELEASE,LABELS,require,read,digest,save
sys.path.insert(0,str(PROJECT))
import mlflow
import pandas as pd
import numpy as np
from mlflow.entities import Metric,Param
from src.mlops import URI,REGISTERED
from src.models import build_model
from src.data.loaders import preprocessing
import torch
mlflow.set_tracking_uri(URI)
mlflow.set_registry_uri(URI)
client=mlflow.MlflowClient()
torch.set_num_threads(4)
LIMIT='AI review suggests related views across splits. Human review pending. One region, one seed, no external V2 field evaluation. Research demo only.'
B=BASE/'results/v1_field_baseline'/STAGE2
T=BASE/'training/field_v2_01/primary'
selection=read(E/'frozen_selection.json')['models']
summaries=[]
logged={}
def data(path):return pd.read_csv(path)
def numbers(row):
    return {k:float(v) for k,v in dict(row).items() if type(v) in [int,float] or isinstance(v,np.number)}
def per(path):
    return {f'class_{i}_{k}':v for i,r in data(path).iterrows() for k,v in numbers(r).items()}
def conf(path):
    return {f'confusion_{i}_{j}':float(v) for i,r in enumerate(data(path).values) for j,v in enumerate(r[1:])}
def identity(key):
    ref=selection[key]
    return {k:ref[k] for k in ('seed','architecture','checkpoint' if 'checkpoint' in ref else 'sha256','role','preprocessing','run_id','epoch')}
def log(kind,name,params,metrics,paths,steps=None):
    exp='PotatoVision-V2-'+kind
    existing=client.get_experiment_by_name(exp)
    eid=existing.experiment_id if existing else client.create_experiment(exp)
    key=kind+'-'+name+'-'+SEAL[:12]
    match=client.search_runs([eid],f"tags.import_key = '{key}'")
    require(len(match)<=1,key)
    tags=dict(import_key=key,origin='retrospective',review='pending',limitations=LIMIT,protocol='frozen field splits',**{'mlflow.runName':name})
    run=match[0] if match else client.create_run(eid,tags=tags)
    rid=run.info.run_id
    params=dict(params,dataset=RELEASE.name,split_lock_sha256=SEAL,source_paths=' | '.join(str(p.relative_to(BASE)) for p in paths))
    params={k:str(v) for k,v in params.items()}
    points=[(k,float(v),0) for k,v in metrics.items()]+(steps or [])
    prior=run.data.metrics
    if 'epoch_seconds' in prior and 'training_seconds' in metrics:
        # Initial retrospective import also stored total duration at step zero.
        if any(m.step==0 for m in client.get_metric_history(rid,'epoch_seconds')):
            steps=steps+[('epoch_seconds',metrics['training_seconds'],0)]
    if not match or run.info.status!='FINISHED' or set(metrics)-set(prior):
        now=int(time.time()*1000)
        pending=[Metric(k,v,now,int(s)) for k,v,s in points if k not in prior]
        client.log_batch(rid,metrics=pending,params=[Param(k,v) for k,v in params.items() if k not in run.data.params])
        for p in (paths if run.info.status!='FINISHED' else []):
            if p.is_dir():client.log_artifacts(rid,str(p),artifact_path=p.name)
            else:client.log_artifact(rid,str(p))
        if run.info.status!='FINISHED': client.set_terminated(rid)
    stored=client.get_run(rid)
    require(all(stored.data.params.get(k)==v for k,v in params.items()),'parameters '+name)
    for k,v in metrics.items():
        require(math.isclose(stored.data.metrics[k],v,abs_tol=1e-12),k)
    if steps:
        for k in set(t[0] for t in steps):
            actual=sorted((m.step,m.value) for m in client.get_metric_history(rid,k))
            require(actual==sorted((s,v) for label,v,s in steps if label==k),k)
    logged[key]=rid
    summaries.append(dict(experiment=exp,experiment_id=eid,run=name,run_id=rid,status=stored.info.status,
                          verified_points=len(points),**stored.data.metrics))
    print(exp,name,rid,len(points),flush=True)
    return rid

def imports():
    verify()
    ids={}
    for name,(epoch,h) in MODELS.items():
        folder=T/name/'seed_42'
        cfg=read(folder/'config.json')
        history=data(folder/'history.csv')
        summary=read(folder/'summary.json')
        require(summary['checkpoint_sha256']==h and summary['best_epoch']==epoch and cfg['lock_sha256']==SEAL,name)
        params=dict(cfg['hp'],**identity('v2_'+name),best_epoch=epoch,
                    stopped_early=len(history)<cfg['hp']['epochs'],epochs_completed=len(history))
        steps=[('epoch_'+k,float(v),int(row.epoch)) for _,row in history.iterrows()
               for k,v in numbers(row).items() if k!='epoch']
        metrics=numbers(summary)
        metrics['training_seconds']=metrics.pop('epoch_seconds')
        for _,r in data(folder/'per_class.csv').iterrows():
            metrics.update({f"{r.iloc[0]}_{r.iloc[1]}_{k}":v for k,v in numbers(r).items()})
        ids[name]=log('Training',name,params,metrics,[folder],steps)
    for _,r in data(B/'summary.csv').iterrows():
        folder=B/r.model
        log('FieldBaseline',r.model,identity('v1_'+r.model),{**numbers(r),**per(folder/'per_class.csv'),**conf(folder/'confusion.csv')},[folder,B/'provenance.json'])
    results=data(E/'all_metrics.csv').set_index('model_partition')
    for key in selection:
        test=E/(key+'_test')
        val=E/(key+'_validation')
        params=identity(key)
        stats={**numbers(results.loc[test.name]),**per(test/'per_class.csv'),**conf(test/'confusion.csv')}
        stats.update({'validation_'+k:v for k,v in numbers(results.loc[val.name]).items()})
        log('FinalEvaluation',key,params,stats,[test,val,E/'analysis.md',E/'paired_bootstrap.csv',E/'frozen_selection.json'])
        log('Calibration',key,params,{k:stats[k] for k in ('nll','brier','ece','mean_confidence')},
            [test/n for n in ['reliability.csv','risk_coverage.csv','confidence.csv','diagnostics.png']])
    for key,rows in data(E/'validation_stress.csv').groupby('model'):
        metrics={f'{r.condition}_{r.value}_{k}':v for _,r in rows.iterrows() for k,v in numbers(r).items() if k not in ['value','n']}
        log('Robustness',key,identity(key),metrics,[E/'validation_stress.csv',E/'validation_stress.png',E/'mask_sample.csv'])
    x=read(XAI/'evidence/mlflow_ready.json')
    log('XAI','v2_mobilenetv2',{**identity('v2_mobilenetv2'),**x['params']},x['metrics'],
        [XAI/'evidence',XAI/'COMPLETE.json'])
    sensitivity=data(OUT/'sensitivity.csv')
    values={f'{r.model}_{k}':v for _,r in sensitivity[sensitivity.scope=='sensitivity'].iterrows() for k,v in numbers(r).items()}
    log('Similarity','exploratory_post_hoc',dict(seed=42,draws=2000,rule='All 26 links, exclude entire test components touching development'),
        values,[OUT/n for n in ['sensitivity.csv','bootstrap.csv','exclusions.csv','proposals.csv']])
    pd.DataFrame(summaries).to_csv(OUT/'mlflow_runs.csv',index=False)
    save(OUT/'training_ids.json',ids)
    return ids

if __name__=='__main__':
    imports()
