"""Log and read back the separate validation-only comparison."""
import sys, os, math
os.environ.update(MLFLOW_DISABLE_TELEMETRY='true',MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR='false')
import mlflow
import pandas as pd
from v2_artifacts import BASE,PROJECT,digest,read
sys.path.insert(0,str(PROJECT))
from src.mlops import URI
out=BASE/'stage6_1'
info=read(out/'verified.json')
params=dict(info,partition='validation',per_class=10,mask='16px tiles, mean RGB, 11 fractions',
    random_orders=5,brightness=1.15,randomized='head and features.18.0 clone',target='original prediction logit',
    normalization='positive CAM, bilinear, min-max',epsilon='signed 1e-6',sample_sha=digest(out/'sample.csv'),
    default='Grad-CAM features.18.0',precision='FP32, TF32 disabled',opacity=.5)
df=pd.read_csv(out/'summary.csv')
assert len(df)==12 and len(pd.read_csv(out/'measurements.csv'))==360
metrics={}
for row in df.to_dict('records'):
    prefix=row.pop('method').replace('++','PP')+'_'+str(row.pop('resolution'))
    row.pop('layer')
    metrics.update({prefix+'_'+k:float(v) for k,v in row.items()})
files=[out/n for n in ['summary.csv','sample.csv','measurements.csv','numerics.csv','verified.json','report.md','examples.csv','desktop.csv','leaf.png','compare.png','tests.log']]
files+=list((out/'figures').glob('*.png'))
files+=list((PROJECT/'scripts').glob('field_cam*.*'))+[PROJECT/'src/application/explanations.py',PROJECT/'src/application/workspace.py']
assert len(list((out/'figures').glob('*.png')))==5
mlflow.set_tracking_uri(URI)
client=mlflow.MlflowClient()
exp=mlflow.set_experiment('PotatoVision-V2-CAM-Comparison')
key=digest(out/'measurements.csv')
prior=client.search_runs([exp.experiment_id],f"tags.evidence = '{key}'")
assert len(prior)<=1
if prior:rid=prior[0].info.run_id
else:
    with mlflow.start_run(run_name='MobileNetV2-validation-4-methods-3-layers',tags=dict(evidence=key,
            limitations='No lesion masks. Exploratory validation only. Related views under review.',stage='6.1')) as run:
        rid=run.info.run_id
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        for p in files:mlflow.log_artifact(str(p))
record=client.get_run(rid)
assert record.info.status=='FINISHED'
assert all(math.isclose(record.data.metrics[k],v,abs_tol=1e-12) for k,v in metrics.items())
assert all(record.data.params[k]==str(v) for k,v in params.items())
assert {p.name for p in files}=={p.path for p in client.list_artifacts(rid)}
url=f'{URI}/#/experiments/{exp.experiment_id}/runs/{rid}?workflowType=machine_learning'
print(url,len(metrics),len(files))
(out/'mlflow.txt').write_text(url)
