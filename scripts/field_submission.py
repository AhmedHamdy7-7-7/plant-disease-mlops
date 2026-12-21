"""Rebuild the lightweight Stage 8 tables from the frozen local artifacts."""
import json
import shutil
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import numpy as np
from v2_artifacts import PROJECT, RELEASE, SEAL, MODELS, BASE, STAGE2, digest, read
from field_review import E, OUT, XAI

docs = PROJECT / 'docs/v2'
field = docs / 'field'
cam = docs / 'cam'
training = BASE / 'training/field_v2_01'
field.mkdir(exist_ok=True, parents=True)
assert digest(RELEASE/'split_lock.json') == SEAL
lock = read(RELEASE/'split_lock.json')
for f in ['release_manifest.csv','audit.json']:
    assert digest(RELEASE/f) == lock['files'][f]
manifest = pd.read_csv(RELEASE/'release_manifest.csv')
dist = pd.crosstab(manifest.label,manifest.split)
assert (dist[['train','validation','test']].values == [1902,408,408]).all()
assert manifest.sha256.is_unique and manifest.pixel_sha256.is_unique
assert manifest.groupby('group_id').split.nunique().max()==1
manifest[['id','archive','member','sha256','label','group_id','split','path']].to_csv(field/'split.csv',index=False)
v1 = pd.read_csv(PROJECT/'outputs/metrics/split_distribution.csv')
assert v1[['train','validation','test']].sum().tolist()==[1506,323,323]
audit = read(RELEASE/'audit.json')
assert audit['selected']==8154 and audit['decode_failures']==0
summary = pd.read_csv(BASE/'results/v1_field_baseline'/STAGE2/'summary.csv')
summary.to_csv(field/'frozen_validation.csv',index=False)
for name,(epoch,sha) in MODELS.items():
    folder=training/'primary'/name/'seed_42'
    record=read(folder/'summary.json')
    assert record['checkpoint_sha256']==sha and record['best_epoch']==epoch
    for filename in ['config.json','history.csv']:
        shutil.copyfile(folder/filename,field/(name+'_'+filename))
for name in ['learning_curves.png','validation_stress.png','checkpoint_verification.json']:
    shutil.copyfile(E/name,field/name)
for name in ['global.png','global.csv']:
    shutil.copyfile(XAI/'evidence/test_cam'/name,docs/'stage5/test_cam'/name)
assert digest(XAI/'evidence.zip')==read(XAI/'COMPLETE.json')['evidence_sha256']
global_counts=pd.read_csv(XAI/'evidence/test_cam/global.csv')
assert global_counts.correct.sum()==1221
metrics = pd.read_csv(E/'all_metrics.csv')
conf={}
for r in metrics.itertuples():
    path=E/r.model_partition
    mat=pd.read_csv(path/'confusion.csv',index_col=0)
    assert mat.values.sum()==1224 and np.isclose(np.trace(mat.values)/1224,r.accuracy)
    assert np.isclose((2*np.diag(mat.values)/(mat.values.sum(0)+mat.values.sum(1))).mean(),r.macro_f1)
    conf[r.model_partition]=mat.values.tolist()
review=pd.read_csv(OUT/'human_review.csv')
assert len(review)==26 and review.human_decision.isna().all()
exclude=pd.read_csv(OUT/'exclusions.csv')
assert exclude.excluded.sum()==29 and len(exclude)==1224
scores=pd.read_csv(OUT/'sensitivity.csv')
for key in metrics.model_partition:
    if key.endswith('_test'):
        pred=pd.read_csv(E/key/'predictions.csv').set_index('id')
        for scope,ids in [('locked',exclude.id),('sensitivity',exclude[~exclude.excluded].id)]:
            p=pred.loc[ids]
            row=scores[(scores.scope==scope)&(scores.model==key[:-5])].iloc[0]
            assert len(p)==row.n and np.isclose((p.pred==p.target).mean(),row.accuracy)
            mat=pd.crosstab(p.target,p.pred).values
            assert np.isclose((2*np.diag(mat)/(mat.sum(0)+mat.sum(1))).mean(),row.macro_f1)
sample=pd.read_csv(cam/'sample.csv')
meas=pd.read_csv(cam/'measurements.csv')
assert len(sample)==30 and sample.group_id.nunique()==27 and sample.label.value_counts().eq(10).all()
assert len(meas)==360 and meas.method.nunique()==4 and meas.layer.nunique()==3 and not meas.constant.sum()
assert not meas.duplicated(['id','method','layer']).any()
assert set(sample.sha256)<=set(manifest.query("split=='validation'").sha256)
assert read(cam/'verified.json')['exact_reference_maps']==30
all_runs=pd.read_csv(docs/'tracking/all_runs.csv')
runs=pd.read_csv(docs/'tracking/tracking.csv')
assert len(all_runs)==81 and len(runs)==27 and runs.experiment.nunique()==9
result=dict(v1_distribution=v1.to_dict('records'),v2_distribution=dist.to_dict('index'),lock_sha256=SEAL,
            groups=manifest.group_id.nunique(),candidate_status=audit['status'],review_pending=26,
            stage2_validation=summary.to_dict('records'),stage4=metrics.to_dict('records'),
            confusion_true_rows=conf,class_order=['early_blight','late_blight','healthy'],
            sensitivity=scores.to_dict('records'),global_correct=int(global_counts.correct.sum()),
            cam=pd.read_csv(cam/'summary.csv').to_dict('records'),cam_checks=read(cam/'verified.json'),
            tracking=dict(historical=54,total=len(all_runs),v2=runs.experiment.value_counts().to_dict()),
            registry_versions=dict(champion=1,challenger=2,v2_champion=3,v2_challenger=4))
(docs/'verified_metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf8')
print('Verified distributions, selection, 12 confusion matrices, both evaluation populations, attribution and tracking counts.')
