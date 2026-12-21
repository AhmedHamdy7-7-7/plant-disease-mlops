"""Register frozen field representatives in the local PotatoDiseaseClassifier registry."""
from field_mlflow import (client,REGISTERED,OUT,FINAL,SEAL,LABELS,LIMIT,MODELS,E,RELEASE,
    read,save,require,digest,torch,np,pd,mlflow,build_model,preprocessing,selection)
from mlflow.models import infer_signature
import mlflow.pytorch
from zipfile import ZipFile
from io import BytesIO
from PIL import Image,ImageOps

@torch.no_grad()
def parity(exported,name,tf):
    df=pd.read_csv(E/f'v2_{name}_test'/'predictions.csv')
    scores=[]
    with ZipFile(RELEASE/'test.zip') as z:
        for start in range(0,len(df),16):
            batch=[]
            for p in df.path.iloc[start:start+16]:
                with Image.open(BytesIO(z.read(p))) as im:
                    batch.append(tf(ImageOps.exif_transpose(im).convert('RGB')))
            scores.append(exported(torch.stack(batch)).numpy())
    logits=np.concatenate(scores)
    orig=df[['logit_0','logit_1','logit_2']].values
    probs=torch.from_numpy(logits).double().softmax(1).numpy()
    delta=abs(probs-df[['p0','p1','p2']].values)
    require(len(df)==1224 and np.array_equal(logits.argmax(1),df.pred),'Archived label parity')
    require(np.allclose(logits,orig,rtol=1e-4,atol=1e-4) and delta.max()<1e-4, (abs(logits-orig).max(),delta.max()))
    return dict(samples=len(df),max_logit_error=float(abs(logits-orig).max()),max_probability_error=float(delta.max()))

def register():
    ids=read(OUT/'training_ids.json')
    mlflow.set_experiment('PotatoVision-V2-Registry')
    rows=[]
    for role,name in [('v2_champion','mobilenetv2'),('v2_challenger','efficientnetv2')]:
        seed_id=ids[name]
        path=FINAL/'handover'/name/'model.pt'
        epoch,h=MODELS[name]
        cfg=read(path.parent/'config.json')
        tf=preprocessing(name,False)
        require(digest(path)==h and cfg['classes']==LABELS and str(tf)==cfg['transforms']['evaluation'],name)
        model=build_model(name)
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
        model.eval().requires_grad_(False)
        tags=dict(primary_run_id=seed_id,profile=name,architecture=selection['v2_'+name]['architecture'],
            checkpoint_sha256=h,dataset=RELEASE.name,lock_sha256=SEAL,seed='42',epoch=str(epoch),
            review='pending',limitations=LIMIT,protocol='validation macro F1 selection; locked field test; post-hoc sensitivity separate')
        meta=dict(tags,class_mapping=dict(zip(LABELS,range(3))),preprocessing=str(tf))
        versions=[v for v in client.search_model_versions(f"name = '{REGISTERED}'") if v.tags.get('primary_run_id')==seed_id]
        require(len(versions)<=1,'Duplicate registry entry')
        if versions:
            v=versions[0]
        else:
            x=torch.linspace(-1,1,2*3*224*224).reshape(2,3,224,224)
            with mlflow.start_run(run_name=role,tags=dict(origin='retrospective',**tags)):
                mlflow.log_params(dict(tags,alias=role,classes=LABELS,preprocessing=str(tf)))
                info=mlflow.pytorch.log_model(model,name=role,serialization_format='pt2',input_example=x.numpy(),
                    signature=infer_signature(x.numpy(),model(x).numpy()),metadata=meta,
                    pip_requirements=['torch=='+str(torch.__version__).split('+')[0],'numpy'])
                v=mlflow.register_model(info.model_uri,REGISTERED,tags=tags)
        uri=f'models:/{REGISTERED}/{v.version}'
        require(mlflow.models.get_model_info(uri).metadata['checkpoint_sha256']==h,role)
        exported=mlflow.pytorch.load_model(uri)
        for k,t in model.state_dict().items(): require(torch.equal(t,exported.state_dict()[k]),k)
        stats=parity(exported,name,tf)
        existing=client.get_registered_model(REGISTERED).aliases.get(role)
        require(not existing or str(existing)==str(v.version),'Refuse alias replacement')
        if not existing: client.set_registered_model_alias(REGISTERED,role,v.version)
        require(str(client.get_model_version_by_alias(REGISTERED,role).version)==str(v.version),role)
        rows.append(dict(alias=role,version=v.version,registry_run=v.run_id,source=v.source,**tags,**stats))
        print(rows[-1])
        save(OUT/'registry.json',rows)
        pd.DataFrame(rows).to_csv(OUT/'registry.csv',index=False)
if __name__=='__main__':register()
