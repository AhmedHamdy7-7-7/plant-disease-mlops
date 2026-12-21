"""Stage 6.1. Validation-only CAM benchmark on the frozen MobileNetV2."""
import copy, sys, time, hashlib, json, os
from pathlib import Path
from zipfile import ZipFile
from dataclasses import replace
from PIL import ImageOps, ImageEnhance, Image
import torch
import pandas as pd
import numpy as np
from v2_artifacts import PROJECT, RELEASE, BASE, FINAL, SEAL, read, digest, MODELS
sys.path.insert(0,str(PROJECT))
from src.application.model_provider import provide
from src.application.explanations import explain, panels, METHODS, MOBILE_LAYERS
from src.application.image_validation import decode
from src.application.inference import prepare
from src.data.loaders import preprocessing
import v2_xai

OUT=BASE/'stage6_1'
COMBOS=[(m,l) for m in METHODS for l in MOBILE_LAYERS]
TF=preprocessing('mobilenetv2',False)
PATH=FINAL/'handover/mobilenetv2/model.pt'
def corr(x,y):
    if min(x.std(),y.std())==0:return np.nan
    return np.corrcoef(x.ravel(),y.ravel())[0,1]

def timed(im,p,t,m,l):
    if p.device=='cuda':torch.cuda.synchronize()
    start=time.perf_counter()
    cam,native,constant=explain(im,p,t,m,l)
    assert native.shape==(MOBILE_LAYERS[l],)*2
    return cam,constant,1000*(time.perf_counter()-start)

@torch.inference_mode()
def perturb(p,x,t,order):
    # Equal-area 16x16 tiles. Start from the original for deletion and the mean for insertion.
    n=np.rint(np.linspace(0,196,11)).astype(int)
    rank=np.argsort(order).reshape(14,14)
    masks=torch.as_tensor(rank[None]<n[:,None,None],device=p.device)
    masks=masks.repeat_interleave(16,1).repeat_interleave(16,2)[:,None]
    probs=p.model(torch.cat((x*(~masks),x*masks))).softmax(1)[:,t].cpu().numpy()
    return np.trapezoid(probs.reshape(2,-1),n/196,axis=1)

def architecture(p,x):
    shapes={}
    def record(name):
        def hook(_,inputs,y): shapes[name]=list(y.shape[1:])
        return hook
    handles=[p.model.get_submodule(l).register_forward_hook(record(l)) for l in MOBILE_LAYERS]
    try:p.model(x)
    finally:
        for h in handles:h.remove()
    return shapes

def main():
    torch.set_num_threads(4)
    torch.manual_seed(42)
    v2_xai.NB=next((BASE/'results/xai/20261221T031414_113066Z/evidence/implementation').rglob('05*.ipynb'))
    ref,_=v2_xai.implementation('cuda')
    assert digest(RELEASE/'split_lock.json')==SEAL and digest(PATH)==MODELS['mobilenetv2'][1]
    for name in ['validation.csv','validation.zip']:
        assert digest(RELEASE/name)==read(RELEASE/'split_lock.json')['files'][name]
    df=pd.read_csv(RELEASE/'validation.csv').sort_values('id')
    assert df.split.eq('validation').all()
    sample=df.groupby('label').sample(n=10,random_state=42)
    OUT.mkdir(exist_ok=True)
    sample[['id','path','label','sha256','group_id']].to_csv(OUT/'sample.csv',index=False)
    cpu=provide('v2_champion','cpu','checkpoint')
    gpu=provide('v2_champion','cuda','checkpoint')
    rand=replace(gpu,model=copy.deepcopy(gpu.model))
    torch.manual_seed(42)
    rand.model.classifier[-1].reset_parameters()
    rand.model.features[18][0].reset_parameters()
    snapshots=[copy.deepcopy(p.model.state_dict()) for p in (cpu,gpu)]
    rows=[]
    maps={}
    with ZipFile(RELEASE/'validation.zip') as z:
        for i,r in enumerate(sample.itertuples()):
            start=time.perf_counter()
            raw=z.read(r.path)
            assert hashlib.sha256(raw).hexdigest()==r.sha256
            im=decode(raw,r.path)
            x=prepare(im,gpu)
            before=gpu.model(x)
            cx=prepare(im,cpu)
            cb=cpu.model(cx)
            t=int(before.argmax())
            assert int(cb.argmax())==t
            orig=TF.transforms[0](im)
            assert orig.mode=='RGB' and torch.equal(TF.transforms[-1](TF.transforms[-2](orig)),cx[0])
            if i==0:
                shapes=architecture(gpu,x)
                print(shapes,flush=True)
                explain(im,cpu,t)
                explain(im,gpu,t)
                perturb(gpu,x,t,np.arange(196))
            a,zref,c,_=ref.gradcam(gpu.model,TF,im,t)
            torch.testing.assert_close(zref,before.cpu()[0],rtol=0,atol=0)
            if i==0:
                for target in range(3):
                    np.testing.assert_array_equal(ref.gradcam(gpu.model,TF,im,target)[0],explain(im,gpu,target)[0])
            flip=ImageOps.mirror(im)
            bright=ImageEnhance.Brightness(im).enhance(1.15)
            rng=np.random.default_rng(42+int(r.id))
            tie=rng.permutation(196)
            rd,ri=np.mean([perturb(gpu,x,t,rng.permutation(196)) for _ in range(5)],axis=0)
            for j in np.random.default_rng(42+i).permutation(len(COMBOS)):
                m,l=COMBOS[j]
                cam,constant,ms=timed(im,gpu,t,m,l)
                cc,_,cms=timed(im,cpu,t,m,l)
                if j==0:np.testing.assert_array_equal(a,cam)
                maps[f'i{r.id}_{j}']=cam
                blocks=cam.reshape(14,16,14,16).mean((1,3)).ravel()
                d,ins=perturb(gpu,x,t,np.lexsort((tie,-blocks)))
                least,_=perturb(gpu,x,t,np.lexsort((tie,blocks)))
                rows.append(dict(id=r.id,label=r.label,target=t,method=m,layer=l,resolution=MOBILE_LAYERS[l],
                    deletion=d,insertion=ins,least=least,random_del=rd,random_ins=ri,gap=least-d,
                    flip=corr(cam,explain(flip,gpu,t,m,l)[0][:,::-1]),
                    brightness=corr(cam,explain(bright,gpu,t,m,l)[0]),
                    randomized=corr(cam,explain(im,rand,t,m,l)[0]),constant=int(constant),
                    cpu_ms=cms,gpu_ms=ms,cpu_max_abs=float(abs(cc-cam).max()),cpu_corr=corr(cc,cam)))
            assert torch.equal(before,gpu.model(x)) and torch.equal(cb,cpu.model(cx))
            for p in (cpu,gpu,rand):
                assert ref.state_hooks(p.model)==0 and not p.model.training and all(v.grad is None for v in p.model.parameters())
            print(i+1,r.id,round(time.perf_counter()-start,3),flush=True)
            if i==0 and '--pilot' in sys.argv:return
    for p,s in zip((cpu,gpu),snapshots):
        for k,v in p.model.state_dict().items():assert torch.equal(v,s[k])
    assert digest(PATH)==MODELS['mobilenetv2'][1]
    table=pd.DataFrame(rows)
    table.to_csv(OUT/'measurements.csv',index=False)
    grouped=table.drop(columns=['id','label','target']).groupby(['method','layer','resolution'])
    summary=grouped.mean()
    summary[['cpu_ms','gpu_ms']]=grouped[['cpu_ms','gpu_ms']].median()
    summary['cpu_max_abs']=grouped.cpu_max_abs.max()
    summary.to_csv(OUT/'summary.csv')
    np.savez_compressed(OUT/'maps.npz',**maps)
    (OUT/'verified.json').write_text(json.dumps(dict(shapes=shapes,gpu=torch.cuda.get_device_name(),torch=torch.__version__,
        seed=42,checkpoint=digest(PATH),lock=SEAL,archived_notebook=digest(v2_xai.NB),exact_reference_maps=len(sample),
        state_logits_hooks='passed',threads=4,transform=str(TF)),indent=2))
    print(summary.round(4).to_string())

if __name__=='__main__': main()
