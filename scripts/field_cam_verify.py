"""Integrity and desktop inference checks, using a validation upload."""
from field_cam_compare import *
from src.application import FIELD_PROFILES, PROFILES
from src.models import TARGET
from PIL import Image
torch.set_num_threads(4)
frozen=read(FINAL/'evidence/frozen_selection.json')['models']
def fingerprints():
    for name,row in frozen.items():
        path=FINAL/'handover'/name[3:]/'model.pt' if name.startswith('v2') else PROJECT/'outputs/checkpoints'/(row['run_id']+'.pt')
        assert digest(path)==row['sha256']
    print("All six fingerprints match")
fingerprints()
r=pd.read_csv(OUT/'sample.csv').iloc[0]
with ZipFile(RELEASE/'validation.zip') as z:
    im=decode(z.read(r.path),r.path)
records=[]
for role in FIELD_PROFILES | PROFILES:
    cpu=provide(role,'cpu','checkpoint')
    gpu=provide(role,'cuda','checkpoint')
    for p in (cpu,gpu):
        before=copy.deepcopy(p.model.state_dict())
        x=prepare(im,p)
        output=p.model(x)
        assert not p.model.training
        t=int(output.argmax())
        maps={}
        for m,l in (COMBOS if p.profile=='mobilenetv2' else [(m,TARGET[p.profile]) for m in METHODS]):
            cam,native,constant=explain(im,p,t,m,l)
            base,rgb,overlay=panels(im,p.profile,cam,.5)
            tf=preprocessing(p.profile,False)
            assert base.mode=='RGB' and torch.equal(tf.transforms[-1](tf.transforms[-2](base)),x[0].cpu())
            assert overlay.tobytes()==Image.blend(base,rgb,.5).tobytes()
            maps[m,l]=cam
            if p.device=='cuda':
                records.append(dict(role=role,method=m,layer=l,target=t,constant=constant,corr=corr(ref[m,l],cam)))
        assert torch.equal(output,p.model(x))
        assert all(torch.equal(v,before[k]) for k,v in p.model.state_dict().items())
        assert not any(a._forward_hooks or a._backward_hooks or a._forward_pre_hooks for a in p.model.modules())
        assert all(v.grad is None for v in p.model.parameters())
        if p.device=='cpu':ref=maps; target=t
        else:assert t==target
    print(role,'passed')
fingerprints()
df=pd.DataFrame(records)
df.to_csv(OUT/'desktop.csv',index=False)
print(df.groupby('role')['corr'].min())
