"""Diagnose Grad-CAM++ denominator cancellation with identical validation inputs."""
from field_cam_compare import *
from torch.nn.functional import interpolate
torch.set_num_threads(4)
torch.backends.cudnn.allow_tf32=False
torch.backends.cudnn.deterministic=True
ps=[provide('v2_champion',d,'checkpoint') for d in ('cpu','cuda')]
records=[]
with ZipFile(RELEASE/'validation.zip') as z:
    for r in pd.read_csv(OUT/'sample.csv').itertuples():
        im=decode(z.read(r.path),r.path)
        maps=[]
        for p in ps:
            a=[]
            hook=p.model.get_submodule('features.7.conv.0.0').register_forward_hook(lambda m,x,y:a.append(y))
            try:
                logits=p.model(prepare(im,p).requires_grad_())
                g,=torch.autograd.grad(logits.max(),a[0])
            finally:hook.remove()
            a=a[0].detach()
            sq=g.square()
            den=2*sq+a.sum((2,3),keepdim=True)*sq*g
            def heat(d):
                w=(sq/d*g.relu()).sum((2,3),keepdim=True)
                return interpolate((w*a).sum(1,keepdim=True).relu(),224,mode='bilinear',align_corners=False).cpu().numpy()
            maps.append([heat(den+1e-6),heat(den+torch.copysign(torch.full_like(den,1e-6),den))])
        records.append(dict(id=r.id,positive_epsilon=corr(maps[0][0],maps[1][0]),signed_epsilon=corr(maps[0][1],maps[1][1])))
df=pd.DataFrame(records)
print(df.describe())
df.to_csv(OUT/'numerics.csv',index=False)
