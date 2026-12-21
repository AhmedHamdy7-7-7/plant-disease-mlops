"""Offline Stage 5. Load only the trusted implementation cells, never the Colab runner."""
import argparse
import copy
import json
import os
import sys
import tempfile
import time
import types
import zipfile
from pathlib import Path

import v2_artifacts as a

os.environ["MPLBACKEND"]="Agg"
os.environ.setdefault("MPLCONFIGDIR",str(a.BASE/"cache/mpl"))
import numpy as np
import psutil
import torch

NB=a.PROJECT/"notebooks/v2/05_v2_explainable_ai.ipynb"
XAI=a.BASE/"results/xai"


def implementation(device):
    # Share the versioned method bodies, keeping upload, Drive and interactive code out.
    nb=a.read(NB)
    parts={c["source"][0].strip()[6:]:"".join(c["source"]) for c in nb["cells"]
           if c["cell_type"]=="code" and c["source"][0].startswith("# PV5:")}
    init=parts["setup"].split("def setup():")[0]
    init=init.replace("from google.colab import drive, files","").replace("from IPython.display import display","display=print")
    init=init.replace("Path('/content/drive/MyDrive/PotatoVision_V2')","LOCAL_ROOT")
    code="\n\n".join([init]+[parts[k] for k in ("inputs","pairs","champion","sanity","compare")])
    code=code.replace(".cuda()",".to(DEVICE)").replace("devices=[torch.cuda.current_device()]",
                         "devices=([torch.cuda.current_device()] if DEVICE=='cuda' else [])")
    code=code.replace("source=ROOT/'v1_checkpoints'/V1_FILE","source=LOCAL_V1")
    start=code.index("    if source.is_file(): shutil.copyfile(source,path)")
    code=code[:start]+"    shutil.copyfile(source,path)\n"+code[code.index("    net=model_from(path,V1",start):]
    code=code.replace("from tqdm.auto import tqdm","from tqdm import tqdm")
    old="cam,z,constant,native=gradcam(net,tf,im,r.pred)"
    a.require(code.count(old)==1, "Review updated Grad-CAM cache adapter")
    code=code.replace(old,"cam,z,constant,native=cached(r,net,tf,im)")
    # No notebook magics, display cells, downloads or review inputs run here.
    x=types.ModuleType("field_cam")
    x.__dict__.update(DEVICE=device, LOCAL_ROOT=a.BASE,LOCAL_V1=a.V1)
    exec(compile(code,str(NB),"exec"),x.__dict__)
    x.STAGE4_RUN=a.RUN
    x.torch.manual_seed(x.SEED)
    x.torch.backends.cudnn.benchmark=False
    x.torch.backends.cudnn.deterministic=True
    x.torch.backends.cuda.matmul.allow_tf32=False
    x.torch.backends.cudnn.allow_tf32=False
    x.cv2.setNumThreads(1)
    x.cv2.setRNGSeed(42)
    return x,parts["runner"].split('limitations.md\').write_text("""')[1].split('""")')[0]


def architectures(x):
    import timm
    info={}
    for name,(epoch,h) in a.MODELS.items():
        folder=a.FINAL/"handover"/name
        cfg=a.read(folder/"config.json")
        drop=cfg["hp"]["dropout"]
        if name=="baseline":
            # Same channels, BN, pooling and classifier as Stage 3.
            nn=torch.nn
            model=nn.Module()
            model.features=nn.Sequential(*[
                nn.Sequential(nn.Conv2d(i,o,3,padding=1,bias=False),nn.BatchNorm2d(o),nn.ReLU(),nn.MaxPool2d(2))
                for i,o in ((3,16),(16,32),(32,64))])
            model.classifier=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Dropout(drop),nn.Linear(64,3))
            key="scratch"
        elif name=="efficientnetv2":
            key="tf_efficientnetv2_b0.in1k"
            model=timm.create_model(key,pretrained=False,drop_rate=drop)
            model.reset_classifier(3)
        else:
            key="IMAGENET1K_V2"
            model=x.mobilenet_v2(weights=None,dropout=drop)
            model.classifier[1]=torch.nn.Linear(model.last_channel,3)
        a.require(cfg["weights"]==key and cfg["hp"]["size"]==224 and a.digest(folder/"model.pt")==h,name)
        model.load_state_dict(torch.load(folder/"model.pt",weights_only=True,map_location="cpu"),strict=True)
        model.eval().requires_grad_(False)
        info[name]=dict(architecture=key,epoch=epoch,seed=42,sha256=h,classes=cfg["classes"],
                        parameters=sum(t.numel() for t in model.parameters()),strict=True)
        del model
    return info


def retrieve(x,tmp,index,ids):
    for part in ("train","validation","test"):
        subset=index[(index.split==part)&index.id.isin(ids)]
        if not len(subset): continue
        with zipfile.ZipFile(a.RELEASE/(part+".zip")) as z:
            for row in x.tqdm(subset.itertuples(),total=len(subset),desc=part,mininterval=2):
                raw=z.read(row.path)
                a.require(row.id.isdigit() and x.sha(raw)==row.sha256 and
                          f"{z.getinfo(row.path).CRC:08x}"==row.crc32,row.id)
                dest=tmp/row.id
                dest.write_bytes(raw)
                im=x.rgb(dest)
                a.require(x.sha(str(im.size).encode()+im.tobytes())==row.pixel_sha256,row.id)


def resources(device):
    mem=psutil.Process().memory_info()
    return dict(rss_MiB=round(mem.rss/2**20,1),peak_rss_MiB=round(getattr(mem,"peak_wset",mem.rss)/2**20,1),
                allocated_peak_MiB=round(torch.cuda.max_memory_allocated()/2**20,1) if device=="cuda" else 0,
                reserved_peak_MiB=round(torch.cuda.max_memory_reserved()/2**20,1) if device=="cuda" else 0)


def benchmark(x,tmp,net,tf,sample,images,env):
    out=a.BASE/"smoke"
    out.mkdir(exist_ok=True)
    logits=x.logit_check(net,tf,images)
    original=x.state_hash(net)
    v1=x.model_from(a.V1,x.V1,.2,True)
    old=x.logit_check(v1,tf,images)
    a.require(old.shape==(9,3) and torch.isfinite(old).all(),"V1 smoke")
    x.gradcam(v1,tf,images[0],int(sample.target.iloc[0]))
    del v1
    clone=copy.deepcopy(net)
    with torch.no_grad():
        torch.manual_seed(42)
        clone.get_submodule(x.TARGET).reset_parameters()
    a.require(x.state_hash(clone)!=original,"Randomization failed")
    randomized=x.gradcam(clone,tf,images[0],int(sample.target.iloc[0]))[0]
    a.require(x.state_hooks(clone)==0,"Clone hook leak")
    del clone
    sums=np.zeros((3,224,224),dtype=np.float64)
    start=time.perf_counter()
    for i,r in enumerate(sample.itertuples()):
        im=x.rgb(tmp/r.id)
        heat,z,constant,native=x.gradcam(net,tf,im,r.target)
        x.confirm(r,z)
        sums[r.target]+=heat
        if i==0:
            first=heat
            rho=x.rho(heat,randomized)
    secs=time.perf_counter()-start
    a.require(np.isfinite(sums).all() and sums.max()>0,"Invalid aggregation")
    # Exercise interrupted-run recovery on one validation image, never on test here.
    restore=cache_for(x,env)
    row=next(sample.itertuples())
    for _ in range(2):
        restored,z,_,_=restore(row,net,tf,images[0])
        x.confirm(row,z)
        a.require(np.array_equal(restored,first),"Cache readback failed")
    started=time.perf_counter()
    x.panel_grid(out/"example.png","Validation smoke only",list(zip(["Image","Heat","Overlay"],x.panels(images[0],tf,first))))
    plot=time.perf_counter()-started
    record=x.verification(net,tf,images,tmp/"model.pt",x.V2,original,logits)
    result=dict(environment=env,resources=resources(x.DEVICE),verification=record,cache_readback=True,
                validation_images=len(images),seconds=secs,images_per_second=len(images)/secs,figure_seconds=plot,
                randomized_rho=float(rho) if np.isfinite(rho) else None,feature_shape=native,
                estimated_seconds=round(1300*secs/len(images)+55*plot+45),
                estimate_basis="1300 single-image passes, 55 plot equivalents, 45 seconds I/O allowance; excludes human review")
    a.save(out/"benchmark.json",result)
    print(json.dumps(result,indent=2))


def environment(x,device):
    return dict(device=device,gpu=torch.cuda.get_device_name() if device=="cuda" else None,
                free_MiB=int(torch.cuda.mem_get_info()[0]/2**20) if device=="cuda" else 0,
                python=sys.version,cuda=torch.version.cuda,opencv=x.cv2.__version__,
                packages={k:x.version(k) for k in ("torch","torchvision","numpy","matplotlib","scipy","timm","Pillow","pandas")})


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--cpu",action="store_true")
    args=parser.parse_args()
    device="cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    print("Stage 5 device:",device)
    torch.set_num_threads(min(4,torch.get_num_threads()))
    x,limitations=implementation(device)
    env=environment(x,device)
    if device=="cuda":
        a.require((torch.ones(1,device=device)+1).item()==2,"CUDA arithmetic")
        torch.cuda.reset_peak_memory_stats()
    a.import_evidence()
    a.import_release()
    if not (a.BASE/"image_integrity.json").exists(): a.verify_images()
    a.require(a.read(a.BASE/"image_integrity.json")["seal"]==x.SEAL,"Release changed")
    arch=architectures(x)
    artifact_index(arch)
    folder,done,selection,neighbors,preds,stress=x.locate()
    lock,index,pairs=x.aligned(neighbors,preds)
    print("Verified 26 flagged pair identities, 1221 correct champion predictions and 3 errors.")
    sample=x.fixed(preds["validation"])
    with tempfile.TemporaryDirectory(dir=a.BASE,prefix="scratch_") as work:
        tmp=Path(work)
        ids=set(sample.id)
        if not args.smoke: ids.update(pairs.id,pairs.neighbor,preds["test"].id)
        retrieve(x,tmp,index,ids)
        net,tf=x.champion(folder,done,selection,tmp)
        images=[x.rgb(tmp/r.id) for r in sample.itertuples()]
        if args.smoke:
            benchmark(x,tmp,net,tf,sample,images,env)
            return
        execute(x,env,limitations,tmp,net,tf,index,pairs,sample,images,preds,stress,done)

def artifact_index(arch):
    files=[]
    for folder,provenance in [(a.RELEASE,"Drive locked release"),
                              (a.BASE/"results/v1_field_baseline","Stage 2 Downloads / SUCCESS.json"),
                              (a.BASE/"training","Local Stage 3 ZIP / Stage 4 cross-check"),
                              (a.FINAL,"Stage 4 Drive COMPLETE.json and local verified bundles")]:
        for path in sorted(folder.rglob("*")):
            if path.is_file() and not path.name.endswith((".part",".pending")):
                files.append(dict(path=path.relative_to(a.PROJECT).as_posix(),sha256=a.digest(path),
                                  bytes=path.stat().st_size,source=provenance,verified=True))
    files.append(dict(path=a.V1.relative_to(a.PROJECT).as_posix(),sha256=a.digest(a.V1),
                      bytes=a.V1.stat().st_size,source="Existing V1 checkpoint",verified=True))
    index=dict(stage4=a.RUN,release=a.SEAL,checkpoints=arch,files=files,
               integrity=a.read(a.BASE/"image_integrity.json"),
               training_evidence="Local hash and CRC, histories and selected metadata checked against Stage 4")
    a.save(a.BASE/"artifact_index.json",index)


def cache_for(x,env):
    # Reuse only fully committed, independently hashed maps for this code/device/input tuple.
    key=x.sha(json.dumps([x.V2,x.SEAL,a.RUN,a.digest(NB),a.digest(Path(__file__)),env["packages"],
                          env["gpu"],env["device"]],sort_keys=True).encode())
    cache=a.BASE/"cache"/key
    cache.mkdir(exist_ok=True,parents=True)
    def cached(row,net,tf,image):
        path=cache/(row.sha256+"_"+str(row.pred)+".npz")
        flag=path.with_suffix(".sha256")
        if flag.exists() and path.exists() and a.digest(path)==flag.read_text():
            with np.load(path,allow_pickle=False) as saved:
                return saved["heat"],torch.from_numpy(saved["logits"]),bool(saved["constant"].item()),(7,7)
        heat,z,constant,native=x.gradcam(net,tf,image,row.pred)
        x.confirm(row,z)
        pending=path.with_suffix(".part")
        with pending.open("wb") as f:
            np.savez(f,heat=heat,logits=z.numpy(),constant=constant)
        pending.replace(path)
        tmp=flag.with_suffix(".pending")
        tmp.write_text(a.digest(path))
        tmp.replace(flag)
        return heat,z,constant,native
    return cached


def execute(x,env,limitations,tmp,net,tf,index,pairs,sample,images,preds,stress,done):
    root=XAI/x.stamp()
    out=root/"evidence"
    out.mkdir(parents=True)
    start=time.perf_counter()
    print("Output",root,"| Re-running resumes verified global maps and rebuilds reports.")
    try:
        initial=x.logit_check(net,tf,images)
        before=x.state_hash(net)
        x.cached=cache_for(x,env)
        print("[1/5] Pair audit and contact sheets")
        audit=x.investigate(tmp,out,index,pairs)
        a.require(len(audit)==26 and len(list((out/"pairs").glob("sheet_*.png")))==7,"Pair coverage")
        (out/"architecture.txt").write_text(str(net),encoding="utf8")
        print("[2/5] Local and incremental global Grad-CAM")
        results=x.explain_test(tmp,out,net,tf,preds["test"])
        a.require(len(results["examples"])==9 and len(results["errors"])==3,"Local coverage")
        print("[3/5] Validation stability and three isolated randomizations")
        maps,summary=x.sanity(tmp,out,net,tf,sample,images)
        a.require(len(summary)==5 and summary.n.eq(9).all(),"Missing validation cases")
        checks={"champion":x.verification(net,tf,images,tmp/"model.pt",x.V2,before,initial)}
        print("[4/5] Matched V1 vs V2, including Stage 4 stress evidence")
        checks["v1"]=x.compare(tmp,out,tf,sample,images,maps,stress)
        checks["champion_final"]=x.verification(net,tf,images,tmp/"model.pt",x.V2,before,initial)
        a.require(a.digest(a.V1)==x.V1 and a.digest(a.RELEASE/"split_lock.json")==x.SEAL
                  and a.digest(a.FINAL/"handover/mobilenetv2/model.pt")==x.V2,"Source changed")
        x.write(out/"verification.json",checks)
        x.write(out/"protocol.json",dict(stage4=a.RUN,inputs=done,lock=x.SEAL,environment=env,
            seed=x.SEED,alpha=x.ALPHA,preprocessing=str(tf),test=results,randomization_seeds=[42,123,2026],
            resources=resources(x.DEVICE),analysis_seconds=time.perf_counter()-start))
        (out/"limitations.md").write_text(limitations,encoding="utf8")
        instructions=("Review all seven sheets against pairs/pair_audit.csv. Fill the separate review_decisions.csv "
                      "with reviewer, evidence notes and one decision per pair: "+", ".join(x.KINDS)+
                      ". Flag any confirmed crossing immediately in the Stage 4 conclusions. "
                      "Unresolved cases remain pending. Never edit the sealed evidence.")
        (out/"REVIEW.txt").write_text(instructions,encoding="utf8")
        audit[["pair"]].assign(reviewer="",decision="",notes="").to_csv(root/"review_decisions.csv",index=False)
        for p in [NB,Path(__file__),Path(a.__file__),Path(__file__).with_name("run_v2_xai.ps1")]:
            dest=out/"implementation"/p.relative_to(a.PROJECT)
            dest.parent.mkdir(exist_ok=True,parents=True)
            __import__('shutil').copyfile(p,dest)
        metrics=dict(flagged_pairs=len(audit),correct_maps=sum(results["correct"]),constant_maps=sum(results["constant"]))
        for condition,row in summary.iterrows():
            for field,val in row.items():
                if np.isfinite(val): metrics[condition+"_"+field]=float(val)
        artifacts={p.relative_to(out).as_posix():dict(bytes=p.stat().st_size,sha256=a.digest(p))
                   for p in out.rglob("*") if p.is_file()}
        x.write(out/"mlflow_ready.json",dict(experiment="PotatoVision_V2_XAI",params=dict(
                stage4=a.RUN,layer=x.TARGET,seed=42,champion=x.V2,v1=x.V1,lock=x.SEAL,native="7x7",review="pending"),
                metrics=metrics,artifacts=artifacts))
        print("[5/5] Verifying bundle")
        checksum=x.bundle(root,out)
        a.save(root/"COMPLETE.json",dict(evidence_sha256=checksum,stage4=a.RUN,review_required=True,
               human_review_status="pending",evaluation_clearance=False,review_pairs=26))
        print("Completed:",root,checksum,instructions,sep="\n")
    except (Exception,KeyboardInterrupt) as exc:
        a.save(root/"FAILED.json",dict(error=str(exc),kind=type(exc).__name__,valid=False))
        raise

if __name__=="__main__":
    main()
