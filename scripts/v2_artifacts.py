"""Offline import and integrity checks for the frozen field release."""
import csv
import hashlib
import json
import os
import shutil
import time
import zipfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
BASE = PROJECT / "outputs/v2"
RELEASE = BASE / "field_8286529_final_seed42"
RUN = "20261221T015214_042057Z"
FINAL = BASE / "results/final_evaluation" / RUN
DOWNLOADS = Path.home() / "Downloads"
V1 = PROJECT / "outputs/checkpoints/97566557a1374ec2bbc3ab74b9f50f1a.pt"
SEAL = "a00dc871a3e10468109cd57b89bf4dc5f9320a5e2c2f2174ab88b547b62f5649"
PINS = {
    "train.zip": "b9c3515ef3788739acdfdb33a2cb212e83bdef560bd73e383814f64d827240d4",
    "validation.zip": "712073717b92cd3a635873bbc3bacfeede1f7c900015059930f402e71c89fb72",
    "test.zip": "bfd6f3c0c071cbe6a14d4d239baa135dcc16ec5abc58a9d64c0382941e9a35e7",
    "release_manifest.csv": "7f1d2f9c72eb044c44f92acd3981d48ef1a982275fcb49260f60adf50a48eec2",
}
MODELS = {
    "baseline": (3, "7ad0ca281077f697be4795b6fbc54ba5ddafbd1cbb70993c97212a439a5f62ae"),
    "mobilenetv2": (19, "90b5542820a17adf67028211ac63dc09c4eb057bd0ceda675cebb7ba7e2b732b"),
    "efficientnetv2": (8, "7978ad40103c55fff6ac40d132af8d96c87a91734ed7c5545911fb4fadfddeec"),
}
STAGE2 = "20261220T231610_958680Z"
LABELS = ["early_blight", "late_blight", "healthy"]


def require(condition, reason):
    if not condition:
        raise ValueError(str(reason))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path, data):
    tmp = path.with_suffix(path.suffix + ".pending")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def install(stream, dest, expected, size=None):
    dest.parent.mkdir(exist_ok=True, parents=True)
    if not dest.exists():
        tmp = dest.with_name(dest.name + ".part")
        with tmp.open("wb") as f:
            shutil.copyfileobj(stream, f, 2**20)
        require(digest(tmp) == expected and (size is None or tmp.stat().st_size == size), tmp)
        tmp.rename(dest)
    require(digest(dest) == expected and (size is None or dest.stat().st_size == size), dest)


def stage(dest, expected, source=None, size=None):
    if dest.exists():
        require(digest(dest) == expected and (size is None or dest.stat().st_size == size), dest)
        return
    candidate = DOWNLOADS / (source or dest.name)
    if candidate.is_file() and digest(candidate) == expected:
        with candidate.open("rb") as f:
            install(f, dest, expected, size)
        return
    for outer in DOWNLOADS.glob("drive-download-20261221*.zip"):
        with zipfile.ZipFile(outer) as z:
            if dest.name in z.namelist() and z.getinfo(dest.name).file_size == size:
                with z.open(dest.name) as f:
                    install(f, dest, expected, size)
                return
    raise FileNotFoundError(f"Missing verified input {dest.name} in {DOWNLOADS}")


def unpack(path, folder):
    # Only allow regular evidence members with simple relative names.
    import re
    with zipfile.ZipFile(path) as z:
        seen = set()
        require(sum(i.file_size for i in z.infolist()) < 512 * 2**20, path)
        for i in z.infolist():
            if i.is_dir():
                continue
            name = i.filename
            require(all(re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", part)
                        and not Path(part).is_reserved() and not part.endswith(".")
                        for part in name.split("/")), name)
            dest = folder / name
            require(dest.resolve().is_relative_to(folder.resolve()) and dest not in seen, name)
            seen.add(dest)
            from io import BytesIO
            data = z.read(i)
            install(BytesIO(data), dest, hashlib.sha256(data).hexdigest(), len(data))


def import_evidence():
    require(digest(V1) == "2da34a9b1d0f2e2806743cd041b0211ce79d6112a0d04e6962feb77c101d602d", V1)
    stage(FINAL/"COMPLETE.json", "52dd71849abca238276e7ec3591e4e92dfe87aa2ef71ee30f78e39d50e25dfb9")
    done = read(FINAL/"COMPLETE.json")
    for name in ("evidence", "handover"):
        p = FINAL/(name+".zip")
        stage(p, done[name+"_sha256"])
        unpack(p, FINAL/name)
    require(digest(FINAL/"evidence/frozen_selection.json")==done["selection_sha256"], "Selection")
    d2 = BASE/"results/v1_field_baseline"
    d3 = BASE/"training/field_v2_01"
    stage(d2/"baseline.zip","7724c14540da6cd9b25635f3f33d4eb6b53efb22fbf53b4d18c6aab92b76f93a",
          "20261220T231610_958680Z-20261220T232723Z-1-001.zip")
    unpack(d2/"baseline.zip",d2)
    marker=read(d2/STAGE2/"SUCCESS.json")
    require(marker["lock_sha256"]==SEAL and marker["partition"]=="validation", "Stage 2 release")
    for name,h in marker["files"].items():
        p=d2/STAGE2/name
        require(p.resolve().is_relative_to((d2/STAGE2).resolve()) and digest(p)==h,name)
    stage(d3/"PotatoVision_V2_Training_Evidence.zip","0a995ade36b97e164f4d28fa1eb313ae1b0dee4f391dab947e67e680fd881241")
    unpack(d3/"PotatoVision_V2_Training_Evidence.zip",d3)
    manifest=read(FINAL/"handover/manifest.json")
    require(manifest["selection_sha256"]==done["selection_sha256"] and manifest["lock_sha256"]==SEAL
            and manifest["classes"]==LABELS, "Wrong handover")
    for name,(epoch,h) in MODELS.items():
        source=d3/"primary"/name/"seed_42"
        model=FINAL/"handover"/name
        cfg=read(model/"config.json")
        ref=manifest["models"]["v2_"+name]
        require(ref["seed"]==42 and ref["epoch"]==epoch and ref["sha256"]==h and ref["classes"]==LABELS, name)
        require(cfg["classes"]==LABELS and cfg["seed"]==42 and cfg["lock_sha256"]==SEAL and
                cfg["model"]==name and not cfg["control"] and cfg==read(source/"config.json"), name)
        for fn in ("config.json","model.pt"):
            require(digest(model/fn)==manifest["sha256"][name+"/"+fn],fn)
        require(digest(model/"model.pt")==h==read(source/"best.json")["sha256"],name)
        for fn in ("best.json","history.csv","clean_train.json","summary.json","config.json",f"epoch_{epoch:02d}.json"):
            require(read(source/fn)==read(FINAL/"evidence"/name/fn) if fn.endswith(".json") else
                    (source/fn).read_text()==(FINAL/"evidence"/name/fn).read_text(), fn)
        records=sorted(source.glob("epoch_*.json"))
        require(len(records)==read(source/"summary.json")["epochs"] and
                max((read(p) for p in records),key=lambda r:r["validation"]["macro_f1"])["epoch"]==epoch,name)
        print("Verified Stage 3/4",name,epoch,h[:12])


def import_release():
    stage(RELEASE/"split_lock.json", SEAL)
    lock=read(RELEASE/"split_lock.json")
    require(lock["classes"]==LABELS and all(lock["files"][k]==h for k,h in PINS.items()),"Release pins")
    for n in ["train.csv","validation.csv","test.csv","links.csv","audit.json",*PINS]:
        stage(RELEASE/n,lock["files"][n],size=lock["bytes"][n])
        print("Verified",n,lock["bytes"][n])


def verify_images():
    from PIL import Image, ImageOps
    from io import BytesIO
    from tqdm import tqdm
    from collections import Counter
    def rows(name):
        with (RELEASE/name).open(encoding="utf8",newline="") as f:
            return list(csv.DictReader(f))
    full=rows("release_manifest.csv")
    require(len(full)==8154,"Selection count")
    for key in ("sha256","pixel_sha256","id","path","duplicate_id"):
        require(len({r[key] for r in full})==len(full),key)
    groups={}
    for r in full:
        require(r["group_id"] and groups.setdefault(r["group_id"],r["split"])==r["split"],"Group leakage")
    report={"seal":SEAL,"groups":len(groups),"images":len(full),"group_crossings":0,"splits":{}}
    for part,count in [("train",1902),("validation",408),("test",408)]:
        subset=rows(part+".csv")
        require(subset==[r for r in full if r["split"]==part],part)
        counts=Counter(r["label"] for r in subset)
        require(counts==dict.fromkeys(LABELS,count),part)
        with zipfile.ZipFile(RELEASE/(part+".zip")) as z:
            require(z.namelist()==[r["path"] for r in subset],part)
            for r in tqdm(subset,desc="CRC + SHA + RGB "+part,mininterval=10):
                raw=z.read(r["path"])
                require(hashlib.sha256(raw).hexdigest()==r["sha256"] and
                        f'{z.getinfo(r["path"]).CRC:08x}'==r["crc32"],r["id"])
                with Image.open(BytesIO(raw)) as im:
                    rgb=ImageOps.exif_transpose(im).convert("RGB")
                    require(hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest()==r["pixel_sha256"],r["id"])
        report["splits"][part]=dict(counts)
    report["checks"]=["ZIP membership and CRC32","file SHA256","EXIF-corrected RGB SHA256","manifest and group isolation"]
    save(BASE/"image_integrity.json",report)
    print(report)

if __name__=="__main__":
    import_evidence()
    import_release()
    verify_images()
