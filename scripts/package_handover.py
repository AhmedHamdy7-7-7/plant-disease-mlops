"""Assemble a relative-path handover and verify a fresh ZIP extraction."""

import shutil
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import torch

from scripts.verify_handover import verify_package
from src.data.archive import digest
from src.data.loaders import preprocessing
from src.data.split import VERSION
from src.evaluation.selection import verify
from src.mlops import EVIDENCE, RESULTS, git_info, read, write
from src.mlops.registry import representative
from src.utils.paths import ROOT


def package():
    frozen = verify()
    row = representative(frozen, "champion")
    commit = git_info()["commit"]
    bundle = ROOT / "yasin_handover"
    bundle.mkdir(exist_ok=False)
    champion = bundle / "champion"
    champion.mkdir()
    shutil.copyfile(ROOT / row["checkpoint"], champion / "champion.pt")
    write(champion / "metadata.json", {k: v for k,v in row.items() if k != "checkpoint"})
    write(champion / "class_mapping.json", frozen["mapping"])
    write(champion / "config.json", frozen["configs"][row["profile"]])
    write(champion / "preprocessing.json", dict(mode="RGB", transforms=str(preprocessing(row["profile"], False)),
                                                grad_cam=row["target_layer"], commit=commit))
    shutil.copytree(VERSION, bundle / "manifests", copy_function=shutil.copyfile)
    shutil.copytree(EVIDENCE, bundle / "mlflow_evidence", ignore=shutil.ignore_patterns(".gitkeep"))
    (bundle / "results").mkdir()
    for f in RESULTS.iterdir():
        if f.suffix in (".json", ".csv", ".sha256") and f.is_file():
            shutil.copyfile(f, bundle / "results" / f.name)
    (bundle / "figures").mkdir()
    shutil.copyfile(RESULTS / "comparison.png", bundle / "figures" / "comparison.png")
    for kind in ("primary", "random"):
        for run in sorted((RESULTS / kind).iterdir()):
            if not run.is_dir():
                continue
            target = bundle / "training_histories" / kind / run.name
            target.mkdir(parents=True)
            for name in ("history.csv", "summary.json", "validation_report.json"):
                shutil.copyfile(run / name, target / name)
            shutil.copyfile(run / "curves.png", bundle / "figures" / f"{kind}-{run.name}.png")
            if kind == "primary":
                shutil.copyfile(RESULTS / "final" / run.name / "confusion.png",
                                bundle / "figures" / f"confusion-{run.name}.png")
    note = (ROOT / "docs" / "YASIN_INTEGRATION.md").read_text(encoding="utf8")
    (bundle / "HANDOVER.md").write_text(
        f"# Offline package · {row['architecture']} · seed {row['seed']}\n\n"
        f"Use source commit `{commit}` on feature/training-mlops. "
        f"Primary run `{row['run_id']}`. Grad-CAM layer `{row['target_layer']}`.\n\n" + note,
        encoding="utf8")
    write(bundle / "artifact_checksums.json", {
        p.relative_to(bundle).as_posix(): digest(p) for p in sorted(bundle.rglob("*")) if p.is_file()})
    archive = ROOT / "yasin_handover.zip"
    with ZipFile(archive, "x", compression=ZIP_DEFLATED) as z:
        for p in sorted(bundle.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(ROOT).as_posix())
    with tempfile.TemporaryDirectory(dir=ROOT / "tmp") as tmp:
        with ZipFile(archive) as z:
            z.extractall(tmp)
        checks = verify_package(Path(tmp) / bundle.name)
    proof = dict(**checks, commit=commit, zip_sha256=digest(archive), bytes=archive.stat().st_size)
    write(RESULTS / "handover_verification.json", proof)
    print(archive, proof)


if __name__ == "__main__":
    torch.set_num_threads(2)
    package()
