"""Create a separate, portable supplementary reading package from tracked files."""
import hashlib
import subprocess
import zipfile
from pathlib import Path

from src.utils.paths import ROOT


def main():
    paths = subprocess.check_output([
        "git", "ls-files", "--", "docs/SUPPLEMENTARY*.md", "configs/supplementary",
        "outputs/supplementary", "notebooks/09*.ipynb", "notebooks/10*.ipynb"],
        cwd=ROOT, text=True).splitlines()
    allowed = {".md", ".yaml", ".csv", ".json", ".png", ".ipynb", ".gz"}
    files = [p for p in paths if Path(p).suffix in allowed]
    required = ["docs/SUPPLEMENTARY_RESULTS.md", "outputs/supplementary/summary.json",
                "notebooks/09_ablation_studies.ipynb", "notebooks/10_robustness_and_calibration.ipynb"]
    if not set(required) <= set(files):
        raise ValueError("Missing deliverables")
    path = ROOT / "supplementary_yasin.zip"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in files:
            archive.write(ROOT / name, name)
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() or archive.namelist() != files:
            raise ValueError("Archive integrity")
        for name in files:
            if archive.read(name) != (ROOT/name).read_bytes():
                raise ValueError(name)
    print(len(files), path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
