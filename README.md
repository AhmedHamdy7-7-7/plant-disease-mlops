# Leakage-aware potato leaf classification

**New Giza University · Selected Topics · Phase 2**  
Ahmed Hamdy (202302093) · Yasin Abdallah (202302084)  
Submission deadline — December 13, 2026

**Data preparation stage.** Phase 1 proposed the full 38-class PlantVillage benchmark. Phase 2 uses the instructor-approved, three-class potato subset from [Kaggle](https://www.kaggle.com/datasets/emmarex/plantdisease). The original feedback-adjusted review is preserved in references. No models have been trained.

[Executed audit](notebooks/01_data_audit.ipynb) · [Executed preprocessing](notebooks/02_preprocessing.ipynb) · [Split checks](outputs/metrics/audit.json) · [Manifest checksums](data/manifests/v1/lock.json)

We will compare a lightweight CNN, MobileNetV2 and EfficientNetV2-B0 on the same potato partitions. The study asks how grouping affects estimates, whether transfer helps, where models look and whether performance carries to field photographs.

[Scope](docs/PROJECT_SPEC.md) · [Protocol](docs/EXPERIMENT_PLAN.md) · [Assessment checklist](docs/REQUIREMENTS_TRACEABILITY.md) · [Data card](docs/DATA_CARD.md) · [Provisional model card](docs/MODEL_CARD.md) · [Development log](docs/DEVELOPMENT_LOG.md)

## Verified data

The two matching potato directory trees in the archive represent one set of 2,152 images. All passed decoding. The seed-42 split retains 1,506 train, 323 validation and 323 locked test images. It keeps 72 visually supported multi-image components intact. No genuine specimen IDs were available. See the data card before interpreting independence.

## Verify an existing environment

Run in PowerShell from the repository root. Choose `.venv\Scripts\python.exe` in VS Code for Python and notebook kernels. Activation and system policy changes are unnecessary.

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m scripts.check_environment
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\jupyter.exe --version
.\.venv\Scripts\mlflow.exe --version
```

Diagnostics import packages, report device and memory, run a tensor operation and check pretrained metadata offline. Check the CUDA flag separately. CPU fallback permits utility checks. It does not validate GPU execution.

## New Windows x64 checkout

Use Git and Python 3.11. If the launcher already lists 3.11, create a new environment with `py -3.11 -m venv .venv`. Otherwise, with a working Python and pip, use this local bootstrap in a fresh checkout. Keep .python in place as long as .venv depends on it.

```powershell
python -m pip install --target tmp/tools uv==0.13.14
$env:UV_PYTHON_INSTALL_DIR = "$PWD\.python"
$env:UV_CACHE_DIR = "$PWD\tmp\uv-cache"
.\tmp\tools\bin\uv.exe venv --python 3.11 --seed .venv
```

Install the [matched Windows PyTorch pair](https://pytorch.org/get-started/previous-versions/) from its CUDA 12.6 index, then install remaining packages from PyPI. The driver-reported CUDA ceiling does not select the wheel. Use the verified lock for reproduction and requirements.txt for deliberate dependency updates.

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.12.1 torchvision==0.27.1 --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
```

Run the verification block above. No model weights are required for preparation.

## Reuse the frozen split

For a new checkout with the versioned manifests, acquire the original archive only if missing. Keep it private. Run in PowerShell from the project root.

```powershell
if (-not (Test-Path data/raw/plantdisease.zip)) {
    curl.exe -fLsS --retry 2 https://www.kaggle.com/api/v1/datasets/download/emmarex/plantdisease -o data/raw/plantdisease.zip
}
.\.venv\Scripts\python.exe -m src.data.archive
.\.venv\Scripts\python.exe -m scripts.check_data
```

The restore command checks the ZIP digest before extracting the audited tree. Stop if Kaggle has changed the archive. The development check verifies training and validation files and tests all three profiles on real training batches. Use `make_loader("mobilenetv2", "train", seed=42)` from src.data.loaders. Pass `batch_size=8` if a later memory check requires it. Keep test access locked.

The original build used `python -m scripts.audit_data`, visual inspection and recorded decisions in configs/review.json, followed by `python -m scripts.prepare_split`. Both build commands refuse to overwrite v1. For independent reproduction use a separate fresh working directory with the same source and configs, empty data/manifests and the original archive. Compare manifest hashes with the reference version. Keep the sealed checkout unchanged.

To refresh the evidence notebooks from their saved audit tables and development data, use the isolated environment.

```powershell
.\.venv\Scripts\jupyter-nbconvert.exe --to notebook --execute --inplace --ExecutePreprocessor.timeout=180 notebooks/01_data_audit.ipynb notebooks/02_preprocessing.ipynb
```

## Configuration and layout

`load_config` in src/utils/config.py combines configs/default.yaml with one model-only profile. Settings are starting points. Example inspection from the root follows.

```powershell
.\.venv\Scripts\python.exe -c "from src.utils.config import load_config; print(load_config('efficientnetv2'))"
```

Use auto, cpu or cuda for the device. Keep workers at zero on Windows until guarded multiprocessing has been tested. Seed before model construction and pass the returned generator and seed_worker to future loaders. Seeds improve repeatability without guaranteeing identical results across software or hardware.

- data/raw and data/external are local only. Versioned partitions are under data/manifests/v1.
- src/data and src/utils contain the data pipeline and shared utilities. Run scripts as modules from the root.
- notebooks contains executed workflows with real outputs. outputs holds figures, metrics, local checkpoints and MLflow evidence.
- references preserves course materials. Check redistribution rights before sharing. paper is reserved for the updated paper.

## Team workflow

Keep the original group. Once GitHub publication is authorized, use one shared repository. Each student uses their own GitHub identity and verified commit email, takes a defined task, creates a branch, commits their own work and requests peer review. Link changes to the assessment checklist. Review diffs for secrets, data and oversized artifacts before staging. Never backfill contributions. Record the commit and manifest hash with each experiment.

Run tests before merge and rerun notebooks from a clean kernel with outputs saved. For final evaluation retain the original execution and use saved predictions for downstream reporting. Never repeat a locked test for a notebook refresh. Follow the [submission and discussion checklist](docs/REQUIREMENTS_TRACEABILITY.md) before the deadline.
