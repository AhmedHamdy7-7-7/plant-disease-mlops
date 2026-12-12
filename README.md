# Leakage-aware potato leaf classification

**New Giza University · Selected Topics · Phase 2**  
Ahmed Hamdy (202302093) · Yasin Abdallah (202302084)  
Submission deadline — December 12, 2026 at 11:59 PM Cairo time

Phase 1 proposed the full 38-class PlantVillage benchmark. Phase 2 uses the instructor-approved, three-class potato subset from [Kaggle](https://www.kaggle.com/datasets/emmarex/plantdisease). The revised review is preserved in references.

[Executed audit](notebooks/01_data_audit.ipynb) · [Executed preprocessing](notebooks/02_preprocessing.ipynb) · [Split checks](outputs/metrics/audit.json) · [Manifest checksums](data/manifests/v1/lock.json)

We compare a lightweight CNN, MobileNetV2 and EfficientNetV2-B0 on the same potato partitions. The study asks how grouping affects estimates, whether transfer helps, where models look and whether performance carries to field photographs.

[Scope](docs/PROJECT_SPEC.md) · [Protocol](docs/EXPERIMENT_PLAN.md) · [Assessment checklist](docs/REQUIREMENTS_TRACEABILITY.md) · [Data card](docs/DATA_CARD.md) · [Frozen model card](docs/MODEL_CARD.md) · [Development log](docs/DEVELOPMENT_LOG.md)

## Results and scope

| Architecture | Grouped test accuracy (%) | Grouped test macro-F1 (%) |
|---|---:|---:|
| Custom CNN | 96.28 ± 1.88 | 95.57 ± 0.99 |
| MobileNetV2 | 98.76 ± 0.31 | 97.94 ± 0.68 |
| EfficientNetV2-B0 | 99.69 ± 0.00 | 99.38 ± 0.35 |

These are [means and sample SDs](outputs/results/seed_summary.csv) across seeds 42, 123 and 2026 on the same split. [Selection](outputs/results/selection.json) used mean best validation macro-F1, with the highest-scoring seed and lowest seed on ties within each architecture. The selected EfficientNet seed 42 had [99.18% individual test macro-F1](outputs/results/test_per_seed.csv) and 322/323 correct. One late-blight leaf was classified healthy. MobileNet seed 123 is the challenger.

The [conventional comparison](outputs/results/random_minus_grouped.csv) repartitioned development images only. The random protocol shared 18 groups without consistent score inflation. [Supplementary validation](docs/SUPPLEMENTARY_RESULTS.md) found pretraining and partial fine-tuning gains under the tested budgets. Severe blur reduced champion macro-F1 to 75.06% versus 96.05% for MobileNet. Training seeds cannot quantify variation across farms. Controlled backgrounds, unknown specimen identities and only 23 healthy test images limit interpretation.

## Explainability evidence

Yasin Abdallah's [executed notebook](notebooks/07_explainable_ai.ipynb) explains nine correct predictions and the [one late-blight error](outputs/figures/xai/champion_error_gradcam.png) using EfficientNetV2-B0's 7 x 7 `conv_head` output. Three correct examples per class were selected by filename order. These are high-confidence illustrations. Attribution near the background may suggest a shortcut but cannot establish causality or lesion localization.

On the error image, resetting only the copied convolutional head with seed 42 gave [Spearman correlation -0.4608](outputs/metrics/xai/randomization_sanity_check.csv) for the fixed healthy target. This is a single-image sensitivity check. Retrospective MLflow run `ca6a0c7c066149e0a939019e1e0c5e7f` in `potato-xai` records the local analysis and randomization evidence. See the [run table](outputs/submission_evidence/runs.csv), [metrics](outputs/submission_evidence/xai-run.png) and [artifact view](outputs/submission_evidence/xai-artifacts.png).

### Post-submission reproducibility supplement

The [submitted revision](https://github.com/AhmedHamdy7-7-7/plant-disease-mlops/tree/adc833a6d5ac6ab7c80d791668a9c6c0480aa718) included the independently reproduced local Grad-CAM and randomization check. Yasin Abdallah supplied the [global and stability script](scripts/xai_global_stability.py), figures and CSVs after submission. Only the script paths were adapted. This review checked the code, sample identities and saved statistics without rerunning either analysis. The original MLflow run excludes this supplement.

- [Global maps](outputs/figures/xai/class_aggregated_gradcam.png) average separately normalized maps for [322 correct predictions](outputs/metrics/xai/class_aggregated_gradcam_summary.csv) (150 early, 149 late, 23 healthy). The error is excluded. Unaligned images and individual scaling limit spatial and magnitude comparisons.
- [Stability](outputs/figures/xai/gradcam_stability.png) uses the same nine selected examples with fixed true-class targets. The [18 observations](outputs/metrics/xai/gradcam_stability.csv) give [mean Spearman correlations](outputs/metrics/xai/gradcam_stability_summary.csv) of 0.8885 after inverse-aligning horizontal flips and 0.9948 after increasing brightness by 6%. Neither transformation changed a recorded prediction. This small sample cannot establish general robustness. No independent field evaluation was completed.

The script uses the same private handover and raw inputs described below. Use a scratch checkout for any future execution because it writes to the saved figure and CSV paths.

To repeat the notebook, start from the repository root with the private handover extracted to `yasin_handover/` and the original images under `data/raw/`. Use a scratch copy because the notebook writes figures and CSVs under `outputs/`.

[Evidence audit](docs/PRE_SUBMISSION_AUDIT.md) · [Final integration and submission](docs/FINAL_SUBMISSION_CHECKLIST.md) · [Discussion](docs/DISCUSSION_GUIDE.md) · [Private recovery procedure](docs/BACKUP_RECOVERY.md)

## PotatoVision AI

Explore both frozen classifiers, compare class-specific Grad-CAM maps and review the saved study results. This local academic prototype accepts potato leaf photographs. Its three-class confidence scores cannot guarantee field accuracy.

**Model access.** Request the private two-model bundle from Ahmed through an authorized channel. Extract the two original files into `outputs/checkpoints/` or configure the role variables in the application guide. The earlier champion handover alone cannot run both models.

- Champion v1 — `66408a1fd1544946a21867f95bb9ed46.pt`
- Challenger v2 — `97566557a1374ec2bbc3ab74b9f50f1a.pt`

Choose **CPU → Local checkpoint** to upload images without the dataset, ImageNet downloads or a tracking server. Missing or mismatched weights stop inference. Automatic mode first tries the original MLflow registry. The full verification suite requires the private research checkout, including all original checkpoints, development images, official initialization files and application dependencies.

From the project root with the existing Python environment and a verified checkpoint or the original registry available, run

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-app.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

Open [PotatoVision AI](http://127.0.0.1:8501). See the [application guide](docs/APPLICATION_GUIDE.md) for portable weights, setup on a fresh machine, a demonstration sequence and limitations. [Rendered comparison](outputs/application_evidence/02_comparison.png)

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

Install the application dependencies for Streamlit and its tests. For CPU-only installation follow the [application guide](docs/APPLICATION_GUIDE.md#fresh-windows-checkout).

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-app.txt
.\.venv\Scripts\python.exe -m pip check
```

The data preparation stage does not need model weights. Restore the private artifacts before attempting the complete verification block.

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

Open the executed notebooks as saved. Avoid in-place refreshes of archived evidence. Use a separate working copy for any independent reproduction.

## Configuration and layout

`load_config` in src/utils/config.py combines configs/default.yaml with one model-only profile. Settings are starting points. Example inspection from the root follows.

```powershell
.\.venv\Scripts\python.exe -c "from src.utils.config import load_config; print(load_config('efficientnetv2'))"
```

Use auto, cpu or cuda for the device. Keep workers at zero on Windows until guarded multiprocessing has been tested. Seed before model construction and pass the returned generator and seed_worker to future loaders. Seeds improve repeatability without guaranteeing identical results across software or hardware.

- data/raw and data/external are local only. Versioned partitions are under data/manifests/v1.
- src/data and src/utils contain the input pipeline. src/models, src/training, src/evaluation and src/mlops implement the research workflow. Run scripts as modules from the root.
- `src/experiments/` and `configs/supplementary/` define post-primary validation studies. `app.py`, `src/application/` and `.streamlit/config.toml` implement the local interface. Documentation is in `docs/` and tests are in `tests/`.
- notebooks contains executed workflows with real outputs. outputs holds figures, metrics, local checkpoints and MLflow evidence.
- references preserves course materials. Check redistribution rights before sharing. paper is reserved for the updated paper.

## Team workflow

Use the [shared repository](https://github.com/AhmedHamdy7-7-7/plant-disease-mlops) and one feature branch per contributor. Each student uses their own GitHub identity and verified commit email, commits their own work and requests peer review. Link changes to the assessment checklist. Review diffs for secrets, data and oversized artifacts before staging. Never backfill contributions. Record the commit and manifest hash with each experiment.

Run tests before merge. Authors should save outputs for their new analysis notebooks without rerunning protected workflows. For final evaluation retain the original execution and use saved predictions for downstream reporting. Never repeat a locked test for a notebook refresh. Follow the [submission and discussion checklist](docs/FINAL_SUBMISSION_CHECKLIST.md) before the deadline.

## Local tracking and experiment reproduction

Run PowerShell from the repository root. The local server uses http://127.0.0.1:5000 with SQLite in mlflow.db and served artifacts under mlartifacts. Keep both together and private. The helper writes a process record and logs to tmp. Use start only if status shows the server is offline. Stop only after all clients have finished logging.

```powershell
if (Get-NetTCPConnection -LocalPort 5000 -State Listen -ErrorAction SilentlyContinue) {
    .\scripts\tracking.ps1 status
} elseif ((Test-Path .\mlflow.db) -and (Test-Path .\mlartifacts)) {
    .\scripts\tracking.ps1 start
} else {
    Write-Warning 'Original store unavailable. Use local checkpoints.'
}
```

For analysis, use the stored output tables and executed notebooks. See the [handover guide](docs/YASIN_INTEGRATION.md) for the separately supplied ZIP. The Git repository excludes raw images, weights and the local tracking database.

**Independent reproduction only.** Use a separate clean checkout of the audited implementation revision `f95d56d`, with the v1 manifests restored as above, a separate empty tracking backend and fresh output paths for generated results. Do not delete the existing archive of evidence. Use the same Python environment, GPU and tracking settings, and start the isolated server before training with `.\scripts\tracking.ps1 start` only on a separate reproduction machine. The archived run sequence below writes evidence. Never run it on the submission checkout. Run in order. No changes to the protocol are permitted after selection.

```powershell
$env:PYTHONIOENCODING = 'utf-8'
$env:MLFLOW_DISABLE_AGENT_HINT = '1'
.\.venv\Scripts\python.exe -m scripts.weights
.\.venv\Scripts\python.exe -m scripts.train benchmark
.\.venv\Scripts\python.exe -m scripts.train primary
.\.venv\Scripts\python.exe -m scripts.train random
.\.venv\Scripts\python.exe -m scripts.research compare
.\.venv\Scripts\python.exe -m scripts.research latency
.\.venv\Scripts\python.exe -m scripts.research freeze
.\.venv\Scripts\python.exe -m scripts.research final-test
.\.venv\Scripts\python.exe -m scripts.registry register
.\.venv\Scripts\python.exe -m scripts.registry verify
.\.venv\Scripts\python.exe -m scripts.registry export
.\.venv\Scripts\python.exe -m scripts.summarize
```

Training resumes by skipping confirmed completed runs, restarting an interrupted fit from its original seed with a new run ID. Best checkpoints are saved atomically. A CUDA allocation failure in benchmarking retries all profiles at 8 and then 4. A primary failure stops the sequence. Keep the same batch size across a reported matrix. Exact bitwise reproducibility across devices is not guaranteed. The selection file disables further primary training. During evaluation, reissuing final-test after interruption reuses completed prediction files and verifies checksums. Never rerun a completed test to revise a model.

With the local registry running, the following loads the selected champion and the runner-up as CPU PT2 modules for inference on **preprocessed float32 NCHW** tensors. The portable eager checkpoint is the appropriate interface for convolution hooks.

```python
import mlflow
import mlflow.pytorch

mlflow.set_tracking_uri("http://127.0.0.1:5000")
champion = mlflow.pytorch.load_model("models:/PotatoDiseaseClassifier@champion")
challenger = mlflow.pytorch.load_model("models:/PotatoDiseaseClassifier@challenger")
```

Run offline tests with `python -m pytest -q`. To include all live registry tests after registration, set `$env:CHECK_MLFLOW='1'` first and use Ahmed's local server with its original artifacts and checkpoints. No test creates a synthetic tracking run.

After capturing screenshots in outputs/mlflow_evidence, create the transfer bundle once with `python -m scripts.package_handover`. It refuses to replace an existing bundle. Use `python -m scripts.verify_handover` to check an extracted copy.
