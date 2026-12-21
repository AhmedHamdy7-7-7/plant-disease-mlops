# PotatoVision AI · Potato leaf classification under domain shift

**New Giza University · Selected Topics · Phase 2 field revision**

[Field evidence](docs/v2/HANDOVER.md) · [Verified metrics](docs/v2/verified_metrics.json) · [Explanation comparison](docs/v2/cam/report.md) · [MLflow runs](docs/v2/tracking/all_runs.csv) · [Original submission](https://github.com/AhmedHamdy7-7-7/plant-disease-mlops/tree/adc833a6d5ac6ab7c80d791668a9c6c0480aa718)

A model can score well on isolated leaves and struggle in field photographs. Instructor feedback about overfitting prompted us to freeze the PlantVillage models, measure the shift, and train a separate set of field models. The task has three classes in a fixed order — early blight, late blight and healthy.

> **Interpretation.** V2 MobileNetV2 classified 1,221 of 1,224 locked field images correctly. All 26 cross-partition similarity flags await human review. Related views could inflate performance and affect validation-based selection. These data cannot establish specimen independence or performance on unseen farms. This is a research demonstration.

![PotatoVision attribution controls](docs/v2/cam/leaf.png)

## Four evaluation questions

| Evaluation | Population | MobileNetV2 accuracy | Macro-F1 |
|---|---|---:|---:|
| V1 PlantVillage, mean across three seeds | 323 controlled test images | 98.76% | 97.94% |
| Frozen V1 on field validation, Stage 2 | 1,224 field images | 78.59% | 77.01% |
| Frozen V1 on locked field test | 1,224 field images | 79.66% | 78.89% |
| V2 on the same locked field test | 1,224 field images | 99.75% | 99.75% |
| Exploratory V2 post-hoc analysis | 1,195 retained images | 99.75% | 99.75% |

### Field results by architecture

| Model | V1 locked accuracy / F1 | V2 locked accuracy / F1 | V2 retained accuracy / F1 |
|---|---:|---:|---:|
| Custom CNN | 38.15 / 26.22 | 94.85 / 94.82 | 94.73 / 94.73 |
| MobileNetV2 | 79.66 / 78.89 | 99.75 / 99.75 | 99.75 / 99.75 |
| EfficientNetV2-B0 | 79.98 / 79.85 | 99.75 / 99.75 | 99.75 / 99.75 |

Values are percentages and F1 is macro-averaged. [Frozen validation](docs/v2/field/frozen_validation.csv), [FP32 evaluation](docs/v2/field/all_metrics.csv), [per-class scores](docs/v2/field/per_class.csv), [paired intervals](docs/v2/field/paired_bootstrap.csv) and [sensitivity](docs/v2/field/sensitivity.csv) document the separate protocols. The model choice preceded test scoring.

## Data, grouping and training

V1 used 2,152 controlled [PlantVillage images](https://www.kaggle.com/datasets/emmarex/plantdisease). V2 uses smartphone photographs from Mbeya, Tanzania, by H. Laizer and N. Mduma, [Zenodo 8286529](https://doi.org/10.5281/zenodo.8286529), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Published field figures show selected images resized, annotated and overlaid with model attributions.

- Dispersed ZIP windows used HTTP byte ranges, entry CRCs and SHA-256. The 40% cumulative payload ceiling applies per source archive. No whole-source checksum verification is claimed. Stage 1B expanded the original seed-42 candidate coverage with seed 4217.
- The audit combined file and decoded-pixel hashes, perceptual hashes, bounded retrieval, ORB/RANSAC and connected components. Reliable specimen and farm identifiers were unavailable. The [frozen membership](docs/v2/field/split.csv) has 2,718 per class, with 1,902 training, 408 validation and 408 test per class. Totals are 5,706 / 1,224 / 1,224. Known groups and exact hashes do not cross partitions.
- The scratch CNN and two ImageNet transfer models used seed 42, 224×224 inputs, batch 32, AdamW, weight decay 0.001, dropout 0.30, label smoothing 0.05 and training-only augmentation. Transfer training opened the backbone after three head epochs. Selection used maximum validation macro-F1, earliest tie, patience four and a 20-epoch cap. The balanced data used uniform shuffle.
- Selected epochs were 3, 19 and 8 respectively. MobileNetV2's clean training minus logged validation F1 gap was 0.45 percentage points. [Curves](docs/v2/field/learning_curves.png) and [gaps](docs/v2/field/gaps.csv) help assess overfitting. A single seed and shared acquisition conditions limit interpretation. There is no causal estimate for the regularization bundle.

## Residual similarity, calibration and explainability

Joining all 26 flagged relationships to existing groups before reading prediction correctness excluded 29 healthy test images in eight connected components touching development. All six models used the same 266 retained components. The unchanged rounded champion result cannot repair possible train–validation leakage. [Human review](docs/v2/field/human_review.csv) is pending for every pair.

Champion locked ECE was 0.0372 and multiclass Brier score was 0.0101. Reducing validation images to 48 pixels before resizing cut macro-F1 to 62.27%. [Robustness](docs/v2/field/validation_stress.png) is a synthetic stress check.

The [global maps](docs/v2/stage5/test_cam/global.png) average 1,221 correct cases. Local explanations default to standard Grad-CAM at `features.18.0`. The 7×7 grid explains broad regions. Three grids and four methods gave 360 matched observations on 30 balanced validation images from 27 groups. Standard Grad-CAM achieved 0.599 deletion and 0.834 insertion AUC versus 0.689 and 0.687 for random masking. Its flip and brightness correlations were 0.724 and 0.965, and similarity to a randomized clone was −0.030. All 30 original maps matched Stage 5 exactly. No original maps were constant.

[Method results](docs/v2/cam/summary.csv) include least-first masking and CPU/CUDA latency. [Examples](docs/v2/cam/figures/early_blight.png) and [unstable cases](docs/v2/cam/figures/flip_sensitive.png) illustrate why finer grids need caution. No significance or lesion segmentation claims are supported.

## Run the revision

Follow the Windows environment instructions below or use Python 3.11 with matching PyTorch and torchvision wheels, `requirements.txt` and `requirements-app.txt`. See the [artifact placement and independent reproduction guide](docs/v2/HANDOVER.md). A checkout contains tables and code. Bring matching weights and evidence separately for inference.

```powershell
.\scripts\tracking.ps1 start
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

Open [MLflow](http://127.0.0.1:5000) and [Streamlit](http://127.0.0.1:8501). The [comparison page](docs/v2/cam/compare.png) shares target layers across matching architectures and offers Grad-CAM, Grad-CAM++, LayerCAM, HiResCAM, native grids and opacity controls. CPU and CUDA use native PyTorch. Generic GPU pyfunc serving remains unverified.

The store has 54 V1 runs plus 27 V2 runs across nine V2 experiments. [Registry](docs/v2/tracking/stage6/registry.png) versions 1 and 2 retain their V1 aliases. Version 3 is MobileNetV2 @v2_champion and version 4 is EfficientNetV2-B0 @v2_challenger. [Stage 6.1 run](docs/v2/tracking/run.png) · [Experiment](docs/v2/tracking/experiment.png).

Ahmed Hamdy (202302093) led V1 data, modeling, evaluation, tracking and application work and implemented V2. Yasin Abdallah (202302084) led V1 explainability, associated figures and report updates. Both contributed to V1 framing, literature review and interpretation.

---

# Original V1 documentation

The following sections retain the historical PlantVillage scope, dates, model roles and reproduction instructions. The revision above supersedes the original app defaults.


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
