# Development log

**New Giza University · Selected Topics · Phase 2**  
Ahmed Hamdy (202302093) · Yasin Abdallah (202302084)  
Submission deadline — December 12, 2026 at 11:59 PM Cairo time

This log preserves the early project state. Use [current traceability](REQUIREMENTS_TRACEABILITY.md) for the submission status.

## 2026-12-12 • Stage 1 (historical record, superseded by the data preparation update)

Reviewed all eight pages of the available Phase 1 review and three pages of the Phase 2 brief using pypdf text extraction and Poppler page renders. The supplied review matches the original title but the requested filename Plant_Disease_Literature_Review_revised (3).pdf is absent. See the later entry for the replacement nine-page revised review.

| Original file | SHA-256 |
|---|---|
| Plant_Disease_Literature_Review (3) (1).pdf | 0BAAF0238B4672B8F5BD1CED3085A20B0B41E444831F2F866F8F4C8D66D0D723 |
| ST_Project_Phase2_Brief (1).pdf | BDFE5436B8B15BE27625D86F455D7119A7DF79B737AA4FA5E10A414A1297A07A |

The workspace initially contained only references. Git 2.54.0.windows.1 was available. The launcher listed Python 3.14.5 and system torch 2.12.0+cpu returned false for CUDA. NVIDIA reported driver 610.91, a 4 GiB RTX 3050 Laptop GPU and driver CUDA 13.3. Selected a separate Python 3.11 environment with CUDA 12.6 wheels. No system Python changes.

Created local main, ignore rules, configuration profiles, utility modules, smoke tests and the assessment matrix. No commits, remote, team attribution or external publication. The scratch schedule and validation tie breaks are proposed design decisions. Dataset counts remain provisional.

### Setup command record

PowerShell from the project root. The initial sandbox package lookup failed. A project-local uv bootstrap with network access succeeded. The dependency resolution and GPU wheel download ran separately. Use the simpler README instructions to recreate the environment.

```powershell
py -0p
python --version
git --version
nvidia-smi
python -m pip list
python -c "import torch; print(torch.__version__,torch.cuda.is_available())"
Get-FileHash references/*
git init -b main
python -m pip install --target tmp/tools uv --disable-pip-version-check
$env:UV_PYTHON_INSTALL_DIR="$PWD\.python"
$env:UV_CACHE_DIR="$PWD\tmp\uv-cache"
$env:UV_HTTP_TIMEOUT="600"
$uv=".\tmp\tools\bin\uv.exe"
& $uv venv --python 3.11 --seed .venv
& $uv pip install --python .venv/Scripts/python.exe --no-deps torch==2.12.1 torchvision==0.27.1 --index-url https://download.pytorch.org/whl/cu126
& $uv pip compile requirements.txt --python .venv/Scripts/python.exe --no-emit-package torch --no-emit-package torchvision --output-file tmp/dependencies.txt --quiet
& $uv pip install --target tmp/packages --no-deps -r tmp/dependencies.txt
& $uv pip install --offline --python .venv/Scripts/python.exe --no-deps -r tmp/dependencies.txt
```

## December 12, 2026 · Data preparation complete

The nine-page [revised Phase 1 review](../references/Plant_Disease_Literature_Review_revised%20%283%29.pdf) is authoritative and already incorporates instructor feedback. Reviewed text and page renders. Its SHA-256 is 6D20D6C49C7D6BA5546E5BE3E26EB5979CD9A55D6F1D23C6B754CA4F64A8F0B6. It supersedes the historical source above. Preserve the current PDF. Phase 2 uses Kaggle and the authorized potato subset. The source and model differences are documented in the project specification.

The workspace contained no dataset. Kaggle downloaded successfully after enabling network access for the public ZIP. No credentials were required. The archive remains local. The [data card](DATA_CARD.md) details the two identical trees, 2,152 usable rows, and the 75 visually supported grouping edges. The repeated audit reproduced the same candidate queue SHA-256. The hash sensitivity diagnostic was executed separately and added to the audit script. A plotting palette error was corrected before sealing. Relative deficits distribute larger groups across partitions. The seed-42 assignment reproduced exactly before sealing.

All 1,506 training and 323 validation file digests passed verification after sealing. No test images were loaded afterward. All three training loaders returned finite RGB tensors at batch 16. The second notebook also exercised batch 8. No backpropagation or training occurred. The [environment report](../outputs/metrics/environment.json) records the actual CUDA check, versions and weight lookups. All 25 tests passed. Both notebooks executed using local Jupyter after the sandbox blocked the loopback connection. Verified saved execution counts and outputs for six audit and five preprocessing code cells.

### Commands used for this stage

Run from the repository root. The acquisition and preparation lines document the initial build only. For a checkout with v1 already present, follow the README restore instructions.

```powershell
git status --short
Get-ChildItem data/raw -Force
.venv/Scripts/python.exe -m pip check
$env:MPLCONFIGDIR="$PWD/tmp/mpl"
$env:MLFLOW_DISABLE_AGENT_HINT='1'
.venv/Scripts/python.exe -m scripts.check_environment | Tee-Object -FilePath outputs/metrics/environment.json
curl.exe -fLsS --retry 2 https://www.kaggle.com/api/v1/datasets/download/emmarex/plantdisease -o data/raw/plantdisease.zip
Get-FileHash data/raw/plantdisease.zip
.venv/Scripts/python.exe -m scripts.audit_data
# Review images and record decisions before proceeding
Get-FileHash data/manifests/review_queue.csv
.venv/Scripts/python.exe -m scripts.prepare_split
.venv/Scripts/python.exe -m scripts.check_data
.venv/Scripts/jupyter-nbconvert.exe --to notebook --execute --inplace --ExecutePreprocessor.timeout=180 notebooks/01_data_audit.ipynb notebooks/02_preprocessing.ipynb
.venv/Scripts/python.exe -m pytest -q
git ls-files --others --exclude-standard
git remote -v
```

### Next implementation stage

Start persistent MLflow tracking before the first real experiment. Check pretrained weight downloads, record the current Git revision when available and run the scratch baseline first. Then compare MobileNetV2 and EfficientNetV2-B0 with matched primary manifests and seeds. Use validation macro-F1 for every selection decision. Keep the test lock intact until the documented freeze.

The primary grid has nine runs of at most 15 epochs each, 95 training and 21 validation batches per epoch at batch size 16. This gives up to 12,825 training and 2,835 validation batches before early stopping. Batch eight increases this to 189 and 41 batches per epoch. Measure elapsed time and peak GPU memory during each architecture's first tracked epoch. Wall time and memory fit are unverified. Separate random-split comparisons, weight downloads and evaluation cost extra.

### Actual repository tree

Git-visible paths below. Local ignored items include .python, .venv, tmp, the archive and extracted potato images in data/raw, and 52 review panels in outputs/figures.

```text
plant-disease-mlops/
    .gitattributes
    .gitignore
    README.md
    configs/
        baseline.yaml
        default.yaml
        efficientnetv2.yaml
        mobilenetv2.yaml
        review.json
    data/
        external/
            .gitkeep
        manifests/
            .gitkeep
            candidates.csv
            duplicate_groups.csv
            images.csv
            inventory.csv
            review_queue.csv
            v1/
                lock.json
                test.csv
                train.csv
                validation.csv
        raw/
            .gitkeep
    docs/
        DATA_CARD.md
        DEVELOPMENT_LOG.md
        EXPERIMENT_PLAN.md
        MODEL_CARD.md
        PROJECT_SPEC.md
        REQUIREMENTS_TRACEABILITY.md
    notebooks/
        .gitkeep
        01_data_audit.ipynb
        02_preprocessing.ipynb
    outputs/
        checkpoints/
            .gitkeep
        figures/
            .gitkeep
            borderline.png
            class_distribution.png
            class_grid.png
            duplicate_comparison.png
            rotated_views.png
            split_distribution.png
            training_batch.png
        metrics/
            .gitkeep
            audit.json
            borderline.csv
            class_distribution.csv
            corrupted.csv
            dimensions.csv
            environment.json
            geometry.csv
            group_distribution.csv
            hash_sensitivity.csv
            loader_checks.json
            similarity.csv
            source.json
            split_distribution.csv
        mlflow_evidence/
            .gitkeep
    paper/
        .gitkeep
    pyproject.toml
    references/
        Plant_Disease_Literature_Review_revised (3).pdf
        ST_Project_Phase2_Brief (1).pdf
    requirements-lock.txt
    requirements.txt
    scripts/
        audit_data.py
        check_data.py
        check_environment.py
        prepare_split.py
    src/
        __init__.py
        data/
            __init__.py
            archive.py
            audit.py
            figures.py
            geometry.py
            loaders.py
            split.py
        evaluation/
            .gitkeep
        mlops/
            .gitkeep
        models/
            .gitkeep
        training/
            .gitkeep
        utils/
            __init__.py
            config.py
            paths.py
            runtime.py
        xai/
            .gitkeep
    tests/
        test_data.py
        test_foundation.py
```
