# PotatoVision AI
**Explainable Potato Leaf Disease Intelligence**

New Giza University · Ahmed Hamdy — 202302093 · Yasin Abdallah — 202302084

This local Streamlit workspace runs the original two frozen classifiers and shows class-specific Grad-CAM explanations. The research and robustness pages read the saved study artifacts. Launching the app does not train, promote or log a model, regenerate partitions or run test evaluation.

## Start on the existing project machine

Use Windows PowerShell from the repository root. The environment already contains the project dependencies. The first command after changing directory installs the small application requirements if needed.

```powershell
# Start in the repository root
.\.venv\Scripts\python.exe -m pip install -r requirements-app.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

Open [http://127.0.0.1:8501](http://127.0.0.1:8501). The server is headless and local by default. Use Ctrl+C in its terminal to stop a foreground launch. If an instance already responds, use that instance. To start another, choose a free port such as 8502.

## Fresh Windows checkout

Use Python 3.11 x64. In a fresh checkout with no virtual environment, a CPU installation can use the following commands. Skip these steps on the working CUDA machine.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.12.1 torchvision==0.27.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-app.txt
.\.venv\Scripts\python.exe -m pip check
```

For the original GPU setup use the [CUDA installation instructions](../README.md#new-windows-x64-checkout) instead, then install `requirements-app.txt`. The application was exercised on Windows with PyTorch 2.12.1+cu126, torchvision 0.27.1+cu126, timm 1.0.32, MLflow 3.18.1, Streamlit 1.68.0 and Altair 6.4.0. CPU is the default on both installations.

Keep the repository structure including `configs/`, `src/`, `outputs/results/selection.json` and its `.sha256` companion. The dashboard also needs the tracked research tables and figures under `outputs/`. Local raw images are optional. Without the private validation files use **Upload image**. No dataset extraction is needed for uploading an image.

## Model sources

**Automatic** tries the existing registry first. If the server or its metadata cannot be verified, a visible message identifies the verified local fallback. **MLflow registry** requires a working alias. **Local checkpoint** avoids the registry completely. Choose the source and device in the sidebar. CPU works without CUDA. The CUDA choice appears only if PyTorch can access a GPU.

| Role | Alias URI | Model | Seed | Original file under `outputs/checkpoints/` |
|---|---|---|---:|---|
| Champion | `models:/PotatoDiseaseClassifier@champion` | EfficientNetV2-B0 | 42 | `66408a1fd1544946a21867f95bb9ed46.pt` |
| Challenger | `models:/PotatoDiseaseClassifier@challenger` | MobileNetV2 | 123 | `97566557a1374ec2bbc3ab74b9f50f1a.pt` |

### Portable use

Transfer the original files privately. They are excluded from Git. For comparison, bring **both** files. The earlier handover includes the champion only. Place them under the paths above or set these variables in the same PowerShell session before launch, adjusting the example directory.

```powershell
$env:POTATOVISION_CHAMPION = "$HOME\PotatoVision\66408a1fd1544946a21867f95bb9ed46.pt"
$env:POTATOVISION_CHALLENGER = "$HOME\PotatoVision\97566557a1374ec2bbc3ab74b9f50f1a.pt"
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

An explicit path overrides the default checkpoint search for that role. Otherwise the app checks the frozen run path, followed by `yasin_handover/<role>/<role>.pt`. It compares the file SHA-256 with the frozen selection, verifies run, architecture, class order and parameter count and strictly restores the state. It never uses a randomly initialized substitute. Only use trusted project artifacts.

### Existing MLflow installation

On the original machine, check the server before startup. If it is already running, leave it in place.

```powershell
$env:MLFLOW_TRACKING_URI = 'http://127.0.0.1:5000'
.\scripts\tracking.ps1 status
```

If it is offline **and the original tracking database and artifacts are present**, run the following from the repository root.

```powershell
if (!(Test-Path .\mlflow.db) -or !(Test-Path .\mlartifacts)) { throw 'Original tracking store missing. Use portable checkpoints.' }
.\scripts\tracking.ps1 start
.\scripts\tracking.ps1 status
```

Do not create an empty tracking store on a portable machine. Use a trusted existing HTTP(S) tracking URI or local checkpoints. The model provider checks alias identity, preprocessing, mapping and original checkpoint metadata. It restores every tensor from the registered PT2 export into the project factory’s native architecture so convolution hooks work. It compares the exported and native logits on a fixed numerical probe. Loaded resources are cached for ten minutes. Restart after changing environment variables or source files.

## Academic demonstration

1. Open **Leaf analysis**. Start with a validation sample if available or upload one clear leaf. Acceptable files are single-frame JPG, JPEG or PNG, up to 10 MiB, 32–8192 pixels per side and at most 16 megapixels. The decoder respects EXIF orientation and composites transparency on white.
2. Show the source, model, device, parameter count, top label and all three softmax scores. The label order is early blight, late blight, healthy. Timing covers one forward pass with GPU synchronization. Cold starts and hardware differences affect timing.
3. In **Visual explanation**, change the target class and opacity. The resized model input, heatmap and overlay share the 224 × 224 grid. EfficientNet uses bicubic resizing and MobileNet uses bilinear resizing with their original normalizations. Grad-CAM averages gradients of the selected class logit over spatial positions, weights the feature channels, keeps positive evidence and upsamples the result. The target modules are `conv_head` and `features.18.0`. Blank or nonfinite maps produce a warning.
4. Open **Compare models**. The same session image goes to both models. Compare their evidence and confidence. Agreement cannot establish correctness. Use **Upload image → Forget uploaded image** to clear a session upload. The app writes no uploaded image to the project.
5. Under **Leaf analysis**, expand the synthetic change demo and run severe blur. Compare the new image prediction with the clean prediction. **Robustness** shows the separately saved study measurements and class recalls. Change the perturbation selector and inspect the severity curve.
6. Open **Research**. Show the saved primary test summary, confusion matrix, three-seed comparisons and training histories. Then show the separate dataset, supplementary validation and MLflow panels. The registry snapshot describes promotion time. Refer to the live prediction card for the current loading source.
7. Finish with **About** and the limitations below.

## Troubleshooting and checks

- **No verified model** — check the role-specific path, selection files and original SHA-256. A renamed valid file works via the environment variable. An altered or wrong-role file is rejected.
- **Registry offline** — select Local checkpoint. To force a fresh attempt after restoring MLflow, select MLflow registry or restart the process.
- **CUDA failure** — switch to CPU. The app requires no GPU for explanations.
- **Missing research panel** — restore the corresponding original CSV, JSON or figure from the project. Static tables are cached for two minutes. The UI reports missing data without synthesizing metrics.
- **Invalid file** — export an 8-bit RGB JPEG or PNG. Animated images, CMYK, damaged files and mismatched extensions are rejected.
- **No positive map** — try the predicted class. Absence of a useful map does not establish absence of disease.
- **Verification on the full project machine** — the complete suite requires private project files. Run the following only when the existing registry is available.

```powershell
$env:CHECK_MLFLOW = '1'
$env:OMP_NUM_THREADS = '2'
.\.venv\Scripts\python.exe -m pytest -q
# Use the deadline-aware verification linked below.
```

## Verification evidence

The [verification record](../outputs/application_evidence/verification.json) covers the first validation row on both models, an intentionally unreachable tracking endpoint for automatic fallback, CPU registry inference and CUDA checkpoint inference. Timing depends on warm-up and the machine. The full project suite passed 89 tests with one PyTorch buffer warning while loading PT2.

Rendered examples include [leaf analysis](../outputs/application_evidence/01_analysis.png), [paired Grad-CAM](../outputs/application_evidence/02_comparison.png), [primary metrics](../outputs/application_evidence/03_primary.png), [dataset](../outputs/application_evidence/04_dataset.png), [supplementary validation](../outputs/application_evidence/05_validation.png), [tracking](../outputs/application_evidence/06_tracking.png), [robustness](../outputs/application_evidence/07_robustness.png), [about](../outputs/application_evidence/08_about.png) and [the CUDA blur demonstration](../outputs/application_evidence/09_cuda_blur.png).

## Scientific limits

This is a three-class academic prototype trained on controlled PlantVillage images. It always selects one supported class, including for unrelated images. Different species, disease types, backgrounds, blur and low resolution can undermine predictions. Benchmark accuracy cannot guarantee performance on farms. Softmax scores do not guarantee correctness. Grad-CAM shows class-specific influence and cannot establish causation or precise lesion localization. Synthetic perturbations cannot replace external field evaluation. Do not use these predictions for treatment decisions.

Use [protected-file verification](FINAL_SUBMISSION_CHECKLIST.md#protected-file-verification) on the original research machine. The historical snapshot predates the notebook deadline corrections.
