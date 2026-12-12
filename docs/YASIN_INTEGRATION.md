## Yasin's integration guide

**New Giza University · Selected Topics · Phase 2**  
Ahmed Hamdy — 202302093 · Yasin Abdallah — 202302084  
Submission deadline — December 12, 2026 at 11:59 PM Cairo time

Use the GitHub feature branch at the commit specified in HANDOVER.md. Work on your own branch. Keep the shared primary files, rankings, checkpoint and predictions unchanged. Notebook numbers 03, 04 and 06 are reserved for training and final evaluation. Choose other names for your analysis, Grad-CAM and field work. Include both students and IDs on every academic notebook and the updated paper.

### Offline verification

Extract the ZIP **into the repository root** so that yasin_handover/champion/champion.pt exists. Verify the ZIP SHA-256 from Ahmed's message before extraction. The original archive and a Python environment are the only other requirements. No training, tracking server or ImageNet download is needed.

For a fresh Windows CPU environment use Python 3.11. These commands target a new checkout, keeping any existing project environment intact.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.12.1 torchvision==0.27.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path data/raw/plantdisease.zip)) {
    curl.exe -fLsS --retry 2 https://www.kaggle.com/api/v1/datasets/download/emmarex/plantdisease -o data/raw/plantdisease.zip
}
.\.venv\Scripts\python.exe -m src.data.archive
.\.venv\Scripts\python.exe -m scripts.verify_handover
```

The archive command compares SHA-256 against outputs/metrics/source.json and restores just the verified tree. If the source has changed, obtain Ahmed's exact archive privately where permitted. Never regenerate the split. The verification command checks package hashes and CPU predictions on the first two paths in lexical order per true class from the completed evaluation. Verification uses stored IDs and a numerical tolerance. Do not use these cases to tune the model.

The verifier requires identical predicted labels and a maximum absolute probability difference of 0.0001 across devices. CUDA convolutions allowed TF32 during evaluation. This affects numerical agreement with CPU inference. The champion has one test error, a late-blight image classified as healthy. Use that real case and state that no other error categories are available for this checkpoint.

### Model and explanations

```python
from pathlib import Path
import json
from src.models import load_checkpoint
from src.data.loaders import preprocessing, LeafImages
from src.data.split import read_partition

package = Path("yasin_handover")
meta = json.loads((package / "champion/metadata.json").read_text())
model = load_checkpoint(package / "champion/champion.pt", "cpu")
target_layer = model.get_submodule(meta["target_layer"])
transform = preprocessing(meta["profile"], train=False)
rows = read_partition("test", package / "manifests", final_evaluation=True)
dataset = LeafImages(rows, meta["profile"])
```

The eager model returns three raw logits. Use the recorded layer for Grad-CAM with the model in eval mode and gradients enabled. Capture the selected convolution's output and its tensor gradient for the predicted logit. Use the same RGB orientation and full-frame resize as the evaluation loader. Keep the original model intact when randomizing weights. Inspect correct and incorrect examples, report empty strata explicitly, and distinguish plausible visual evidence from proof of diagnosis. Record stability, symptoms, backgrounds and limitations. Avoid developing new selection rules using held-out images.

### Tables and identity

Within the package, use results/methodology_results.json, results/validation_ranking.csv, results/model_comparison.csv, results/per_seed.csv and results/classification_reports.json. The latter is keyed by primary run ID. Figures and training_histories are grouped by protocol or profile and seed. MLflow metadata and screenshots are in mlflow_evidence. Local artifact URIs and original checkpoint locations in records are provenance only. Load the supplied champion directly.

Filter results/test_predictions.csv by the metadata run_id for the champion. Each (run_id, sample_id) is unique. sample_id is the source file SHA-256, path is relative to data/raw. Match to manifests/test.csv by sha256. Indices 0, 1 and 2 are early blight, late blight and healthy. prob_0, prob_1 and prob_2 follow that order. confidence is the maximum softmax probability. true_index, predicted_index, true_label, predicted_label and correct describe the decision. Use the primary run ID to join tables, keeping the MLflow evaluation ID distinct.

The three seed scores share a single split. Treat small class support, unverified specimens, potential acquisition artifacts and changes in validation composition as limitations. Separate external results completely. Use verified provenance, label-compatible field data and cross-source overlap checks. If unavailable, state that field generalization is unresolved.

Use the authoritative revised Phase 1 paper, which already incorporates feedback. Follow docs/REQUIREMENTS_TRACEABILITY.md and the brief for the updated PDF, IEEE references, instructor discussion and Moodle requirements.
