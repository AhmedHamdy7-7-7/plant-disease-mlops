# Phase 2 • final submission checklist

**Hard deadline Saturday 12 December 2026 at 11:59 PM Cairo time.** Target upload 10:30–11:00 PM. One group submission. The brief says late work is not accepted and the repository is graded as it stands at the deadline. The corrected deadline applies to this submission.

Ahmed Hamdy — 202302093 · Yasin Abdallah — 202302084 · New Giza University

Checks marked complete were verified at main `f95d56d`. Repeat the integration checks after later changes. Unchecked items require direct evidence. See [audit](PRE_SUBMISSION_AUDIT.md), [discussion](DISCUSSION_GUIDE.md) and [recovery](BACKUP_RECOVERY.md).

## Integrated submission status

Merge `cafc649` preserves the approved `50fc6c8` history. Ahmed verified the integrated notebook, 89 tests, 292 baseline fingerprints, both registry aliases and the live application. Retrospective MLflow run `ca6a0c7c066149e0a939019e1e0c5e7f` in `potato-xai` records the local analysis and randomization evidence. [Run table](../outputs/submission_evidence/runs.csv) omits the workstation username column and reduces source names to filenames. The six additional protected-scope paths are notebook 07, three XAI figures and two XAI CSVs.

The manuscript reports global Grad-CAM and transformation stability. Their executable code and numerical exports were unavailable at integration, so neither result was independently verified or logged. No independent field evaluation was completed.

The corrected PDF, instructor access check, Moodle upload and receipt are pending. Use the Desktop submission folder. The earlier coordination notes and integration commands below are historical. Do not repeat the merge or retrospective import.

## Immediate coordination

- [ ] Ahmed confirm that the **private** [GitHub repository](https://github.com/AhmedHamdy7-7-7/plant-disease-mlops) opens for the instructor using the instructor’s own account. A working owner link or pending invitation is insufficient.
- [ ] Agree who will submit once on Moodle, who will verify the receipt, and a final integration cutoff. Do not wait for 23:59.
- [ ] Keep instructor confirmation of the three-class potato scope available. The original proposal covered 38 classes.
- [ ] Yasin commit his actual work from his own GitHub account with the correct author email. Preserve attribution through integration. Check the final commit page and history, not just the PR opener.
- [ ] Ahmed confirm Yasin has the champion run ID, frozen mapping and saved error record. Keep the original isolated handover intact.

## Ahmed’s verified work

- [x] Merged application, model code, environment requirements, README and startup guide present on main.
- [x] Audit, reviewed relationships, sealed manifests, training-only transforms, three model families and frozen ranking present.
- [x] Nine primary, nine conventional comparisons and fifteen supplementary fits finished. Nine cached primary result sets match their metrics.
- [x] Seven notebooks with saved outputs, no saved errors and both IDs. Check `notebooks/01_data_audit.ipynb`, `02_preprocessing.ipynb`, `03_baseline_cnn.ipynb`, `04_transfer_learning.ipynb`, `06_final_evaluation.ipynb`, `09_ablation_studies.ipynb` and `10_robustness_and_calibration.ipynb`.
- [x] Current aliases and exported MLflow evidence verified. One failed benchmark is recorded honestly. The full test suite passed with live checks.
- [x] Validated CPU checkpoint demonstration, paired Grad-CAM, all three classes and a reproducible blur flip. Keep `discussion_local_20261212/demo/` private.

## Yasin’s handoff and joint review

- [ ] Executed XAI notebook with outputs, clear figure paths, both names and IDs, exact champion identity (EfficientNetV2-B0, seed 42, version 1, run `66408a1fd1544946a21867f95bb9ed46`), preprocessing and target layer. If portable, document identity with its digest.
- [ ] Global view on champion test examples with sampling, class support, aggregation and normalization explained. Include local correct examples and the actual single late-blight → healthy error. Match the frozen row, truth, prediction and class score. Do not retune, change predictions or repeat model selection.
- [ ] Qualitative error analysis, domain plausibility, edge/background/marker checks, possible shortcuts, one substantive sanity check with a measured outcome and limitations. An opacity change alone cannot test faithfulness.
- [ ] External evaluation promised in Phase 1. Inspect independent provenance, usage rights, counts, label mapping, overlap exclusions and failures. If incomplete, explicitly report the omission. Keep external, synthetic validation and controlled test findings distinct.
- [ ] Check each new notebook’s execution counts, saved outputs, figure references, portable paths and absence of tracebacks. Open in a notebook viewer. Do not rerun frozen experiments for presentation.
- [ ] Confirm Yasin’s files are incorporated into the intended graded branch after author review and team approval. Check for changed manifests, checkpoints, selection, metrics, identifiers, dependencies and aliases. Resolve any unexpected change before integration.
- [x] Active deadline headers corrected. Historical experiment outputs preserved. Check the final PDF scope before upload.

## Final paper acceptance

- [ ] Open the final exported PDF. Check title, university, both names and student IDs, page order, readable figures, captions, equations, cross-references and selectable text. Confirm each Phase 1 feedback item has a documented response.
- [ ] Include the revised literature context, Methodology, Results, Explainability, Limitations, Conclusion and correctly numbered IEEE references. Match citations in both directions. Cite the actual Kaggle copy and distinguish benchmark literature from project results.
- [ ] Confirm 2,152 images with 1,506 / 323 / 323 partitions and healthy supports 106 / 23 / 23. Describe recorded visual groups, unavailable specimen IDs, augmentation, class weighting, selection and one controlled test campaign.
- [ ] Check champion test accuracy 322/323 = 99.69%, champion macro-F1 99.18%, three-seed EfficientNet macro-F1 99.38% ± 0.35 points. Include per-class recall, macro metrics, ROC-AUC, confusion matrix, seed variability and error discussion.
- [ ] Explain 18 shared development groups in random splitting, zero recorded in grouped splitting. Avoid a claim of measured random inflation. Label ablations, robustness and calibration as exploratory validation. No significance, causal lesion localization or field-safety claims.
- [ ] Verify the exact final PDF name and version with Yasin. No final paper was present in `paper/` at this audit. Do not upload the Phase 1 review as the final paper.

## MLflow evidence to provide

- [x] Primary run export `outputs/mlflow_evidence/runs.csv` and supplementary export `outputs/supplementary/evidence/runs.csv`. Keep both accessible. The short index is not the full export.
- [x] Main captures in `outputs/mlflow_evidence/` — `01_primary_runs.png`, `02_compare.png`, `03_champion_run.png`, `04_registry.png`, `05_aliases.png`. Verify the registry shows champion v1 and challenger v2. Mapping in `registry.csv`.
- [x] Supplementary captures in `outputs/supplementary/evidence/` — `ablations.png`, `robustness.png`, `calibration.png`.
- [ ] If additional runs were logged, export them separately without replacing original evidence. Ensure the live UI and displayed alias identities agree.

## Final integration and Moodle

- [ ] Inspect the final GitHub commit, both authors, README links, notebook rendering, final XAI outputs and evidence. Check no private data, checkpoints, archives, databases, access tokens or backup folders are included. Verify the remotely visible revision. A local working copy alone is insufficient.
- [ ] On the original full environment run the commands below. Allow for intended new outputs if the exact snapshot checker reports additional files. Investigate every mismatch before accepting it. Never overwrite the baseline checksum record.
- [ ] Save a fresh timestamped backup after integration. Keep the earlier snapshot. Place an independently verified copy on separate private storage.
- [ ] Moodle submission by the designated member — **repository link, updated paper PDF and MLflow screenshots**. The brief also requires the exported run table. Keep both full CSVs in the repository and include them in the evidence upload where allowed. Confirm working links and acceptable upload formats in Moodle.
- [ ] Reopen the actual submitted PDF and screenshots, check the link with grader access, verify submitted status rather than draft, save the receipt and Cairo timestamp, and share confirmation with both students.
- [ ] Both students rehearse contributions, code navigation, the single classification error and actual XAI sanity-check result. Keep the app, local demo images and saved dashboard evidence available offline.

```powershell
# Start in the repository root
git status -sb
git log -12 --format="%h %an %s"
git rev-parse HEAD
git ls-remote origin refs/heads/main
.\scripts\tracking.ps1 status
$env:CHECK_MLFLOW='1'
$env:OMP_NUM_THREADS='2'
.\.venv\Scripts\python.exe -m pytest -q
# Run the protected-file verification at the end of this checklist.
```

The preparation documents belong in the repository. Private demonstration files and local recovery tools stay on the project machine.

## Historical integration runbook for Yasin’s branch

**Archived procedure.** Use PowerShell from the full project checkout. Stop at any failed check. These instructions grant no merge, experiment or publication approval. Do not schedule another training, test-evaluation or registration run. Keep the same PowerShell session so the reviewed SHA stays pinned.

### 1. Inspect without merging

```powershell
git switch main
if ($LASTEXITCODE -or (git status --porcelain)) { throw 'Start with clean main' }
git fetch origin
if ($LASTEXITCODE) { throw 'Fetch failed' }
git pull --ff-only origin main
if ($LASTEXITCODE) { throw 'Resolve main divergence before review' }
git branch -r
$branch = Read-Host 'Exact Yasin branch name without origin/'
git check-ref-format --branch $branch
if ($LASTEXITCODE -or $branch -eq 'main') { throw 'Invalid branch' }
$base = git rev-parse HEAD
$tip = git rev-parse --verify "refs/remotes/origin/${branch}^{commit}"
if ($LASTEXITCODE -or !$tip) { throw 'Missing remote tip' }
git log --format='%h %an <%ae> %s' "$base..$tip"
git shortlog -sne "$base..$tip"
git diff --stat "$base...$tip"
git diff --name-status "$base...$tip"
git diff --check "$base...$tip"
if ($LASTEXITCODE) { throw 'Review diff issues' }
git diff "$base...$tip" -- data/manifests outputs/results outputs/checkpoints outputs/metrics outputs/figures outputs/supplementary outputs/mlflow_evidence configs
git merge-tree --write-tree $base $tip
if ($LASTEXITCODE) { throw 'Conflicts or unsupported Git. Stop and resolve with Yasin.' }
```

Confirm the SHA on GitHub, inspect the author’s linked profile and review the PR file by file. Check for secrets, local machine paths, archives, raw data, model weights, databases and oversized files. Review notebooks as JSON and in a rendered viewer. Reject unexpected protected changes. A clean merge preview checks text conflicts only. If necessary, Yasin can merge current main into his branch, resolve conflicts himself and push a new tip. Repeat review. Never force-push, squash, rebase or replace his commits with copied files.

### 2. Scientific acceptance before approval

Use the Yasin handoff and final paper checkboxes above. Cross-check the champion ID and class mapping with `outputs/results/selection.json`. Join saved scores to examples by sample ID in `outputs/results/test_predictions.csv`, filtered to the exact champion. Confirm the only error is late blight predicted healthy. Inspect actual global summaries, correct and incorrect examples, layer and target choice, image alignment, domain and shortcut analysis and at least one measured sanity check. Verify independent external data provenance or an explicit limitation. Read the exported paper alongside the original brief, feedback and saved metrics. Record the approved file paths and reviewed SHA. If incomplete, return specific gaps to Yasin.

### 3. Integrate only after explicit approval of that tip

```powershell
git fetch origin
if ($LASTEXITCODE -or (git branch --show-current) -ne 'main' -or (git status --porcelain)) { throw 'Stop for clean main' }
if ((git rev-parse HEAD) -ne $base -or (git rev-parse origin/main) -ne $base -or (git rev-parse "origin/$branch") -ne $tip) { throw 'Tip changed. Repeat review.' }
git merge --no-ff --no-commit $tip
if ($LASTEXITCODE) { throw 'Stop. Inspect conflicts before continuing.' }
git diff --cached --name-status
git diff --cached --check
if ($LASTEXITCODE) { throw 'Review staged changes' }
.\scripts\tracking.ps1 status
if ($LASTEXITCODE) { throw 'Check the original tracking service' }
$env:CHECK_MLFLOW='1'
$env:OMP_NUM_THREADS='2'
.\.venv\Scripts\python.exe -m pytest -q
if ($LASTEXITCODE) { throw 'Tests failed. Do not commit.' }
```

Inspect the combined changes and run the protected-file verification below **before** committing. If abandoning an in-progress merge started with a clean tree, use `git merge --abort` before making any independent edits. If Git reports already up to date, verify ancestry instead of manufacturing a commit.

```powershell
git commit -m "Merge reviewed scientific XAI and final paper from Yasin"
if ($LASTEXITCODE) { throw 'Merge commit failed' }
git merge-base --is-ancestor $tip HEAD
if ($LASTEXITCODE) { throw 'Missing reviewed contribution' }
git merge-base --is-ancestor $base HEAD
if ($LASTEXITCODE) { throw 'Missing original main' }
git log -1 --format='%H %P %s'
```

### 4. Record real XAI evidence on the existing MLflow service

This step applies only after Yasin’s evidence exists, acceptance is complete and tracking writes are authorized. Check for an existing Yasin run first. If one exists, verify its artifacts and use its actual ID for the export. Otherwise log the reviewed analysis **once** as a retrospective evidence import. This does not imply MLflow tracked its original execution. Use an existing dedicated XAI experiment or obtain approval for its creation on the original server. Never reuse a primary training run, change an alias or start an empty database. The example deliberately stops if the dedicated experiment is missing. Only if separately approved, create it once with `mlflow experiments create --experiment-name potato-xai` using the project environment and tracking URI.

```powershell
$env:MLFLOW_TRACKING_URI = 'http://127.0.0.1:5000'
$env:XAI_TIP = $tip
$env:XAI_FILES = Read-Host 'Reviewed repository-relative paths separated by | (executed notebook, global/local figures, sanity results, interpretation)'
@'
import hashlib, os, subprocess
from pathlib import Path
import mlflow
from src.mlops import URI, FREEZE, read
from src.mlops.registry import REGISTERED
mlflow.set_tracking_uri(URI)
mlflow.set_registry_uri(URI)
client = mlflow.MlflowClient(URI)
exp = client.get_experiment_by_name("potato-xai")
if exp is None:
    raise SystemExit("No approved XAI experiment. Stop.")
tip = os.environ["XAI_TIP"]
champion = read(FREEZE)["champion"]
v = client.get_model_version_by_alias(REGISTERED, "champion")
if str(v.version) != "1" or v.tags.get("primary_run_id") != champion:
    raise SystemExit("Champion mismatch")
if client.search_runs([exp.experiment_id], "tags.reviewed_tip = '" + tip + "'"):
    raise SystemExit("Already imported. Review existing run.")
files = {}
root = Path.cwd()
for name in os.environ["XAI_FILES"].split("|"):
    path = Path(name.strip()).resolve()
    rel = path.relative_to(root).as_posix()
    if not path.is_file() or path.suffix.lower() not in {".ipynb",".png",".jpg",".pdf",".csv",".json",".md"}:
        raise SystemExit("Unsupported or missing evidence")
    content = path.read_bytes()
    if not content or content.replace(b"\r\n", b"\n") != subprocess.check_output(
            ["git","show",tip+":"+rel]).replace(b"\r\n", b"\n"):
        raise SystemExit("Evidence differs from reviewed commit: "+rel)
    files[rel] = hashlib.sha256(content).hexdigest()
if not any(k.endswith(".ipynb") for k in files) or len(files) < 4:
    raise SystemExit("Review the complete evidence set first")
with mlflow.start_run(experiment_id=exp.experiment_id, run_name="Reviewed champion XAI evidence",
                      tags={"reviewed_tip":tip,"provenance":"retrospective artifact import"}) as run:
    mlflow.log_params({"primary_run_id":champion,"registry_version":str(v.version),
                       "selection_sha256":hashlib.sha256(FREEZE.read_bytes()).hexdigest()})
    for rel in files:
        mlflow.log_artifact(rel, artifact_path=(Path("reviewed")/Path(rel).parent).as_posix())
    mlflow.log_dict(files,"evidence_sha256.json")
    print(run.info.run_id)
'@ | .\.venv\Scripts\python.exe -
if ($LASTEXITCODE) { throw 'Evidence import stopped. Inspect MLflow before retrying.' }
```

Inspect the actual notebook and plots in the run’s Artifacts tab. Record the ID, experiment name, actual method and measured outcomes in the paper or evidence notes. Never enter estimated metrics. For an existing differently named experiment, verify its identity directly and use its run ID in the export below.

### 5. Export, review and publish only after approval

Use a new output directory. The original registry export script rewrites historic evidence, so do not use it on this checkout.

```powershell
$env:XAI_RUN = Read-Host 'Verified XAI run ID'
$env:EVIDENCE_DIR = 'outputs/submission_evidence/' + (Get-Date -Format 'yyyyMMdd-HHmmss')
@'
import os, mlflow
from pathlib import Path
from src.mlops import URI, FREEZE, read
mlflow.set_tracking_uri(URI)
client = mlflow.MlflowClient(URI)
run = client.get_run(os.environ["XAI_RUN"].strip())
if run.info.status != "FINISHED" or not client.list_artifacts(run.info.run_id):
    raise SystemExit("Missing completed XAI evidence")
if (run.data.params.get("primary_run_id") or run.data.tags.get("primary_run_id")) != read(FREEZE)["champion"]:
    raise SystemExit("Confirm champion linkage before exporting")
ids = {e.experiment_id:e.name for e in client.search_experiments() if e.name.startswith("potato-")}
ids[run.info.experiment_id] = client.get_experiment(run.info.experiment_id).name
df = mlflow.search_runs(experiment_ids=list(ids), max_results=10000)
if run.info.run_id not in set(df.run_id):
    raise SystemExit("Missing XAI run in export")
df.insert(0,"experiment",df.experiment_id.map(ids))
dest = Path(os.environ["EVIDENCE_DIR"])
dest.mkdir(parents=True, exist_ok=False)
df.to_csv(dest/"runs.csv",index=False)
print(dest, df.groupby(["experiment","status"]).size())
'@ | .\.venv\Scripts\python.exe -
if ($LASTEXITCODE) { throw 'Export failed' }
```

Capture actual XAI run details and artifacts as `xai-run.png` and `xai-artifacts.png` in that directory. Review CSV fields and screenshots for private information. Do not stage sensitive exports. If redaction is needed retain a private original, document omissions and preserve scientific values. Check the paper and prior MLflow screenshots again. After approval, from a clean merged tree apart from the new evidence, run the following.

```powershell
$dir = $env:EVIDENCE_DIR
git add -- "$dir/runs.csv" "$dir/xai-run.png" "$dir/xai-artifacts.png"
if ($LASTEXITCODE) { throw 'Check evidence files' }
git diff --cached --stat
git diff --cached --name-only
# Stop for final human review of the staged files
git commit -m "Archive reviewed XAI tracking evidence and updated run table"
if ($LASTEXITCODE) { throw 'Evidence commit failed' }
.\.venv\Scripts\python.exe -m pytest -q
if ($LASTEXITCODE) { throw 'Do not publish a failing revision' }
git push origin main
if ($LASTEXITCODE) { throw 'Stop and review remote changes. Never force push.' }
git fetch origin
if ($LASTEXITCODE -or (git rev-parse HEAD) -ne (git rev-parse origin/main)) { throw 'Remote revision mismatch' }
git merge-base --is-ancestor $tip origin/main
if ($LASTEXITCODE) { throw 'Missing reviewed commit from Yasin' }
git status -sb
```

If main is protected, use an approved pull request with **Create a merge commit** and repeat remote ancestry verification. Now complete the Moodle and receipt checklist above. Keep backups and private weights out of the submission.

## Protected-file verification

The original `outputs/supplementary/protected.json` remains immutable. Its five notebook hashes cover the old deadline, including original Windows line endings for notebooks 01 and 02. The original byte-for-byte audit command will report a difference on the revised notebooks. Use this read-only check from the original project environment with live tracking instead. It reverses only the header correction in memory and restores those historical line endings. It checks every original entry and reports new paths separately for review.

```powershell
@'
from pathlib import Path
from hashlib import sha256
from src.experiments.audit import snapshot, OUT, read
old = read(OUT / "protected.json")
now = snapshot()
if now["aliases"] != old["aliases"] or now["primary"] != old["primary"]:
    raise SystemExit("STOP: registry or primary records changed")
headers = {"01_data_audit", "02_preprocessing", "03_baseline_cnn",
           "04_transfer_learning", "06_final_evaluation"}
new = b"December 12, 2026 at 11:59 PM Cairo time"
legacy = b"December " + b"13, 2026"
for name, expected in old["sha256"].items():
    if name in {"notebooks/"+n+".ipynb" for n in headers}:
        data = Path(name).read_bytes()
        if data.count(new) != 1:
            raise SystemExit("STOP: unexpected deadline in "+name)
        original = data.replace(new, legacy)
        if Path(name).stem[:2] in ("01","02"):
            original = original.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
        actual = sha256(original).hexdigest()
    else:
        actual = now["sha256"].get(name)
    if actual != expected:
        raise SystemExit("STOP: changed or missing "+name)
print("Verified", len(old["sha256"]), "original entries, including five date-only edits")
print("Additional paths for review", sorted(set(now["sha256"]) - set(old["sha256"])))
'@ | .\.venv\Scripts\python.exe -
if ($LASTEXITCODE) { throw 'Protected evidence verification failed' }
```
