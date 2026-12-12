# Post-primary exploratory experiments on validation only

New Giza University · Ahmed Hamdy 202302093 and Yasin Abdallah 202302084

December 12, 2026. The submission deadline is 23:59 Cairo, with a 22:30–23:00 target. The primary study and CPU handover are closed. The Phase 2 review found the training, audit, evaluation, tracking, registry and repository evidence present. Yasin owns XAI, external evaluation, error analysis and paper integration. Final group submission remains separate.

## Design fixed before supplementary fitting

Keep grouped v1 training (1,506) and validation (323) separate. Check the frozen selection, artifact hashes and registry aliases before and after. No test inference or changes to promotion. Work in seed order 42, 123, 2026, finishing all five conditions for 42 before expansion. Report best validation macro-F1 (first maximum), accuracy, mean recall, per-class scores and timing. Compare matched seeds using signed percentage points, mean and sample SD for at least two seeds. The same 23 healthy validation images recur across seeds.

All arms use EfficientNetV2-B0, RGB 224 square bicubic, ImageNet normalization, batch 16, CUDA AMP, AdamW with weight decay 0.0001. Defaults include horizontal flip p=.5, brightness and contrast jitter ±6%, cross-entropy weighted by training N/(3 n_c). Stage schedule uses up to five head epochs at 0.001 then restores the best head, resets optimizer, scaler and patience and trains up to ten epochs at 0.0001 with the last block, convolution head, final BN and classifier trainable. Stop each phase after three stale epochs.

- A compares new ImageNet and random initialization runs. All layers train for exactly eight epochs at 0.001. The staged model gives context only. This budget tests early learning and may disadvantage scratch optimization.
- B replaces training weights with all ones.
- C removes just the flip and jitter.
- D retains frozen features in phase two with the identical budget and stopping rule. Report stage maxima separately because more epochs alone can help. Primary histories retain stage scores, with only the global winning checkpoint saved.
- B–D compare against the corresponding verified staged primary validation runs. No pooling with primary statistics.

## Frozen inference

Use both representatives on identical ordered validation RGB images. Apply one PIL change before normal model preprocessing. Mild, moderate and severe parameters are specified in [protocol.yaml](../configs/supplementary/protocol.yaml). Brightness and contrast are multipliers, Gaussian blur uses pixel radius, independent Gaussian RGB noise uses 8-bit SD with seed 42 plus manifest index, JPEG uses quality with 4:2:0 subsampling, rotations use positive degrees with bilinear interpolation and gray 128 fill, resolution uses a bilinear square bottleneck. Compare to each model's own clean predictions. Examples use the first validation image of each class.

For the champion compute clean top-label ECE with ten equal bins, summed multiclass Brier score, natural-log NLL, reliability, tie-aware selective risk and fixed illustrative thresholds. Skip temperature estimation if validation is perfectly classified because decreasing temperature can drive NLL toward zero without informative errors. Any future fit would require independent group-held-out scoring. No operational thresholds or field claims.

## Reproduction in the original environment

From the project root in the activated environment, use the existing persistent local tracking server, original ignored checkpoints, official initialization files, CUDA and the verified handover. The commands below describe the original study. Preserve completed runs. Verify the historical snapshot using the linked check before and after independent reproduction.

```powershell
.\scripts\tracking.ps1 status
# Use the deadline-aware verification linked below.
python -m scripts.run_supplementary train --seeds 42
python -m scripts.run_supplementary inference
python -m scripts.run_supplementary train --seeds 123 2026
python -m src.experiments.report
python -m src.experiments.export
$env:CHECK_MLFLOW='1'
python -m pytest -q
# Use the deadline-aware verification linked below.
```

Each successful job saves its own MLflow run ID and checksums. Rerunning verifies the specification, live completion state and files, including ignored local weights. A missing or altered completed file stops resumption. Interrupted jobs without a completion record start a fresh run in a separate directory. The protected snapshot is specific to Ahmed’s checkout. Git and the reading package omit local weights and tracking storage. For offline review, extract the supplementary ZIP with its directory structure intact and open notebooks 09 and 10. They need only the included outputs, pandas, IPython and a Python Jupyter kernel.

## Reading the exports

Under `outputs/supplementary/`, `summary.csv` contains training comparisons including flagged reused validation references. `aggregate.csv` summarizes each arm separately. `paired.csv` and `contrasts.csv` use left minus right in percentage points. `confusion.csv` uses actual classes as rows. Original perfect staged confusion matrices follow uniquely from the recorded perfect validation accuracy and known class counts. `stages.csv` records phase maxima. Training loss and the training minus validation macro-F1 gap in the summary refer to the selected epoch. Training metrics reflect online batches, potentially augmented. Timing includes validation, checkpoint writes and metric logging, and excludes model setup and final uploads.

`robustness.csv` contains all 50 conditions. Scores and confidence are proportions. Drops are clean minus perturbed, while confidence change is perturbed minus clean. The clean condition has level zero, followed by levels 1–3 within each transformation. Each robustness run contains a gzip CSV of aligned validation predictions with probability columns p0, p1 and p2 in early blight, late blight and healthy order. Both frozen models use float32 evaluation. The 48, 96 and 160 px bottlenecks are upsampled back to the source size before model resizing. Noise uses the same standard normal draws scaled by severity. Calibration consumes the champion’s clean probability file. The MLflow robustness time series use step zero for clean, then ordered triples matching the protocol. Use the stored per-condition table for all levels.

Use [protected-file verification](FINAL_SUBMISSION_CHECKLIST.md#protected-file-verification) on the original research machine. The historical snapshot predates the notebook deadline corrections.
