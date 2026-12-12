# Experiment protocol and execution record

**New Giza University · Selected Topics · Phase 2**  
Ahmed Hamdy (202302093) · Yasin Abdallah (202302084)  
Submission deadline — December 12, 2026 at 11:59 PM Cairo time

Follow the Phase 2 brief, §§3–4. The training settings were fixed after the GPU check. Selection uses validation data exclusively.

## A. Audit completed

The [data card](DATA_CARD.md) records the actual archive, image verification, UUID and metadata review, hash sensitivity, SIFT geometry and visual decisions. Exact bytes, decoded pixel matches, genuine IDs where present and accepted similarity edges form connected components. No corrupted files or unresolved conflicting components were found. Treat visual links as split constraints. Do not claim human verification or complete physical-leaf separation.

## B. Split sealed

Version v1 uses seed 42 and targets 70/15/15. Process components within each class by decreasing size with seeded tie breaks. Allocate multi-image components to the largest remaining deficit relative to target share, distributing them across partitions. Fill singletons by largest absolute deficit, reserving groups for class coverage. Repeated allocation produced identical rows. See [achieved counts](../outputs/metrics/split_distribution.csv), [group counts](../outputs/metrics/group_distribution.csv) and [assertions](../outputs/metrics/audit.json).

The read-only manifests include paths, class indices, component keys and hashes. Verify checksums on every loader construction. The development pipeline may read only train and validation. All primary architectures and seeds share v1. The test loader is gated for the single frozen evaluation. No test-based tuning, example selection or training.

### Development-only comparison

Use the same pooled train + validation rows. Compare the primary grouped allocation to a stratified image-level random split (seed 42, matching validation size). Class-specific random splits use the same split seed 42, preserve the exact original counts, and operate only on the pooled development manifests. The primary grouped fits are reused as controls. In this explicitly isolated diagnostic, grouping is ignored to measure the conventional protocol's overlap. Report crossed groups, hashes and class mix. Never contaminate the primary protocol. Hold architecture, hyperparameters, seed list and budgets fixed, recompute train-only quantities in each arm, and report paired validation macro-F1 differences (random minus grouped). Keep diagnostic checkpoints and scores out of tuning, promotion and final testing. If overlaps are absent, say so. Differences include sampling effects.

## C. Preprocess

The implemented loaders convert to RGB and use the same 224 × 224 full-frame geometry. See the [executed checks](../notebooks/02_preprocessing.ipynb). Document fixed normalization for each pretrained weight set and baseline before comparisons. Fit any learned normalization, scaling, imputation, feature selection or resampling exclusively on training rows. SMOTE is not planned. Apply identical stochastic augmentation only to training images after the split. Keep validation, test and external processing deterministic. Compute weighted cross-entropy weights as training count divided by three times each training class count. Reject a missing training class.

## D–E. Baseline and main comparisons

### Executed design

The scratch network has three convolution, normalization, ReLU and pooling blocks, global pooling, dropout 0.3 and a three-way linear layer. The ImageNet classifiers were restored strictly before replacing the final head. Frozen backbones stay in eval mode. For MobileNetV2, fine-tune features.17 and features.18 with the classifier. For EfficientNetV2-B0, fine-tune blocks[-1], conv_head and bn2 with the classifier. Both use fresh AdamW and gradient scaler state at the second stage. The staged tenfold LR reduction was the only schedule. Benchmarking verified parameter changes, finite loss and validation execution at 16. All comparative fits used 16. No hyperparameter search was performed.

The logged epoch loss is the sum of weighted per-image negative log likelihoods divided by the sum of target weights. Accuracy and macro-F1 use unweighted argmax predictions. Validation uses mixed precision with the same CUDA autocast policy across runs. Final inference uses float32 without autocast. Random streams are seeded per fit, with a separate seeded generator for loader order. Backend kernels may introduce variation.

### Prespecified schedule

Train the small scratch CNN first. Use all layers, initial learning rate 0.001 and a 15-epoch ceiling. Compare each ImageNet backbone in the [model card](MODEL_CARD.md) with a new three-class head. Freeze backbone parameters and batch normalization statistics for up to 5 epochs at 0.001. Restore the best head-stage checkpoint and unfreeze the final modules specified above for up to 10 epochs at 0.0001. Document exact layer names and trainable counts before runs. Keep frozen layers in evaluation mode.

Use AdamW, weight decay 0.0001, weighted cross-entropy, batch 16 and automatic CUDA mixed precision when supported. Use seeds 42, 123 and 2026. Record worker seeds, package versions and nondeterminism. On 4 GB, use zero loader workers initially. If memory fails, document it and use a common fallback batch of eight across comparative runs. Guard Windows entry points with `if __name__ == "__main__"` and use top-level worker functions.

Use validation macro-F1 only for tuning, checkpointing and early stopping. Reset patience of three unimproved epochs per stage. Keep the highest scoring epoch across stages, earliest on ties. Keep comparable tuning budgets and log failed trials. Report paired differences against the baseline, including negative differences.

### Freeze and promotion rule

For each architecture rank complete primary configurations by mean best validation macro-F1 across all three seeds. Break exact ties by fewer total parameters then lexical configuration ID. Rank architecture winners the same way. Select the highest and next distinct architecture for champion and challenger, including the baseline if warranted. Within each chosen configuration use the seed checkpoint with highest validation macro-F1, lowest seed on ties. Record the ranking, run IDs and hashes before opening test data. Freeze preprocessing, class map, argmax decision rule, configurations, all nine primary evaluation checkpoints and analysis plan. No test-based changes.

## F. One final evaluation

Run one coordinated evaluation of the frozen primary models, once per checkpoint. Store sample IDs, true and predicted classes, all probabilities, seed, model and manifest identifiers. Build downstream reports from saved predictions. Compute accuracy, balanced accuracy, macro precision, macro recall, macro F1, weighted F1, per-class precision/recall/F1/support and raw and row-normalized confusion matrices. Use macro one-vs-rest multiclass ROC-AUC from probabilities when all classes have positives and negatives. Mark undefined quantities and denominators explicitly. Report mean and sample standard deviation across seeds, individual scores, paired deltas and the specific champion separately. Seed variation excludes uncertainty from split choice.

Plot train/validation curves. Analyze systematic errors and minority recall. Report total and trainable parameters, serialized model bytes, and batch-one latency on fixed hardware with precision, warm-up, synchronization, repeat count and median/p95 reported. Separate preprocessing from inference.

For the frozen champion, evaluate separately on licensed, independently sourced field images only after verifying labels and screening against all source data using identifiers, exact hashes and reviewed perceptual matches. Exclude uncertain overlap. Record exclusions and limitations in the data card. Never adapt on field samples. If unavailable, report the evidence gap.

## Tracking throughout and registry after F

Use scripts/tracking.ps1 as described in the README. From the repository root, use the same local SQLite backend for tracking and registry. Keep the database and served artifacts persistent and private.

```powershell
.\.venv\Scripts\mlflow.exe server --host 127.0.0.1 --port 5000 --workers 1 --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts
```

Point clients at the configured HTTP URI. Before training verify backend persistence after restart, served artifact access and registry support. For every real training attempt log architecture and weights, dataset version and manifest digest, protocol, seed, resolved hyperparameters, Git SHA when available and dirty state, environment and device, start/end and duration, train/validation epoch metrics, curves, checkpoints and a loadable model with preprocessing and signature. Preserve failure status and diagnostics. Link final evaluation runs to frozen training IDs and record actual test metrics, predictions, matrices and error artifacts.

Register the preselected two versions of PotatoDiseaseClassifier. Set aliases champion and challenger from the signed-off validation ranking. Resolve `models:/PotatoDiseaseClassifier@champion` for XAI, verify version and artifact identity and reproduce saved predictions on a fixed validation example. Export the run table and capture genuine run and registry screenshots in outputs/mlflow_evidence. Verify alias resolution after server restart.

## G. Grad-CAM · assigned to Yasin

Use native PyTorch hooks on the champion's last spatial convolution. In evaluation mode retain gradients of the predicted logit, spatially average gradients per channel, weight activations, apply ReLU and resize to input coordinates. Record layer, target, interpolation and normalization, flag constant maps. Select correct and incorrect cases deterministically by true class and stable sample ID from saved predictions. Report empty strata. Show original, heatmap and overlay with both labels and class probabilities.

Report class means and dispersion by correctness with support, accounting for alignment and scale. Review lesions, veins, edges, borders, text and background against domain knowledge. Optionally compare area-adjusted activation inside and outside independently validated approximate leaf masks. Randomize a copy's weights progressively from head to backbone and compare maps for the same target with rank correlation. For small translations and flips, invert the transform before comparing maps and record prediction changes. Report insensitive or unstable maps. Coarse localization, correlated cues and mask errors limit interpretation. Grad-CAM cannot establish causal reliance or correctness. No post-test retraining.
