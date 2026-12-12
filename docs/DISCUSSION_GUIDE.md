# Discussion guide • PotatoVision AI

**Leakage-Aware Evaluation and Explainability of Transfer-Learning CNNs for Potato Leaf Disease Classification Using PlantVillage**
New Giza University · Ahmed Hamdy 202302093 · Yasin Abdallah 202302084
Audited main `f95d56d` · 12 December 2026 · [Rubric](PRE_SUBMISSION_AUDIT.md) · [Submission](FINAL_SUBMISSION_CHECKLIST.md) · [Recovery](BACKUP_RECOVERY.md)

## The answer to give first

“We tested how well transfer-learning CNNs separate early blight, late blight and healthy potato leaves when visually related images stay together. We selected EfficientNetV2-B0 on validation, then it classified 322 of 323 locked test images correctly. The only mistake was late blight predicted healthy. That result describes controlled PlantVillage imagery. Severe blur exposed a weakness that the headline score hides.”

**Pending at audit.** Yasin’s test-set explanations, qualitative error analysis, sanity-check outcomes, external evaluation and final PDF. Neither a good-looking app overlay nor a synthetic degradation experiment can answer those questions. Replace the pending discussion segment only after reviewing his actual evidence. Each person should be able to defend the whole pipeline.

## System and experimental design

1. **Acquire and reconcile.** Phase 1 proposed approximately 54,305 images in 38 classes. The project records an instructor-approved scope change to three potato classes from the Kaggle mirror. Keep confirmation handy. Two directory trees contained the same 2,152 potato files. Only one was extracted. No invalid decodes or exact byte or oriented pixel duplicates remained within it. Labels follow folder names. There are no documented specimen IDs.
2. **Find relationships before splitting.** SHA-256 finds identical bytes. A second hash covers RGB dimensions and EXIF-oriented pixels. A 64-bit perceptual hash summarizes low-frequency image structure. Hamming distance counts differing bits via XOR and population count. Distance ≤8 flagged 191 of 2,314,476 pairs. In 60 probes, JPEG recompression changed 0–2 bits, a quarter turn changed 22–38. Perceptual hashing alone can miss rotations.
3. **Check geometry and review.** SIFT descriptors represent local shape. FLANN retrieval uses four or more nearest-image votes with distance ratio below 0.86. Pairwise matching uses a stricter 0.75 ratio. A robust partial affine fit estimates translation, rotation and uniform scaling while rejecting inconsistent matches. Require ≥6 inliers within 4 pixels and convex-hull area ≥300 square pixels. This limits matches concentrated on one spot. There were 74 geometric candidates, five overlapping the hash queue. Review of 260 candidates retained 75 edges, including queue row 97. The recorded review was AI-assisted visual inspection with no claimed human sign-off.
4. **Group and allocate.** Union-find links A–B and B–C into one component even when A–C is missed. The 69 pairs, three triples and 2,005 singletons form 2,077 groups. Zero mixed-label conflicts. For each class, seed 42 shuffles ties, places larger groups first using remaining proportional capacity, then fills with singletons. Check row identity, coverage, labels and crossings. Hash and seal CSVs. Recorded groups and exact hashes have zero overlap. Unknown specimen identity prevents a stronger independence claim.

| Target | Class | Total | Train | Validation | Test |
|---|---|---:|---:|---:|---:|
| 0 | Early blight | 1,000 | 700 | 150 | 150 |
| 1 | Late blight | 1,000 | 700 | 150 | 150 |
| 2 | Healthy | 152 | 106 | 23 | 23 |
| | Total | 2,152 | 1,506 | 323 | 323 |

5. **Transform and fit.** Orient and convert RGB. Resize the entire leaf to 224 × 224 with antialiasing, bicubic for EfficientNet and bilinear for MobileNet and the baseline. On training batches only, horizontal flip with probability 0.5 and brightness and contrast factors 0.94–1.06. Tensor conversion maps ordinary bytes to [0,1]. Normalize channelwise with fixed ImageNet means (0.485, 0.456, 0.406) and SDs (0.229, 0.224, 0.225). No holdout statistics or augmented copies enter training.
6. **Track, choose and freeze.** Training seeds 42, 123, 2026 vary optimization on the same grouped partition. The earliest best validation macro-F1 wins each run. Rank architectures by mean best validation macro-F1, fewer parameters then profile name. Pick the best seed within each architecture, lowest seed on ties. Save selection and hashes before the final evaluation. The nine primary checkpoints each contributed one cached prediction per locked image in one campaign. Evaluation uses argmax without threshold adjustment. Nine conventional comparison runs never entered promotion.
7. **Expose the frozen pair.** Registry aliases and local SHA-256 verified checkpoints resolve to the same factory, architecture and mapping. The application uses model-specific preprocessing and full-precision forward passes, then softmax. A separate gradient-enabled pass explains a target. Read-only dashboards present saved primary and supplementary evidence separately.

### Models, optimization and cost

| Model | What to draw | Parameters | Trainable in phase two | Median GPU ms |
|---|---|---:|---:|---:|
| LeafCNN | Three 3×3 padded convolutions, 3→16→32→64, each with BN, ReLU, 2×2 max pooling. Global average pooling, flatten, dropout 0.3 and 64→3 linear head | 23,891 | All throughout | 0.39 |
| MobileNetV2 | Inverted residual blocks expand channels, apply depthwise spatial convolution and linearly project to a narrow bottleneck. Shortcuts where shapes allow. Global pooling and replaced final linear layer | 2,227,715 | 889,923 | 5.35 |
| EfficientNetV2-B0 | Fused MBConv in early stages and MBConv with depthwise filtering and squeeze-excitation in later stages. Final convolution, pooling and three logits | 5,862,547 | 4,490,543 | 7.97 |

Latency comes from `outputs/results/latency.csv`, RTX 3050 Laptop, FP32, batch one, 20 warmups and 100 repeats. The Streamlit timer measures a single forward pass, excluding loading, decoding and explanation.

The scratch CNN uses up to 15 epochs at 0.001. The transfer runs load strictly verified ImageNet tensors (`MobileNet_V2_Weights.IMAGENET1K_V2`, `tf_efficientnetv2_b0.in1k`) before replacing the head. First train 3,843 head parameters up to five epochs at 0.001. Restore the best head and reset optimizer, scaler and stage patience. For up to ten more epochs at 0.0001, update the classifier and last two MobileNet feature modules or EfficientNet’s final block, convolution head and final BN. Frozen layers stay in evaluation mode to avoid BN drift. Global best can remain in phase one. Patience is three consecutive non-improving validation epochs per stage. The champion peaked at epoch 7 and stopped at 10.

Batch 16, AdamW, weight decay 0.0001. AdamW uses bias-corrected first and second gradient moments and separately shrinks parameters. A schematic step is θ′ = (1 − ηλ)θ − η m̂/(√v̂ + ε). Smaller phase-two steps limit disruption of pretrained features. CUDA autocast uses reduced precision for suitable operations and gradient scaling reduces underflow. A seed improves repeatability without guaranteeing exact GPU reproducibility.

## Equations worth writing on the board

- **Softmax** pᵢ = exp(zᵢ) / Σⱼ exp(zⱼ). Subtracting the largest logit before exponentiation improves numerical stability. The training loss consumes logits.
- **Weighted cross-entropy** w_c = N/(K n_c). N = 1,506 and K = 3 give [0.71714, 0.71714, 4.73585]. L = −Σᵢ w_{yᵢ} log pᵢ(yᵢ) / Σᵢ w_{yᵢ}. Epoch losses accumulate weighted mass. Weighting affects gradients, not class counts.
- **Confusion matrix** Cᵢⱼ counts true i predicted j. Accuracy = Σᵢ Cᵢᵢ/N. For each class, precision = TP/(TP+FP), recall = TP/(TP+FN), F1 = 2TP/(2TP+FP+FN). Undefined report values use zero.
- **Macro-F1** = Σ_c F1_c/K. Compute each F1 first. Weighted F1 = Σ_c n_c F1_c/N. Balanced accuracy is macro-recall. A single healthy miss costs 1/23 ≈ 4.35 recall points.
- **Macro OvR ROC-AUC** averages class-versus-rest areas from continuous class scores. The curve plots true-positive rate against FP/(FP+TN) as the threshold varies. A high ranking score can coexist with an argmax error. Detection mAP would require a detection task.
- **Dispersion** s = √[Σᵢ(xᵢ−x̄)²/(n−1)]. Here n = 3 training seeds. Paired differences in points are 100 × (left − right) for each seed before averaging. The same images recur across seeds.
- **Calibration** qᵢ = max_c pᵢc. ECE = Σ_b (n_b/N)|accuracy_b − mean(q)_b| over ten equal-width bins. Brier = ΣᵢΣ_c(pᵢc−1[yᵢ=c])²/N. NLL = −Σᵢ log(pᵢ,yᵢ)/N. At threshold t, coverage is the fraction with q ≥ t and selective risk is the fraction wrong among accepted cases. Empty acceptance has undefined risk.
- **Grad-CAM** for target logit z_c and feature map Aᵏ, αᵏ_c = Σᵢⱼ ∂z_c/∂Aᵏᵢⱼ divided by the spatial area. L_c = ReLU(Σₖ αᵏ_c Aᵏ). Bilinearly resize to 224 × 224 and min–max normalize only for nondegenerate maps. Positive evidence depends on layer and target. Normalized colors cannot compare absolute evidence between models.

## Results to defend

### Primary grouped study

| Architecture | Validation selection mean F1 | Test accuracy % ± SD | Test macro-F1 % ± SD | Balanced accuracy % | Mean OvR AUC |
|---|---:|---:|---:|---:|---:|
| LeafCNN | 97.34% | 96.28 ± 1.88 | 95.57 ± 0.99 | 96.52 | 0.997950 |
| MobileNetV2 | 99.93% | 98.76 ± 0.31 | 97.94 ± 0.68 | 98.70 | 0.999881 |
| EfficientNetV2-B0 | 100.00% | 99.69 ± 0.00 | 99.38 ± 0.35 | 99.78 | 0.999996 |

| Seed | LeafCNN accuracy / F1 | MobileNet accuracy / F1 | EfficientNet accuracy / F1 |
|---|---:|---:|---:|
| 42 | 97.52 / 96.51 | 98.45 / 97.18 | 99.69 / 99.18 |
| 123 | 94.12 / 94.53 | 99.07 / 98.16 | 99.69 / 99.18 |
| 2026 | 97.21 / 95.67 | 98.76 / 98.48 | 99.69 / 99.78 |

Percentages above come from `outputs/results/test_per_seed.csv` and `seed_summary.csv`. The selected champion’s F1 is **99.18%**, whereas the architecture mean is **99.38%**. The seed-2026 test score cannot be used to reselect. The champion matrix in early, late, healthy order has rows [150,0,0], [0,149,1], [0,0,23]. Thus healthy precision is 23/24 = 95.83%, healthy recall 23/23, late recall 149/150. The challenger has rows [150,0,0], [1,147,2], [0,0,23]. Avoid explaining why any error occurred until Yasin’s example and controls are reviewed.

**Conventional comparison.** Repartition only the 1,829 development images by class with random state 42 and identical validation supports. Eighteen recorded groups crossed train/validation compared with zero under grouping. Random minus grouped mean best validation macro-F1 shifts were −1.03 points for LeafCNN, −0.75 for MobileNet and −0.07 for EfficientNet. The expected inflation was absent. Different validation identities and a ceiling prevent isolating a causal leakage penalty. This comparison uses no second test campaign.

### Post-primary exploratory validation only

Fifteen further trainings cover five conditions times three seeds. The three matched primary validation references are reused for B–D. The selected test results above remain separate.

| Comparison | Left / right mean best F1 | Paired change ± SD, points | Defensible reading |
|---|---|---|---|
| A · ImageNet versus random, full network | 100 / 95.18% | +4.82 ± 1.67 | All 5,862,547 parameters updated for eight epochs at 0.001. Mean first-epoch F1 97.53 vs 67.31%. A different scratch budget could change the result. |
| B · Weighted versus unit weights | 100 / 100% | 0 ± 0 | Healthy P/R/F1 and both blight F1s were perfect at selected epochs. No measurable gain or proof of equivalence. |
| C · Augmented versus deterministic | 100 / 99.65% | +0.35 ± 0.42 | Unaugmented errors by seed were 1, 0, 1. Mean online train minus validation F1 gaps were −0.52 and −0.24 points. |
| D · Partial versus continued head only | 100 / 94.81% | +5.19 ± 0.25 | Frozen first-phase trajectories matched. Both had a second phase. Healthy F1 rose from 87.81 to 100%. Actual stopping epochs differed. |

**Robustness.** Both frozen representatives scored 100% clean validation F1. On each of 323 images, apply one perturbation at a time before normalization. Each model has one clean and 24 distorted conditions. Means over the 24 distortions were 95.42% and 97.68%. These correlated views are not independent field observations.

| Change | Mild / moderate / severe | EfficientNet severe F1 | MobileNet severe F1 |
|---|---|---:|---:|
| Darker | 0.85 / 0.65 / 0.45 × | 97.28% | 98.51% |
| Brighter | 1.15 / 1.35 / 1.55 × | 97.49% | 96.95% |
| Contrast | 0.8 / 0.5 / 0.25 × | 93.22% | 97.40% |
| Gaussian blur radius | 0.7 / 1.5 / 3 px | 75.06% | 96.05% |
| Gaussian noise SD | 5 / 15 / 30 of 255 | 87.20% | 91.74% |
| JPEG quality | 70 / 35 / 10 | 89.61% | 87.45% |
| Rotation | 5 / 15 / 30 degrees | 94.81% | 98.51% |
| Resolution bottleneck | 160 / 96 / 48 px | 81.69% | 96.33% |

Under severe blur, late-blight recall fell to 45.33% and 94.00%, flip rates were 25.39% and 3.10%, and confidence dropped by 19.65 and 7.37 points. A plausible hypothesis is reliance on fine texture. Image degradation alone cannot identify the learned cue. JPEG quality 10 is a counterexample to universal challenger superiority.

**Confidence.** Clean champion mean confidence 98.08%, ECE 0.01921, Brier 0.00653, NLL 0.02137. Of 323 correctly classified validation images, 303 were in the top bin. At 0.95, coverage was 294/323 = 91.02%. All 29 rejected predictions were correct. Zero empirical risk at every nonempty cutoff supplies no evidence about rejecting errors. Positive temperature T rescales logits by 1/T. With all argmax labels correct, decreasing T can drive NLL toward zero. No temperature was fitted. Future assessment needs unseen groups with enough mistakes and distinct fitting and evaluation data.

## MLOps, application and ownership

MLflow stores run metadata in `mlflow.db` and model and file artifacts in `mlartifacts/`. The 53 active records comprise 9 primary, 9 conventional, 15 supplementary fits, 4 benchmarks including a recorded failed closure, 1 diagnostic, 1 selection, 9 final evaluations, 2 registry, 2 robustness and 1 calibration. A run ID identifies an experiment execution. A registry version identifies a published model. An alias points to a version. The selection freeze precedes testing. Registration follows the campaign.

| Alias | Version | Frozen training run |
|---|---:|---|
| champion | 1 | `66408a1fd1544946a21867f95bb9ed46` |
| challenger | 2 | `97566557a1374ec2bbc3ab74b9f50f1a` |

The provider resolves `models:/PotatoDiseaseClassifier@champion` or `@challenger`, checks metadata, strictly transfers the exported PT2 state into the original eager factory for hooks, and compares probe logits. Fallback requires a checksum-matched checkpoint and correct class order. It never presents random weights. A resource lock isolates concurrent hook use. Inference uses evaluation mode. Grad-CAM separately enables autograd on the input, captures `conv_head` or `features.18.0`, differentiates the class logit, then removes the hook in a finally block. Gradients do not update weights. Upload validation checks extension and content, size, dimensions, single frame and pixel mode.

**Ahmed’s contribution statement.** “I implemented the audit and grouping workflow, loaders, training and frozen evaluation, MLflow tracking and promotion, supplementary comparisons, testing, portable handover and application including its interactive Grad-CAM adapter. I can show the code, commits, saved results and operational checks. Yasin owns the scientific explanation study, external evaluation, error interpretation and final paper.” Distinguish individual work from joint interpretation and accurately disclose tool assistance according to course rules.

## Code to open when challenged

| Instructor asks about | File and symbols | Evidence to place beside it |
|---|---|---|
| Exact and near duplicates | `src/data/audit.py` — inspect_image, candidates, hash_sensitivity, group_images | `outputs/metrics/audit.json`, `configs/review.json` |
| Rotation and translation | `src/data/geometry.py` — local_matches | `outputs/metrics/geometry.csv` |
| Group allocation and test guard | `src/data/split.py` — allocate, check_split, seal, read_partition | `data/manifests/v1/lock.json` |
| Weights and normalization | `src/data/loaders.py` — preprocessing, class_weights, LeafImages | `outputs/metrics/loader_checks.json` |
| Fair split comparison | `src/training/inputs.py` — partitions, loaders | `outputs/results/random_minus_grouped.csv` |
| Heads, freezing, reloading | `src/models/__init__.py` — LeafCNN, build_model, set_stage, counts, load_checkpoint | `configs/default.yaml` and each profile YAML |
| AMP and stopping | `src/training/engine.py` — epoch, Best.update and `src/training/run.py` — fit | `outputs/results/primary/efficientnetv2-42/history.csv` |
| Freeze and one campaign | `src/evaluation/selection.py` — rank, freeze, verify and `src/evaluation/final.py` — cached_predictions, score, evaluate | `outputs/results/selection.json`, `outputs/results/test_per_seed.csv` |
| Registry | `src/mlops/registry.py` — register, load_alias, verify_aliases | `outputs/mlflow_evidence/registry.csv` |
| Ablations | `src/experiments/ablation.py` — intervention, reference, train and `src/experiments/report.py` — differences, aggregate | `outputs/supplementary/paired.csv` |
| Stress and reliability | `src/experiments/inference.py` — perturb, stress and `src/experiments/calibration.py` — aligned, reliability | `outputs/supplementary/robustness.csv`, `outputs/supplementary/calibration/champion/summary.json` |
| Portable deployment | `src/application/model_provider.py` — provide, registry, portable and `src/application/inference.py` — prepare, predict | `outputs/application_evidence/verification.json` |
| UI and class maps | `app.py`, `src/application/workspace.py` — analyze, demonstration and `src/application/explanations.py` — gradcam, panels | `tests/test_application.py` — test_real_gradcam_preserves_model |

Read these functions. Do not invoke fitting, sealing, registration, freeze or evaluation during the discussion.

## 60 examiner questions and model answers

### Scope and data

1. **What is the research question?** How well do transfer models classify potato leaves when known image relationships stay together, and how sensitive are the results to split design and image quality? External validity remains a separate question.
2. **Why did you change Phase 1?** Limited compute motivated a documented three-class potato scope. The review covered 38 classes. Bring the confirmation and state exactly which mirror and subset were used.
3. **What did the literature motivate?** Sections 2.2 and 2.3 motivate a lightweight comparator and fine-tuned EfficientNetV2. Sections 2.6 and 2.7 motivate background-shortcut checks, grouped splitting and independent assessment.
4. **Why avoid direct comparisons with a 38-class paper?** The class space, acquisition, split and preprocessing all change difficulty. Similar percentages do not identify the stronger method.
5. **What is one observation?** One oriented photograph labeled by folder. A photograph is not necessarily a unique leaf, plant or farm.
6. **Why 2,152 rather than twice that?** Two archive trees repeated the same relative paths and SHA-256 content. Counting both would duplicate observations.
7. **What missing data mattered?** There were no unreadable selected images. Missing specimen identifiers limited our ability to group biological subjects.
8. **What does a pixel digest add?** Files can have different metadata yet decode identically. Hashing dimensions and oriented RGB bytes catches identical decoded content.
9. **Why not merge every low pHash distance?** Different leaves can share a controlled silhouette. The candidate queue contained cross-class pairs, and automatic linking could create false components.
10. **Why Hamming rather than Euclidean distance?** A perceptual hash encodes binary comparisons. Hamming counts which bits differ regardless of their position in the integer.
11. **How did you handle rotated copies?** SIFT feature matches supported by a robust geometric transformation supplement the orientation-sensitive hash screen.
12. **What does RANSAC contribute?** It estimates a transform supported by consistent correspondences despite outliers. We also require inlier count and spatial spread.
13. **Why use connected components?** Splitting only pairs can separate the ends of a chain. Transitive grouping keeps every linked image in one partition.
14. **What if a component contains two labels?** Flag it for review or quarantine. The allocator refuses mixed-label groups. No final conflicts were recorded.
15. **Can you guarantee zero leakage?** We verified zero crossings for recorded hashes and groups. Missing specimen IDs and possible undetected relationships limit the guarantee.

### Design and fitting

16. **Why split before augmentation?** Generating related copies before allocation can put variants in different partitions. Our random transforms act on training batches only.
17. **Why not normalize using all images?** It would leak holdout distribution information. The normalization constants come from pretrained specifications.
18. **How do you keep class ratios?** Allocate components within each class, track remaining capacity and seed tie order. Counts are checked against the inventory.
19. **Are the three seeds three splits?** No. They capture optimization variation on the fixed grouped split. The conventional comparison also uses a fixed partition.
20. **Why compare with a random split at all?** Phase 1 asked whether split design changes estimates. We deliberately allow related groups to cross within development only and match class counts.
21. **Did random splitting inflate accuracy?** There was no consistent increase. Mean best validation F1 was slightly lower for all three profiles. The samples changed too, which prevents a clean causal interpretation.
22. **Why a custom baseline?** Its 23,891 parameters and scratch training give a low-cost reference. A separate matched EfficientNet comparison isolates initialization more directly.
23. **Why global average pooling?** It averages each channel’s spatial responses and avoids a large flattened classifier. It also loses explicit spatial detail.
24. **How does a depthwise separable convolution save work?** It filters each channel spatially then mixes channels with a pointwise convolution. A conventional convolution jointly mixes spatial and channel dimensions at each filter position.
25. **What is inverted about MobileNetV2?** The shortcut joins narrow representations around an expanded intermediate representation. The final linear projection avoids a further clipping nonlinearity in the bottleneck.
26. **Why use a fused block?** Early fused convolutions can improve actual hardware throughput despite a different arithmetic cost. We did not isolate this design choice experimentally.
27. **What is squeeze-excitation?** It pools channel descriptors and learns gates to reweight channels. The resulting gates alone cannot establish lesion localization.
28. **Why initialize from ImageNet?** Generic features can accelerate learning from 1,506 training images. The matched eight-epoch experiments support an early advantage here.
29. **How do you verify pretraining?** The factory checks the local official file digest against the weight identifier and restores the complete pretrained state before resetting the output layer.
30. **What does freezing require beyond disabling gradients?** Frozen BN should retain running statistics, and frozen dropout should be inactive. The stage function sets evaluation mode first and selectively enables updates.
31. **Why reset the optimizer between stages?** The parameter set changes. We restore the best head and initialize a fresh optimizer and scaler at the lower learning rate.
32. **Why 3,843 head parameters?** A 1,280-dimensional representation feeds three logits. The linear layer has 1,280 × 3 weights plus three biases.
33. **Why AdamW?** It adapts steps using gradient moments while applying decoupled decay. It was fixed across conditions, so we cannot claim it beat SGD here.
34. **Why weighted loss?** The 106 healthy training examples would otherwise contribute less total loss than either 700-image class. The paired comparison found no gain at the validation ceiling.
35. **What happens if the last epoch deteriorates?** The saved checkpoint retains the earliest highest validation macro-F1. The champion peaked at epoch 7 and ended at 10.
36. **Does mixed precision change the model?** Autocast changes arithmetic precision for supported operations. Scaling protects small gradients. Small numerical differences remain possible, so compare outputs with tolerance.

### Evaluation and interpretation

37. **Why macro-F1 over accuracy for selection?** Each class has equal influence, including healthy. A rare-class precision problem can move macro-F1 much more than accuracy.
38. **What is the healthy recall cost of one miss?** With support 23, one false negative lowers recall by about 4.35 percentage points.
39. **Why is champion healthy recall perfect despite an error?** Every healthy leaf was recognized, but one late-blight leaf was also predicted healthy. That affects healthy precision and late recall.
40. **Why can accuracy have zero SD and F1 vary?** Each EfficientNet seed missed one example. Which class absorbs the error changes class F1, especially at low support.
41. **Why not choose seed 2026 after seeing its F1?** That would use test labels for selection. Validation ties were already resolved by the lowest seed.
42. **Was the test set evaluated nine times?** One frozen campaign covered nine predeclared primary checkpoints, once each. We cached outcomes and used no test feedback to train or select. These are correlated measurements on one holdout.
43. **Is 99.69% an estimate of field accuracy?** It is the observed proportion on 323 controlled images. Field acquisition, disease mixtures and unknown species can shift the distribution.
44. **How can AUC be almost one with a wrong label?** OvR AUC depends on cross-image ranking per class. Argmax compares classes within a single image.
45. **Did the gains reach statistical significance?** No significance claim was tested. Three seeds do not measure variation across independently sampled farms or datasets.
46. **Why are some training scores lower than validation?** Online training averages predictions from changing weights and augmented batches. Validation uses a fixed end-of-epoch model and deterministic inputs.
47. **How did you separate extra epochs from fine-tuning?** Both policies restored the best head and used a lower-rate second phase with matched caps. The control continued updating only the head. Early stopping led to different realized lengths.
48. **Was the scratch comparison fair?** Both arms trained the full EfficientNet from epoch one with matched settings. That answers a fixed-budget question. Optimal scratch hyperparameters remain unknown.
49. **Why did MobileNet resist blur better?** The observed late-blight recall difference is real on these perturbations. Determining whether texture, background or other cues caused it needs controlled interventions.
50. **What does ECE 0.01921 mean?** Average occupancy-weighted absolute confidence versus accuracy gap was about 1.92 points. All clean validation predictions were correct, so this mainly reflects underconfidence on a selected split.
51. **Why no temperature scaling or safety cutoff?** No clean errors were available to validate correction or error rejection. A stricter cutoff only discarded correct validation predictions.

### Tracking, software and XAI

52. **Why do 53 MLflow records coexist with 33 trainings?** Benchmark, diagnostic, freeze, evaluation, registration and analysis runs also have records. The one failed benchmark logged an encoding problem on closure.
53. **What proves the registry points to the right model?** The alias version, source primary ID, mapping, preprocessing, weight digest metadata and live output parity checks agree with the frozen records.
54. **What happens when MLflow is down?** Automatic mode tries verified local weights and discloses the fallback. Registry-only mode reports failure. Local checkpoint mode skips the server.
55. **What stops random predictions when weights are missing?** File digest, profile, run, class order, strict state loading and parameter-count checks are required. If resolution fails, inference stops.
56. **Why restore a PT2 model into an eager model?** The exported graph lacks the convenient original convolution modules for hooks. We strictly load the graph state into the project factory and compare logits.
57. **How can you get gradients with frozen parameters?** Enable input gradients in an autograd context and request the derivative of the target logit with respect to intermediate features. No optimizer step occurs.
58. **Does changing opacity change the explanation?** It changes visualization blending. A target-class change recomputes gradients. Neither changes the classifier weights.
59. **What makes the research XAI credible?** Yasin must show the global pattern, local correct and wrong test cases, domain plausibility, shortcut inspection and a measured sanity check. An example design is progressive parameter randomization on a disposable copy with map-similarity comparisons. This is a suggested check only, with no claimed outcome.
60. **What would you improve first?** Obtain independently labeled field images with source and group metadata, lock evaluation before inspection, and examine errors by condition and acquisition source. Until that evidence exists, limit claims to the measured domain.

## Ten-minute presentation script

Speak at a measured pace. Use the remaining seconds in each minute to point at the specified evidence. These are speaking notes for the two presenters. Rehearse a handoff for the pending segment.

### 0:00–1:00 • Ahmed • Project question

“Good evening. We are Ahmed Hamdy and Yasin Abdallah from New Giza University. Our question is how much confidence to place in a high plant disease benchmark score. Controlled leaf images can share backgrounds, near-duplicate views and acquisition conditions. A classifier can exploit those patterns. We therefore compare a small network and two transfer models under a grouped evaluation, and look at how they respond when quality changes. Our revised review discussed the full PlantVillage collection. This implementation uses the approved potato subset. Our labels are early blight, late blight and healthy. We make no claim to identify other crops or conditions.”

Show the paper title and the dataset panel.

### 1:00–2:00 • Ahmed • Dataset evidence

“The downloaded archive repeated the same potato files in two folder trees. We reconciled them and used one copy. All 2,152 selected files decoded successfully. There were 1,000 images for each disease and only 152 healthy images. There were no documented specimen IDs. Two different photographs might therefore show the same biological leaf. A file checksum can identify an exact repeat but cannot establish independence between different views. We combined byte hashes, oriented pixel hashes, perceptual similarity and local geometric evidence to identify relationships worth grouping.”

Point at the two source trees in `outputs/metrics/source.json` and class supports in `outputs/metrics/split_distribution.csv`.

### 2:00–3:00 • Ahmed • Split design

“We screened all image pairs by perceptual hash. Rotation can defeat that test, so we also compared local SIFT descriptors and verified the geometric agreement of landmarks. We reviewed 260 candidate pairs and linked 75. We used connected components because two related images can share a third image even when they do not match directly. That gave 72 multi-image groups. We kept each component intact, stratified by class and fixed split seed 42. Our final counts are 1,506 for training, 323 for validation and 323 for testing. No recorded groups crossed the partition boundaries.”

Show the audit checks. Emphasize that related views can still escape detection.

### 3:00–4:00 • Ahmed • Model construction

“Our baseline has three convolution blocks and roughly 24 thousand parameters. It gives us a simple reference. MobileNetV2 uses efficient depthwise filtering and inverted residuals. EfficientNetV2-B0 combines early fused operations with later mobile bottlenecks. We replaced the original classification heads with three outputs. Every input covers the full resized image at 224 pixels square. The fixed normalization comes from the original model specifications. Only training uses random horizontal flips and mild brightness and contrast variation. We derive the class weights from training counts. This gives the minority healthy class more influence per example.”

Show `build_model`, `set_stage` and the three parameter counts.

### 4:00–5:00 • Ahmed • Optimization and tracking

“First we trained only the 3,843 classifier parameters. We then restored the best head and partially unfroze the network at one tenth of the original learning rate. This allows high-level representations to adjust while early layers stay fixed. We used AdamW, batch size 16 and CUDA mixed precision. The stage stops after three stale epochs, and the best checkpoint remains available. We repeated training with three seeds. MLflow records the configuration, split digest, Git state, metrics, history and artifacts. I can connect any published score to its training run and checkpoint.”

Show `outputs/mlflow_evidence/02_compare.png` and `03_champion_run.png`.

### 5:00–6:00 • Ahmed • Selection and results

“We chose on mean best validation macro-F1 across seeds. Each class contributes equally. EfficientNet ranked first, and seed 42 won the within-model tie. MobileNet seed 123 became challenger. We froze the choices before the final evaluation. Mean test macro-F1 was 95.57% for the baseline, 97.94% for MobileNet and 99.38% for EfficientNet. Our selected champion correctly classified 322 out of 323, or 99.69% accuracy. Its own macro-F1 was 99.18%. One late-blight example was labeled healthy. Healthy recall remained perfect but healthy precision fell to 23 out of 24.”

Show the matrix, then registry aliases. Pause on the single error.

### 6:00–7:00 • Ahmed • Negative findings and controls

“The conventional development split shared 18 groups across training and validation. It did not consistently improve the score. We therefore cannot claim that leakage inflated this particular comparison. We also completed exploratory training controls on the fixed development data. Matched ImageNet initialization improved macro-F1 by 4.82 points in eight epochs. Partial fine-tuning improved it by 5.19 points over continuing with a frozen extractor. Weighting gave no observable change, and augmentation gave only a small difference. These are three-seed paired comparisons on repeatedly used validation images, separate from the locked results.”

Show the four contrasts in the supplementary panel.

### 7:00–8:00 • Ahmed • Stress testing

“Both representatives classified every clean validation image correctly. Severe Gaussian blur reduced EfficientNet macro-F1 to 75.06% and MobileNet to 96.05%. Late-blight recall accounted for a striking part of the gap. Under severe compression, the relative advantage reversed. A single model ranking therefore misses an important sensitivity. The clean champion’s mean confidence was 98.08%. With no observed errors, a stricter confidence threshold only discarded correct images. We did not fit temperature or propose a deployment cutoff. These controlled changes measure specific sensitivities. They cannot establish field performance.”

Select blur in Robustness. Show resolution as a second example.

### 8:00–9:00 • Yasin with Ahmed • Scientific XAI and external validation

“The app shows how the chosen class logit influences feature maps at the last convolution. We average those gradients spatially, combine the channels and retain positive evidence. The result is a coarse, target-dependent map. A bright region is not a verified lesion boundary.”

**Before presenting**, replace the remainder with Yasin’s actual findings. Allow 15 seconds for the global summary, 15 for one correct and the single incorrect champion example, 10 for the sanity check including its measured outcome and 10 for the external sample source, size and result. Identify a potential shortcut and uncertainty. If absent, say “We have not verified the research-level explanation or external results and cannot draw that conclusion.” Never present the validation demo as the required test study.

### 9:00–10:00 • Both • Conclusion

“Our strongest finding is that these transfer models achieved high performance on a grouped, controlled potato dataset. We can trace the selected weights from a training run through an immutable selection record to a versioned alias and a local application. The error matrix and blur comparison show why aggregate accuracy alone is insufficient. The small healthy subset, unknown specimen identities and shared acquisition conditions remain limitations. A stronger evaluation needs independent field sources, grouped metadata and enough errors to characterize reliability. We would retain the present system as a research prototype and preserve the original selection while evaluating future versions separately.”

Finish with the contribution split and invite questions.

## Four-minute live demonstration

### Before the room opens

From PowerShell in the original checkout, use two terminals if needed. Open [MLflow](http://127.0.0.1:5000) and [PotatoVision AI](http://127.0.0.1:8501) before starting the timer. Both were running during this audit. Leave responsive services alone.

```powershell
# Start in the repository root
if (Get-NetTCPConnection -LocalPort 5000 -State Listen -ErrorAction SilentlyContinue) {
    .\scripts\tracking.ps1 status
} else {
    if (!(Test-Path .\mlflow.db) -or !(Test-Path .\mlartifacts)) { throw 'Use offline checkpoints instead' }
    .\scripts\tracking.ps1 start
}
```

In the application terminal, if 8501 is already serving the app, skip launching a second instance.

```powershell
# Start in the repository root
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

Set CPU and Local checkpoint. The first load can take several seconds. Open `discussion_local_20261212/demo/` and its `README.md`. The private images are deliberately chosen examples. Predictions may vary slightly with device. Keep the three view-* screenshots open for an offline fallback.

| Time | Action and words to say |
|---|---|
| 0:00–0:35 | Upload `01-early-1.jpg` in Leaf analysis. “This is a validation leaf. The model assigns the highest score to early blight, about 98.02%. It will always choose among these three categories.” Point to source, device and class order. |
| 0:35–1:10 | Scroll to the original, heatmap and overlay. Change opacity. “This changes blending. A new target changes which logit we differentiate.” Select a different class, allow an honest no-map warning, then restore Predicted class. |
| 1:10–1:50 | In Compare models upload `06-compare.jpg`. “Both choose early blight. EfficientNet gives 58.62%, MobileNet 98.76%. We chose this case to show a score gap. Greater confidence cannot prove correctness.” |
| 1:50–2:40 | Upload `04-blur-original.jpg`, then `05-blur-radius3.png`. “Both recognized late blight at 99.91% and 99.68%. After the same blur the champion switches to early blight at 42.18%, while the challenger retains late blight at 78.96%. This is a selected sensitivity example.” Do not blur the PNG again. |
| 2:40–3:15 | Open Robustness → Gaussian blur. “Across all validation cases, severe blur produced macro-F1 of 75.06% versus 96.05%. This comparison keeps image identities fixed.” |
| 3:15–3:45 | Open Research → Primary test → Champion confusion matrix. “This separate frozen campaign yielded one error. We did not select an example for this demo from that holdout.” Open the registry tab or screenshot and point to versions 1 and 2. |
| 3:45–4:00 | “The champion remains fixed. Our visual evidence is class-specific and has limitations. We need independent evidence before field deployment.” |

If a service fails, use the verified local checkpoints or saved screenshots immediately. Describe screenshots as prior captures. Do not initiate any training, registration or fresh test run.
