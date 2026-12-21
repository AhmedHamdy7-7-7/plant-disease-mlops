# PotatoVision · Stage 6.1 validation attribution comparison

## Decision

Retain standard Grad-CAM on features.18.0. Its deletion and insertion AUCs were 0.599 and 0.834, compared with 0.689 and 0.687 for random order. HiResCAM on the same grid improved insertion to 0.839 but had lower flip and brightness stability. LayerCAM at 14×14 improved deletion slightly to 0.594 while reducing insertion to 0.816. Its correlation after parameter randomization was 0.612 versus −0.030 for standard Grad-CAM. Treat these comparisons as descriptive. No claim of statistically significant superiority is warranted.

The 7×7 convolution supplies 49 spatial values per channel before resizing to 224×224. Its effective stride is 32 pixels and receptive fields overlap. Grad-CAM also averages each channel's gradient across space. Upsampling cannot restore discarded detail. The finer grids retain more local texture but have more intervening nonlinear operations before the class score. In particular, standard 28×28 Grad-CAM had worse deletion AUC than random and weak flip stability. A detailed map can be a poor explanation.

## Procedure

Frozen V2 MobileNetV2, epoch 19, seed 42. Validation CSV and archive were checked against the pinned split lock. The 30 SHA-verified images comprise ten per label, 27 existing groups. Sort by ID, then sample per label using pandas random_state 42. All methods explain the fixed original predicted class, including after perturbation and randomization. No test images or test results entered the comparison.

| Native grid | Convolution | Channels |
|---|---|---:|
| 7×7 | features.18.0 | 1280 |
| 14×14 | features.14.conv.0.0 | 576 |
| 28×28 | features.7.conv.0.0 | 192 |

The two expansion convolutions precede stride-two reductions. For activation A and class-logit gradient G, Grad-CAM uses spatial mean G, LayerCAM uses positive G locally, and HiResCAM uses signed G locally. HiResCAM here visualizes positive evidence only. The nonlinear head precludes a general faithfulness guarantee. Grad-CAM++ uses the first-gradient power approximation with channel weights summed over positive gradients times G² / (2G² + sum(A)G³ + signed epsilon). Signed epsilon of magnitude 1e−6 prevents near-zero cancellation on negative denominators. On the initial 28×28 diagnostic the minimum CPU/GPU correlation improved from −0.326 to 0.99996. The full final benchmark uses the signed version. Pilot outputs remain separate.

All maps sum weighted channels, apply ReLU, resize bilinearly with align_corners=False, then min-max normalize per map. Native view uses the native range and nearest-neighbor enlargement. Figures use inferno and 50% alpha on the actual RGB model input after EXIF correction and resize. Colors compare relative relevance within each map. No sharpening was applied.

## Metrics

[Summary](summary.csv) gives means except for median CPU/GPU milliseconds and maximum CPU absolute pixel discrepancy. [Measurements](measurements.csv) contains every image and method. The 196 non-overlapping 16×16 tiles are sorted by mean relevance with seeded tie breaking. Eleven rounded fractions from zero to full coverage use normalized zero (ImageNet channel means). Deletion removes highest-ranked tiles first. Insertion restores those tiles first. Both integrate original target softmax probability by trapezoids over actual area. Lower deletion and higher insertion are preferable. Least-first deletion minus most-first deletion gives the gap. With complementary order and the same baseline, least-first deletion and insertion largely mirror one another. Five shared random orders per image give the baseline.

Flip and brightness columns are Pearson correlations after undoing a horizontal flip or increasing brightness by 15%. Randomized is signed Pearson similarity after resetting the classification head and final convolution on one independent clone with seed 42. Low similarity supports dependence on trained parameters. Signed averages can conceal opposing effects. Constant maps are flagged and undefined correlations excluded. There were no constant original maps. CPU and CUDA timings include preprocessing, forward, gradients, normalization and host transfer, excluding rendering. CUDA was synchronized. Four CPU threads, FP32 and deterministic cuDNN with TF32 disabled were used for the matched benchmark. Timings reflect local load.

## Checks and limitations

The sealed Stage 5 notebook's Grad-CAM produced pixel-identical maps for all 30 CUDA examples and all three target classes on the first example. The benchmark checked exact within-device logits before and after explanation, model states, hooks, gradients and overlays. All 360 CPU/GPU correlations exceeded 0.9995 under matched settings. Separate desktop checks with ordinary runtime settings on one image across four models had a minimum correlation of 0.9833 and V2 default correlation of 0.99995. Numerical identity across devices is not guaranteed. All six checkpoint fingerprints matched. Chrome verified controls in both pages. 89 regression tests passed with one PyTorch buffer warning.

The first seeded image per class is shown in [early](figures/early_blight.png), [late](figures/late_blight.png) and [healthy](figures/healthy.png). The healthy example also had the weakest deletion gap, shown with [additional layers](figures/weak_deletion.png). The [least flip-stable example](figures/flip_sensitive.png) illustrates placement sensitivity. These examples were chosen by predetermined order or recorded diagnostic extremes, without choosing a method by appearance.

Small validation sample, correlated views, one randomization seed and masking artifacts limit interpretation. A mean-filled tile is potentially out of distribution. No ground-truth lesion masks are available. No localization accuracy, independent field validation or causal interpretation follows from these maps. Residual related-image review remains pending.
