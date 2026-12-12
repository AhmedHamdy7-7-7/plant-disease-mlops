# Post-primary exploratory results on validation only

New Giza University · Ahmed Hamdy 202302093 · Yasin Abdallah 202302084

**Paper summary.** On a fixed grouped PlantVillage validation split, ImageNet initialization increased best EfficientNetV2-B0 macro-F1 by 4.82 ± 1.67 percentage points under a matched eight-epoch budget. Partial fine-tuning improved macro-F1 by 5.19 ± 0.25 points over continued head-only training. Weighting produced no observed improvement. Augmentation showed a small, inconsistent advantage. Severe blur exposed a large difference in late-blight sensitivity despite identical clean validation accuracy. All estimates are exploratory. The primary test evaluation and promotion decision remain separate.

## Method and scope

We used 1,506 training and 323 validation images with no overlapping recorded groups. We ran five new conditions per seed (42, 123 and 2026) and reused three verified staged validation references. All models used RGB 224 × 224, ImageNet normalization, AdamW, weight decay 0.0001, batch 16 and CUDA AMP. Training-only weights for early blight, late blight and healthy were 0.71714, 0.71714 and 4.73585. The default augmentation applied a random horizontal flip and ±6% brightness and contrast jitter. We retained the earliest epoch attaining maximum validation macro-F1.

A used all 5,862,547 parameters at learning rate 0.001 for eight epochs. B–D used the primary two-phase schedule with up to five head epochs at 0.001 and ten more at 0.0001. Phase two restored the best checkpoint, reset optimizer and patience, and updated either 4,490,543 parameters or the 3,843 head parameters alone. Each phase stopped after three stale epochs. Details and exact perturbation levels are in the [protocol](SUPPLEMENTARY_EXPERIMENT_PLAN.md).

## Three-seed results

Scores are percentages. Each row contains three runs. The first three numerical columns are best validation macro-F1 by training seed. Remaining columns show means with sample SD where indicated. The staged row is the reused validation comparator for B–D only.

| Condition | 42 | 123 | 2026 | Macro-F1 ± SD | Accuracy ± SD | Balanced accuracy ± SD | Healthy F1 | Seconds ± SD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A · ImageNet | 100 | 100 | 100 | 100 ± 0 | 100 ± 0 | 100 ± 0 | 100 | 226.1 ± 26.5 |
| A · Random | 96.67 | 95.50 | 93.37 | 95.18 ± 1.67 | 96.18 ± 1.17 | 96.44 ± 1.90 | 92.57 | 208.0 ± 2.2 |
| Staged reference | 100 | 100 | 100 | 100 ± 0 | 100 ± 0 | 100 ± 0 | 100 | 98.1 ± 11.4 |
| B · Unit weights | 100 | 100 | 100 | 100 ± 0 | 100 ± 0 | 100 ± 0 | 100 | 112.8 ± 19.6 |
| C · No augmentation | 99.18 | 100 | 99.78 | 99.65 ± 0.42 | 99.79 ± 0.18 | 99.85 ± 0.13 | 99.29 | 89.3 ± 14.7 |
| D · Head only | 94.87 | 94.54 | 95.02 | 94.81 ± 0.25 | 97.52 ± 0 | 96.59 ± 1.87 | 87.81 | 66.6 ± 20.2 |

- **A.** Mean first-epoch macro-F1 was 97.53% with pretraining versus 67.31% from scratch. Mean final-epoch values were 98.50% and 94.24%. Pretraining helped within this short schedule. A longer run or different optimization settings could change the scratch result. Peak scores conceal instability, including an 81.39% fourth epoch for pretrained seed 123.
- **B.** Weighted minus unit-weight macro-F1 was 0.00 ± 0.00 points. Both achieved 100% healthy precision, recall and F1 and 100% mean blight F1. All six best confusion matrices have diagonal counts 150, 150 and 23 with no off-diagonal observations. This ceiling cannot establish equivalence.
- **C.** Augmented minus unaugmented macro-F1 was +0.35 ± 0.42 points. The unaugmented checkpoints made one, zero and one errors. Mean online training minus validation macro-F1 was −0.52 versus −0.24 points. Training included stochastic inputs and evolving weights, which limits interpretation of these gaps.
- **D.** Frozen stage maxima were 94.87%, 94.54% and 95.02%. The first five validation trajectories matched the corresponding head-only controls exactly. Continuing frozen training at reduced learning rate did not improve these maxima. Partial fine-tuning reached 100% for each seed and improved healthy F1 by 12.19 ± 0.77 points on average. The controls matched the phase caps and stopping policy. Actual durations and epoch counts differed.

[Per-seed metrics and losses](../outputs/supplementary/summary.csv) · [Paired effects](../outputs/supplementary/paired.csv) · [Convergence](../outputs/supplementary/figures/convergence.png) · [Confusion matrices](../outputs/supplementary/figures/weighting.png) · [Detailed JSON](../outputs/supplementary/summary.json)

## Frozen checkpoints under image degradation

Both representatives correctly classified all 323 clean validation images. We applied eight deterministic image perturbations at three levels each before model preprocessing. At Gaussian blur radius 3 px, EfficientNetV2-B0 macro-F1 fell to 75.06% and MobileNetV2 to 96.05%. Late-blight recall fell to 45.33% and 94.00%, respectively. At a 48 px bottleneck the scores were 81.69% and 96.33% macro-F1. The direction reversed at JPEG quality 10, where EfficientNet reached 89.61% versus MobileNet’s 87.45%. Across 24 equally weighted distorted conditions, mean macro-F1 was 95.42% and 97.68%. These correlated synthetic views cannot establish robustness on farms or justify reselecting the champion.

## Clean confidence

The champion’s mean maximum probability was 98.08%. Ten equal-width top-label bins gave ECE 0.01921, multiclass Brier score 0.00653 and natural-log NLL 0.02137. With no errors, reducing temperature would sharpen every correct prediction. We therefore retained the original probabilities without fitting. A 0.95 cutoff retained 294/323 (91.02%) and rejected 29 correct predictions. Empirical risk remained zero at every nonempty coverage. No agricultural decision threshold was validated.

[Severity heatmap](../outputs/supplementary/figures/heatmap.png) · [Condition metrics](../outputs/supplementary/robustness.csv) · [Reliability](../outputs/supplementary/calibration/champion/67bd7654d37c4878941b9124d907c805/reliability.png)

At severe blur, balanced accuracy was 81.78% for EfficientNet and 97.78% for MobileNet. The respective prediction flip rates were 25.39% and 3.10%. Mean confidence fell by 19.65 and 7.37 points. Both retained all 23 healthy examples under this condition. See the [severe-level comparison](../outputs/supplementary/figures/severe.png) and the prediction panels in notebook 10.

## Limits and provenance

Three seeds describe training variability on the same images. They do not represent independent datasets. One healthy error changes recall by 4.35 points. Repeated selection on this validation set creates optimism. Residual related leaves and shared acquisition cues may remain despite grouping. There is no significance claim. Generalization requires separate field data.

The [run index](../outputs/supplementary/evidence/index.csv) links every new run to its source and Git state. The [training table](../outputs/supplementary/summary.csv) identifies the reused staged references. The ImageNet full-training run records the staged ID for context. Its actual matched comparison is the corresponding random run. No supplementary model was promoted.
