# Post-primary exploratory results on validation only

New Giza University · Ahmed Hamdy 202302093 · Yasin Abdallah 202302084

## First complete matched pair, seed 42

On the same 323 validation images, the ImageNet-initialized EfficientNetV2-B0 reached 100% macro-F1 at epoch 5. Random initialization reached 96.67% at epoch 7. The 3.33 percentage-point gap under eight epochs corresponded to 15 additional errors for the scratch run, all between blight classes. Healthy F1 was 100% in both. Accuracy was 100% versus 95.36%, balanced accuracy 100% versus 96.67%, and training time 255.6 versus 210.5 seconds.

Both arms trained all parameters with AdamW at 0.001, batch 16, training-derived weights, identical augmentation and a fixed budget. Best validation macro-F1 selected the reported epoch. This single pair has no seed dispersion estimate. Longer optimization may help scratch training. Repeatedly inspected validation images, only 23 healthy examples and possible residual acquisition similarities limit generalization. This work does not modify the original test analysis or registry.

[Protocol](SUPPLEMENTARY_EXPERIMENT_PLAN.md) · [Per-seed results](../outputs/supplementary/summary.csv) · [Detailed metrics](../outputs/supplementary/summary.json)

## Staged comparisons at seed 42

The matched staged reference and unit-weight control both achieved 100% validation macro-F1. Removing stochastic augmentation gave 99.18%, while keeping the feature extractor frozen throughout gave 94.87%. Healthy F1 was 100%, 100%, 97.87% and 88.00%, respectively. The head-only control continued at the same reduced learning rate as partial fine-tuning. Early stopping determined actual duration. These are preliminary single-seed comparisons.

## Frozen checkpoints under image degradation

Both representatives correctly classified all 323 clean validation images. We applied eight deterministic image perturbations at three levels each before model preprocessing. At Gaussian blur radius 3 px, EfficientNetV2-B0 macro-F1 fell to 75.06% and MobileNetV2 to 96.05%. Late-blight recall fell to 45.33% and 94.00%, respectively. At a 48 px bottleneck the scores were 81.69% and 96.33% macro-F1. The direction reversed at JPEG quality 10, where EfficientNet reached 89.61% versus MobileNet’s 87.45%. Across 24 equally weighted distorted conditions, mean macro-F1 was 95.42% and 97.68%. These correlated synthetic views cannot establish robustness on farms or justify reselecting the champion.

## Clean confidence

The champion’s mean maximum probability was 98.08%. Ten equal-width top-label bins gave ECE 0.01921, multiclass Brier score 0.00653 and natural-log NLL 0.02137. With no errors, reducing temperature would sharpen every correct prediction. We therefore retained the original probabilities without fitting. A 0.95 cutoff retained 294/323 (91.02%) and rejected 29 correct predictions. Empirical risk remained zero at every nonempty coverage. No agricultural decision threshold was validated.

[Severity heatmap](../outputs/supplementary/figures/heatmap.png) · [Condition metrics](../outputs/supplementary/robustness.csv) · [Reliability](../outputs/supplementary/calibration/champion/67bd7654d37c4878941b9124d907c805/reliability.png)
