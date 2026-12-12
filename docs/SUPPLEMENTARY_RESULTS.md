# Post-primary exploratory results on validation only

New Giza University · Ahmed Hamdy 202302093 · Yasin Abdallah 202302084

## First complete matched pair, seed 42

On the same 323 validation images, the ImageNet-initialized EfficientNetV2-B0 reached 100% macro-F1 at epoch 5. Random initialization reached 96.67% at epoch 7. The 3.33 percentage-point gap under eight epochs corresponded to 15 additional errors for the scratch run, all between blight classes. Healthy F1 was 100% in both. Accuracy was 100% versus 95.36%, balanced accuracy 100% versus 96.67%, and training time 255.6 versus 210.5 seconds.

Both arms trained all parameters with AdamW at 0.001, batch 16, training-derived weights, identical augmentation and a fixed budget. Best validation macro-F1 selected the reported epoch. This single pair has no seed dispersion estimate. Longer optimization may help scratch training. Repeatedly inspected validation images, only 23 healthy examples and possible residual acquisition similarities limit generalization. This work does not modify the original test analysis or registry.

[Protocol](SUPPLEMENTARY_EXPERIMENT_PLAN.md) · [Per-seed results](../outputs/supplementary/summary.csv) · [Detailed metrics](../outputs/supplementary/summary.json)
