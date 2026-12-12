# Leakage-Aware Evaluation and Explainability of Transfer-Learning CNNs for Potato Leaf Disease Classification Using PlantVillage

**Ahmed Hamdy (202302093) · Yasin Abdallah (202302084)**  
New Giza University · Selected Topics · Phase 2

## Abstract

This study evaluates three-class potato leaf disease classification on a specified Kaggle copy of PlantVillage, using a fixed, group-aware data split intended to reduce leakage from related images. The project compared a custom CNN with ImageNet-pretrained MobileNetV2 and EfficientNetV2-B0. EfficientNetV2-B0 was selected as champion and achieved 99.69% accuracy and 0.9918 macro-F1 on the 323-image held-out test set, with one late-blight image misclassified as healthy. Supplementary validation-only experiments across three seeds found benefits from ImageNet initialization and partial fine-tuning, no observed benefit from class weighting, and a small inconsistent augmentation effect. Synthetic degradation tests showed lower EfficientNetV2-B0 late-blight recall than MobileNetV2 under severe Gaussian blur. Grad-CAM analysis visualized correct predictions and the test error. A single-image parameter-randomization check changed the map (Spearman correlation −0.4608), while the original model and checkpoint remained unchanged. These results are limited to controlled PlantVillage images and do not establish field performance.


## Primary held-out test evaluation and explainability

The EfficientNetV2-B0 champion correctly classified 322 of 323 held-out test images (accuracy 99.69%, balanced accuracy 99.78%, macro-F1 0.9918). The confusion matrix, with rows as true classes and columns as predictions in the order early blight, late blight, healthy, was:

| True class | Predicted early blight | Predicted late blight | Predicted healthy |
|---|---:|---:|---:|
| Early blight | 150 | 0 | 0 |
| Late blight | 0 | 149 | 1 |
| Healthy | 0 | 0 | 23 |

The sole error was a late-blight image predicted as healthy with confidence 69.09%. Grad-CAM visualizations were generated for this error and nine correctly classified examples. They are qualitative: no lesion annotations were available, so the maps do not measure lesion localization or establish causal reliance on disease regions.

For the error image, randomizing `conv_head` on a deep-copied model produced a Spearman correlation of −0.4608 between the trained and randomized Grad-CAM maps for the predicted healthy class. The original model parameters and buffers, and the checkpoint file, were verified unchanged. This single-image check shows that the map changed after randomization; it does not establish explanation correctness or generalize to other images.

No independent field-image evaluation is reported here. Results on the controlled PlantVillage test set alone do not establish performance on field photographs.



## Methods

### Dataset and leakage-aware evaluation

The study used 2,152 potato leaf images from the specified Kaggle PlantVillage copy, covering early blight, late blight, and healthy leaves. The project audited duplicates and near-duplicates and used fixed, group-aware training, validation, and test manifests. The split contained 1,506 training images and 323 validation images; the held-out test set contained 323 images. Model selection used validation results, and the final champion was evaluated on the held-out test set. The task is three-class leaf-image classification; it does not evaluate potato detection, other crops, or field deployment.

### Models and training

The project compared a custom CNN trained from scratch with ImageNet-pretrained MobileNetV2 and EfficientNetV2-B0. The transfer-learning protocol used a three-class output head and two training stages: head training followed by partial fine-tuning. Images were processed as RGB at 224 × 224 pixels. Training used augmentation and class weighting as specified in the experiment plan. Supplementary ablations used three seeds (42, 123, and 2026) and are reported separately as validation-only exploratory results.

### Explainability analysis

Grad-CAM was computed at the `conv_head` layer for the champion. Analysis included nine deterministically selected correct test examples and the test-set error. The parameter-randomization check used a deep copy of the model, randomized its `conv_head`, held the image and target class fixed, and compared maps using Spearman correlation. The original model state and checkpoint were verified unchanged.


## Supplementary validation experiments

These exploratory experiments used the fixed grouped validation split (1,506 training and 323 validation images) and three training seeds. ImageNet initialization improved peak EfficientNetV2-B0 validation macro-F1 by 4.82 ± 1.67 percentage points over random initialization under the matched eight-epoch comparison. Partial fine-tuning improved macro-F1 by 5.19 ± 0.25 points over head-only training. Class weighting showed no observed benefit (0.00 ± 0.00 points); augmentation had a small, inconsistent advantage (+0.35 ± 0.42 points). The weighted and unweighted models both reached the validation ceiling, so this result does not establish equivalence.

In synthetic degradation tests, EfficientNetV2-B0 was more affected by severe Gaussian blur than MobileNetV2: macro-F1 was 75.06% versus 96.05%, and late-blight recall was 45.33% versus 94.00%. Across 24 equally weighted distorted conditions, mean macro-F1 was 95.42% for EfficientNetV2-B0 and 97.68% for MobileNetV2. The direction differed under JPEG quality 10. These synthetic perturbations do not establish performance on field photographs or justify changing the champion.

For clean validation predictions, the champion had ECE 0.01921, Brier score 0.00653, and negative log-likelihood 0.02137. At a 0.95 confidence cutoff, it retained 294 of 323 predictions (91.02%) and rejected 29 correct predictions. No agricultural decision threshold was validated.

These supplementary estimates are exploratory: they use the same validation images, three seeds do not represent independent datasets, and repeated validation selection can cause optimism. No supplementary model was promoted.