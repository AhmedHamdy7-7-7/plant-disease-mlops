# Project specification

**New Giza University · Selected Topics · Phase 2**  
Ahmed Hamdy (202302093) · Yasin Abdallah (202302084)  
Submission deadline — December 12, 2026 at 11:59 PM Cairo time

**Working title**  
Leakage-Aware Evaluation and Explainability of Transfer-Learning CNNs for Potato Leaf Disease Classification Using PlantVillage.

**Phase 1 title**  
Leakage-Aware Evaluation of Transfer-Learning CNN Classifiers for Plant Disease Recognition on the PlantVillage Dataset.

## Source and scope

The [Phase 2 brief](../references/ST_Project_Phase2_Brief%20%281%29.pdf) governs assessment. The [authoritative revised review](../references/Plant_Disease_Literature_Review_revised%20%283%29.pdf) cites the full [PlantVillage GitHub distribution](https://github.com/spMohanty/PlantVillage-Dataset) in reference [1]. Its abstract uses about 54,305 images and its source description gives 54,306. Phase 2 uses the specified Kaggle mirror and verifies its potato files independently. The team confirmed this is the authoritative revised document incorporating instructor feedback. Retain it unchanged. Include both students and IDs above on the final paper.

Phase 1 proposed the full 38-class collection. Instructor permission for limited compute narrows the task to single-label potato leaf classification on the specified Kaggle copy. The review describes varying sample totals and heterogeneous protocols (§2.1, Table 1). Its published scores cannot serve as direct benchmarks here. The three-class task cannot support claims about the full distribution, other crops or field deployment.

## Research questions and evidence

| Question | Planned comparison | Interpretation constraint |
|---|---|---|
| Does grouping change estimated performance? | Within development data, compare image-level and group-aware validation macro-F1, reporting overlap. | Partition composition can change too. A difference alone cannot identify a cause. |
| Do pretrained systems outperform a simple CNN? | Pair each transfer model with the scratch baseline on the same split and seeds. | Architecture and initialization both vary. Report ties and losses honestly. |
| Are predictions consistent with lesions or background shortcuts? | Compare local and class-level Grad-CAM evidence, including errors, borders and sanity checks. | The background bias discussed in §2.6 motivates a check even at high accuracy. Attribution is descriptive. |
| Does performance carry to field photographs? | Compare frozen predictions on compatible independent images against controlled-image performance. | Report sample support, provenance, label uncertainty and acquisition differences. Leave unanswered if no valid source exists. |

The lightweight baseline follows the motivation in §2.2. MobileNetV2 and EfficientNetV2-B0 follow the transfer approaches reviewed in §§2.2–2.3 and Table 1, rows [3], [6] and [9]. The revised abstract specifies EfficientNetV2-B0 as the primary candidate, MobileNetV2 as the lightweight comparison, and a 224-pixel two-stage protocol. Replace the 38-way head with three outputs. Compare either direction of change under grouping and domain shift, with no predicted winner.

## Stage boundary

Ahmed owns training, the development split experiment, validation ranking, frozen evaluation, MLflow and portable handover. Yasin owns deeper interpretation and figures, Grad-CAM and sanity checks, background analysis, possible independent field evaluation and the updated paper. The [integration guide](YASIN_INTEGRATION.md) defines shared interfaces. See the [plan](EXPERIMENT_PLAN.md) for the sequence and [rubric](REQUIREMENTS_TRACEABILITY.md) for acceptance evidence.
