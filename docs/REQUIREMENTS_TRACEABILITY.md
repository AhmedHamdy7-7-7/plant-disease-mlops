# Requirements traceability

**New Giza University · Selected Topics · Phase 2**  
Ahmed Hamdy (202302093) · Yasin Abdallah (202302084)  
Submission deadline — December 12, 2026 at 11:59 PM Cairo time

The [brief](../references/ST_Project_Phase2_Brief%20%281%29.pdf) defines the required workflow on page 2 and grading and submission on page 3. This register summarizes the engineering baseline and integrated XAI evidence. It assigns no marks. The [examiner audit](PRE_SUBMISSION_AUDIT.md) lists precise files, checks and owners. Follow the [final checklist](FINAL_SUBMISSION_CHECKLIST.md) after integrating any additional work.

## Assessment evidence

| Criterion | Points | Verified implementation | Remaining action |
|---|---:|---|---|
| 1. Data audit and split | 3 | [Audit](../notebooks/01_data_audit.ipynb), [preprocessing](../notebooks/02_preprocessing.ipynb), [lock](../data/manifests/v1/lock.json). 2,152 valid images, 72 multi-image components, 1,506 / 323 / 323, zero known group crossings. Training-only weights and stochastic transforms. | Ahmed verified. Both explain absent specimen IDs, possible residual similarity and the authorized potato subset. |
| 2. Baseline and main models | 3 | [CNN](../notebooks/03_baseline_cnn.ipynb), [transfer](../notebooks/04_transfer_learning.ipynb), [ranking](../outputs/results/validation_ranking.csv). Three seeds for each of LeafCNN, MobileNetV2 and EfficientNetV2-B0. Both transfer models beat baseline mean macro-F1. | Ahmed verified. Keep conventional and supplementary fits outside selection. |
| 3. Evaluation | 3 | [Final notebook](../notebooks/06_final_evaluation.ipynb), [fixed selection](../outputs/results/selection.json), [seed table](../outputs/results/test_per_seed.csv), [dispersion](../outputs/results/seed_summary.csv), [reports](../outputs/results/classification_reports.json). One frozen campaign across nine checkpoints. Champion correct on 322/323. | Yasin compared the predicted and true targets for the only error. |
| 4. MLflow Tracking | 2 | [Original runs and screenshots](../outputs/mlflow_evidence/) and [supplementary evidence](../outputs/supplementary/evidence/). [Final table](../outputs/submission_evidence/runs.csv) includes 54 runs, 53 finished and one historical benchmark failure. All 33 training runs finished. | Retrospective MLflow run `ca6a0c7c066149e0a939019e1e0c5e7f` in `potato-xai` records the local analysis and randomization evidence. |
| 5. Model Registry | 2 | [Mapping](../outputs/mlflow_evidence/registry.csv), [aliases](../outputs/mlflow_evidence/05_aliases.png), [reload tests](../tests/test_tracking.py). Champion EfficientNetV2-B0 seed 42 v1 and challenger MobileNetV2 seed 123 v2 matched checkpoints. | Ahmed verified. Preserve both aliases and demonstrate champion identity in the XAI report. |
| 6. GitHub | 2 | [README](../README.md), [source](../src/) and [eight executed notebooks](../notebooks/). Merge `cafc649` preserves Yasin's five commits. | Verify instructor access to the private repository. |
| 7. Explainable AI | 3 | Submitted revision `adc833a` included Yasin's independently reproduced [local analysis](../notebooks/07_explainable_ai.ipynb) and [single-layer check](../outputs/metrics/xai/randomization_sanity_check.csv) for nine correct cases and one error. | Yasin Abdallah supplied the [script](../scripts/xai_global_stability.py) and [saved global and stability evidence](../README.md#post-submission-reproducibility-supplement) after submission. Static review confirmed the eligible sample counts and recalculated the CSV statistics. Neither analysis was independently rerun or added to MLflow. No independent field evaluation was completed. |
| 8. Updated paper | 2 | [Revised review](../references/Plant_Disease_Literature_Review_revised%20%283%29.pdf) and [results summary](SUPPLEMENTARY_RESULTS.md) are inputs. | Yasin pending. Deliver the updated PDF with feedback addressed, Methodology, Results, Explainability, Limitations, Conclusion and IEEE references. Ahmed verify all numbers and both student IDs. |

## Beyond the primary workflow

- [Conventional split comparison](../outputs/results/random_minus_grouped.csv) used only development images. The split shared 18 groups. Best validation macro-F1 showed no consistent inflation. The comparison cannot isolate a causal effect.
- [Ablations](../notebooks/09_ablation_studies.ipynb) covered 15 additional fits. [Robustness and calibration](../notebooks/10_robustness_and_calibration.ipynb) covered 50 model-condition combinations and descriptive champion calibration. All are post-primary exploratory validation analyses.
- [PotatoVision AI](APPLICATION_GUIDE.md) supports both verified aliases, portable fallback, CPU/CUDA inference, Grad-CAM, comparison and saved research dashboards. [Application checks](../outputs/application_evidence/verification.json) and [tests](../tests/test_application.py) document the engineering work. The full environment passed 89 tests at audit.
- Synthetic validation perturbations cannot establish field performance. Retain this limitation in the paper.

## Submission gates

One designated group member submits the private repository link with verified instructor access, the final PDF and MLflow screenshots on Moodle. Keep the full run exports available and include them where the upload permits. Reopen the submitted artifacts and save the receipt before the cutoff. Each student must explain their own implementation, results and the scientific XAI figures. See the [discussion guide](DISCUSSION_GUIDE.md).
