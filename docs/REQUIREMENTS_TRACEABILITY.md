# Requirements traceability

**New Giza University · Selected Topics · Phase 2**  
Ahmed Hamdy (202302093) · Yasin Abdallah (202302084)  
Submission deadline — December 13, 2026

Authority is the [Phase 2 brief](../references/ST_Project_Phase2_Brief%20%281%29.pdf), especially the workflow on page 2 and rubric and submission rules on page 3. IDs below follow the grading table. This matrix describes planned evidence. Data preparation covers A–C. Training and submission evidence are pending. No marks or experimental outcomes are claimed.

## Evidence available on December 12

- Criterion 1. [Audit](../notebooks/01_data_audit.ipynb), [preprocessing](../notebooks/02_preprocessing.ipynb), [inventory](../data/manifests/images.csv), [duplicate groups](../data/manifests/duplicate_groups.csv), [visual decisions](../configs/review.json), [split hashes](../data/manifests/v1/lock.json) and [checks](../outputs/metrics/audit.json). Missing specimen metadata limits the claim.
- Criterion 2. Settings and real input checks exist. Training and comparison remain pending.
- Criterion 6. Local code, environment, README and two executed notebooks exist. GitHub publication and individual contributions remain pending.
- Criterion 8. The team confirmed that the revised review contains the feedback. Retain both students' names and IDs in the final paper. All experiment-dependent sections are pending.
- Criteria 3–5 and 7 require actual model runs. There is no evaluation, alias or XAI evidence yet.

## Grading matrix

| ID | Criterion | Points | Planned implementation | Expected artifact | Verification |
|---|---|---:|---|---|---|
| 1 | Data audit and leakage-safe split | 3 | A–C in src/data. Inventory missing, unreadable and duplicate files, labels and repeated subjects. Group confirmed relationships, stratify with fixed seed, seal test and fit only on train. | Audit notebook, data card, review log, immutable hashed manifests and class/ratio table | Reconcile every row and exclusion. Reproduce hashes, verify coverage and zero group, known subject and SHA-256 crossings. Inspect augmentation, weights and fit inputs. |
| 2 | Baseline and main models | 3 | D–E in src/models and src/training. Scratch CNN first, then pretrained MobileNetV2 and EfficientNetV2-B0 per review §2.3. Compare fairly and tune only on validation. | Three model profiles, executed notebooks, run histories and checkpoints | Check initialization, layer freezes, common manifest hashes, budgets, seeds and validation selection. Measure whether each beats baseline and disclose failures. |
| 3 | Evaluation | 3 | F in src/evaluation. One frozen test campaign, multiclass metrics including accuracy, macro-F1, per-class recall and applicable ROC-AUC, seed mean ± SD, error review. | Freeze record, predictions, tables, confusion matrices, curves and error panels under outputs | Check freeze predates test, one result per sample per checkpoint. Recompute metrics from predictions and verify class support and dispersion. Detection mAP does not apply. |
| 4 | MLflow experiment tracking | 2 | Track every training attempt across D–E and link F in src/mlops. Persist parameters, environment, metrics, figures and models. | SQLite store, local artifacts, exported run table and actual run screenshots in outputs/mlflow_evidence | Match run IDs to configs, manifests, Git revision, duration, curves and retrievable artifacts. Check test predictions and persistence after restart. |
| 5 | MLflow Model Registry | 2 | After F register the validation-ranked best and runner-up. Assign champion and challenger aliases. Load by alias for G. | Version and alias mapping, registry screenshot and reload notebook | Compare versions to pre-test ranking and source runs. Resolve champion by alias after restart and verify predictions on validation input. |
| 6 | GitHub repository | 2 | Maintain shared versioned code, documentation, README and executed notebooks. Each original member authors their own changes. Publish only when authorized. | Accessible GitHub link, genuine member history, saved notebook outputs and setup instructions | Rebuild from clean checkout, inspect outputs and commit authors, check instructor access and deadline revision. Local scaffold only so far. |
| 7 | Explainable AI | 3 | G in src/xai. Grad-CAM for registered champion on test samples, global class views and individual successes/errors, domain review and shortcut checks. | Executed XAI notebook, labeled panels, class summaries, randomized-weight and stability comparisons, limitations | Verify target layer and alias, align IDs and probabilities with F, inspect lesions versus background, assess both sanity checks and disclose limits. |
| 8 | Updated paper | 2 | Preserve Phase 1, retain the feedback already incorporated in Phase 1, revise scope and add Methodology, Results, Explainability, Limitations and Conclusion with IEEE references. | Updated PDF in paper with both students’ names and IDs | Preserve the revised review, verify citations, figures and numbers against actual runs and inspect rendered PDF. Defer Results and Conclusion until evidence exists. |
| | Total | 20 | | | |

## Other mandatory gates

| Brief location | Action | Evidence and verification |
|---|---|---|
| §1, §6 | Retain Phase 1 group, research point and confirmed dataset. Confirm any registration mismatch with the instructor before starting data work. | Compare roster and dataset registration with the review and documented potato permission. Keep confirmation with project records. |
| §3 diagram | Follow audit → split → train-only preprocessing → baseline → two main models → test once → register → XAI. Use GitHub throughout once authorized and MLflow for every run. | Review chronological commits, manifest provenance, freeze record and run times. Do not reopen test for selection. |
| §4 method table | Use one image-classification method. Other modalities and their alternatives are outside this task. | Confirm Grad-CAM is applied to the champion, with evidence reliability discussed. |
| §5 deliverables, §6 submission | One group submission on Moodle containing GitHub link, updated paper PDF and MLflow screenshots. Include exported run table with repository evidence. | Designate one submitter. Verify links, saved outputs, attachments and receipt before the official cutoff. No late submissions. Repository is assessed as it stands at the deadline. Team-confirmed deadline is December 13, 2026. Check the Moodle cutoff time. |
| §5–6 discussion | Every member discusses their own code, results and XAI figures with the instructor. | Rehearse individual walkthroughs tied to genuine commits and artifacts. Inability to explain work may lower the individual grade. |

## Additional research commitments

The [experiment plan](EXPERIMENT_PLAN.md) extends the rubric with a development-only random comparison, resource measurements and conditional external testing. Verify that diagnostic runs are excluded from promotion, latency includes hardware and timing conditions, and the external report has provenance, compatible labels and overlap checks. If no eligible data exist, document the unanswered question. Approximate leaf-mask analysis is optional.
