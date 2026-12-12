# Model card · frozen potato classifiers

**New Giza University · Selected Topics · Phase 2**  
Ahmed Hamdy (202302093) · Yasin Abdallah (202302084)  
Submission deadline — December 12, 2026 at 11:59 PM Cairo time

**Status** The three architectures were trained with seeds 42, 123 and 2026 on the grouped v1 split. Selection was frozen before the final evaluation.

The intended use is a university comparison of controlled potato leaf photographs. The input is one RGB image resized to 224 × 224. Outputs are three logits and softmax scores in [data card](DATA_CARD.md) order. Scores may be poorly calibrated. A closed-set prediction cannot detect arbitrary out-of-scope inputs.

| Candidate | Initialization | Training policy |
|---|---|---|
| Lightweight custom CNN | Random | All layers from scratch |
| torchvision mobilenet_v2 | MobileNet_V2_Weights.IMAGENET1K_V2 | Head then partial fine-tuning |
| timm tf_efficientnetv2_b0 | tf_efficientnetv2_b0.in1k | Head then partial fine-tuning |

The [timm weight card](https://huggingface.co/timm/tf_efficientnetv2_b0.in1k) identifies the V2 variant. Do not substitute EfficientNet-B0. The environment check inspects metadata only. Verify weight bytes, preprocessing and actual loading before training.

## Selected representatives

| Alias | Model and seed | Training run | Test accuracy | Test macro-F1 |
|---|---|---|---:|---:|
| Champion v1 | EfficientNetV2-B0, 42 | 66408a1fd1544946a21867f95bb9ed46 | 99.69% | 99.18% |
| Challenger v2 | MobileNetV2, 123 | 97566557a1374ec2bbc3ab74b9f50f1a | 99.07% | 98.16% |

The champion missed one late-blight image, labeling it healthy. See [selection and hashes](../outputs/results/selection.json), [per-seed test results](../outputs/results/test_per_seed.csv), [aggregate results](../outputs/results/seed_summary.csv), [latency](../outputs/results/latency.csv) and [registry](../outputs/mlflow_evidence/registry.csv). Resizing uses bicubic interpolation for EfficientNet and bilinear for MobileNet, followed by ImageNet normalization. [Application instructions](APPLICATION_GUIDE.md) cover trusted private weights.

The controlled images, 23 healthy test examples, missing specimen identifiers and possible acquisition shortcuts limit interpretation. [Supplementary validation](SUPPLEMENTARY_RESULTS.md) shows sensitivity to blur. Scientific XAI and external evaluation await review. The app is an academic prototype. No field diagnosis or treatment decision is supported.
