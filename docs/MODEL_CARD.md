# Model card (provisional)

**New Giza University · Selected Topics · Phase 2**  
Ahmed Hamdy (202302093) · Yasin Abdallah (202302084)  
Submission deadline — December 13, 2026

**Status** No fitted model, model version, alias, prediction or performance estimate exists.

The intended use is a university comparison of controlled potato leaf photographs. The proposed input is one RGB image resized to 224 × 224. Outputs will be three logits and softmax scores in [data card](DATA_CARD.md) order. Scores may be poorly calibrated. A closed-set prediction cannot detect arbitrary out-of-scope inputs.

| Candidate | Initialization | Training policy |
|---|---|---|
| Lightweight custom CNN | Random | All layers from scratch |
| torchvision mobilenet_v2 | MobileNet_V2_Weights.IMAGENET1K_V2 | Head then partial fine-tuning |
| timm tf_efficientnetv2_b0 | tf_efficientnetv2_b0.in1k | Head then partial fine-tuning |

The [timm weight card](https://huggingface.co/timm/tf_efficientnetv2_b0.in1k) identifies the V2 variant. Do not substitute EfficientNet-B0. The environment check inspects metadata only. Verify weight bytes, preprocessing and actual loading before training.

After selection, record architecture details, checkpoints and checksums, training data version, preprocessing, Git and run IDs, alias versions, seed dispersion, class errors, latency, external evidence and XAI limitations. Report failed checks. Class imbalance, related images and background cues could bias estimates. No field diagnosis or agricultural decision-making is supported.
