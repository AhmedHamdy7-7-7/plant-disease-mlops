# Data card · Potato subset v1

**New Giza University · Selected Topics · Phase 2**  
Ahmed Hamdy (202302093) · Yasin Abdallah (202302084)  
Submission deadline — December 12, 2026 at 11:59 PM Cairo time

## Source and selection

Downloaded the [emmarex/plantdisease ZIP](https://www.kaggle.com/datasets/emmarex/plantdisease) on December 12, 2026. The [source record](../outputs/metrics/source.json) identifies the exact snapshot by SHA-256. The archive contains 2,152 potato entries under each of PlantVillage and plantvillage/PlantVillage. Relative class filenames and SHA-256 matched throughout. Only the first tree was extracted into data/raw/potato. Originals and archive are local only. Check redistribution permissions before sharing images or embedded previews.

The authoritative revised Phase 1 review described approximately 54,305 images in 38 categories (54,306 in its source description) from the public GitHub distribution. The Kaggle copy is audited separately. The instructor approved the narrower three-class experiment for limited compute. Results will apply to this distribution only.

| Target | Folder | Expected | Valid | Train | Validation | Locked test |
|---|---|---:|---:|---:|---:|---:|
| 0 | Potato___Early_blight | 1,000 | 1,000 | 700 | 150 | 150 |
| 1 | Potato___Late_blight | 1,000 | 1,000 | 700 | 150 | 150 |
| 2 | Potato___healthy | 152 | 152 | 106 | 23 | 23 |
| | Total | 2,152 | 2,152 | 1,506 | 323 | 323 |

No expected count deficit, missing extracted archive entries, failed decodes or unresolved group-label conflicts. The counts alone cannot establish completeness of the original collection. All selected files are 256 × 256 RGB JPEGs. Healthy leaves account for 7.06%. The largest-to-smallest ratio is 6.58. Only 23 healthy samples occur in each holdout, so one error shifts healthy recall by about 4.35 percentage points.

## Identity audit

There were zero repeated SHA-256 digests and zero repeated oriented RGB pixel digests. The ZIP contained no identified metadata sidecar, and no image supplied EXIF tags. Filename UUIDs and trailing capture names are unique. None is documented as a specimen identifier. Specimen fields remain blank.

1. Screen all 2,314,476 unordered pairs by 64-bit pHash Hamming distance ≤ 8. This deliberately broad screen flags 191 pairs including 69 across classes. It tolerates modest encoding variation but can miss rotations. In 60 pre-split probes, quality-85 JPEG re-encoding changed 0–2 bits while a 90° turn changed 22–38. No probe images entered the dataset. Five distance-10 examples showed distinct internal patterns.
2. Supplement with local SIFT retrieval (target 180 features per image). Require ≥4 nearest-image votes at distance ratio <0.86, pairwise ratio <0.75, ≥6 similarity-transform RANSAC inliers within 4 pixels and convex hull area ≥300 square pixels. This produced 74 pairs, five already in the hash screen. Unregistered 48 × 48 RGB correlation is descriptive only.
3. Codex visually inspected the 260 distinct candidates for corresponding contours, veins and lesion patterns. [Review decisions](../configs/review.json) refer to zero-based [queue](../data/manifests/review_queue.csv) rows. Group the 74 geometrically supported pairs plus row 97, where the edge indentation and lesion placement agree. Reject the remaining 185 for insufficient evidence. No human sign-off is claimed. The 69 cross-class candidates lacked matching landmarks.
4. Join linked pairs transitively and keep all members in the same partition. The 75 constraints connect 147 images into 69 pairs and three triples. There are 2,005 singletons. Exclude unreadable files and entire unresolved mixed-label components. No exclusions were required.

These are protective split constraints. Neither visual review nor hashes can prove specimen independence. False links can reduce effective sample size and missed views can inflate estimates. Controlled backgrounds can also encode class information.

## Partition and use

Seed 42 yielded 69.9814%, 15.0093% and 15.0093%. [Checks](../outputs/metrics/audit.json) verified coverage, class support, path and group separation, digest isolation and repeatability before sealing. The known-subject check has no observed IDs. The [lock record](../data/manifests/v1/lock.json) pins read-only split CSVs. Keep test inaccessible to training and selection. Pre-split galleries and audit tables are provenance evidence only.

Resize the full RGB frame to 224 × 224. Both weight catalogs specify the same ImageNet mean and standard deviation. MobileNetV2 and the baseline use bilinear resizing, EfficientNetV2-B0 uses bicubic. Apply horizontal flips and brightness/contrast jitter of ±6% only on training retrieval. Loss weights in target order are 0.717143, 0.717143 and 4.735849 from training counts alone.

No independent field images have been acquired. Require compatible verified labels, provenance, reuse permission and overlap checks before any external evaluation.
