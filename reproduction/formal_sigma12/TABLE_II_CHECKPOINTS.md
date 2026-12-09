# Checkpoint sources for paper Table II

The seven configurations in the final Table II use A2 training, seeds 42, 43, and 44, and the same 840 development images. The primary average covers 13 conditions including clean. The 12-condition average covers corruptions only. Each condition and each seed has equal weight.

All four bilateral configurations use `d=5`, `sigmaColor=12`, and `sigmaSpace=2`. The original + CLAHE gate uses the retained original and CLAHE views with no bilateral filtering.

## Training and evaluation sources

Paths below are relative to the project archive root. Checkpoint files are in that archive. This index records the verified original files used for Table II.

The checkpoint for each run is `runs/<run_id>/model.pt` under its training directory. The evaluation directory contains the associated `<run_id>/metrics.csv`, `<run_id>/predictions.csv`, and directory-level `completion.json`.

| Row | Configuration | Train directory | Evaluation directory |
| --- | --- | --- | --- |
| 1 | A, original | `clustering_review_20261128/slide10_aligned_20261129/train_fp32` | `clustering_review_20261128/slide10_aligned_20261129/eval13` |
| 2 | CLAHE | `clustering_review_20261128/slide10_aligned_20261129/train_fp32` | `clustering_review_20261128/slide10_aligned_20261129/eval13` |
| 3 | B, bilateral then CLAHE | `clustering_review_20261128/bilateral_diagnostic_20261129/formal_sigma12/train_B` | `clustering_review_20261128/bilateral_diagnostic_20261129/formal_sigma12/eval_B` |
| 4 | Bilateral only | `clustering_review_20261128/bilateral_diagnostic_20261129/formal_sigma12/train_bilateral` | `clustering_review_20261128/bilateral_diagnostic_20261129/formal_sigma12/eval_bilateral` |
| 5 | Original + bilateral | `clustering_review_20261128/bilateral_diagnostic_20261129/formal_sigma12/train_bilateral` | `clustering_review_20261128/bilateral_diagnostic_20261129/formal_sigma12/eval_bilateral` |
| 6 | Original + CLAHE | `DS4023_TrafficSign/results/study_resnet18_rtx4060ti_v1` | `DS4023_TrafficSign/results/c_eval13_rtx4060ti_v1` |
| 7 | C, original + B view | `clustering_review_20261128/bilateral_diagnostic_20261129/formal_sigma12/train` | `clustering_review_20261128/bilateral_diagnostic_20261129/formal_sigma12/eval13` |

## Table II results

Scores are percentages. Macro-F1 is the unweighted average over the seven classes for each condition before aggregation.

| Row | Configuration | Macro-F1 (13) | Accuracy (13) | Macro-F1 (12) | Accuracy (12) |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | A, original | 82.65% | 82.80% | 81.64% | 81.80% |
| 2 | CLAHE | 86.01% | 86.31% | 85.20% | 85.52% |
| 3 | B, bilateral then CLAHE | 88.08% | 88.19% | 87.33% | 87.44% |
| 4 | Bilateral only | 78.53% | 79.29% | 77.44% | 78.26% |
| 5 | Original + bilateral | 86.43% | 86.83% | 85.58% | 86.01% |
| 6 | Original + CLAHE | 81.82% | 82.26% | 80.57% | 81.05% |
| 7 | C, original + B view | 89.65% | 89.73% | 88.91% | 88.99% |

## Exact run IDs and checkpoint SHA-256

| Table II row | Seed | Run ID | model.pt SHA-256 | Macro-F1 (13) | Accuracy (13) |
| --- | ---: | --- | --- | ---: | ---: |
| 1 | 42 | `mixed_raw_seed42` | `1c6e274ce0f0e78984b86c990ba2ae6e56e181b3b38fc66983d6c9c5dfd112a9` | 75.17% | 75.58% |
| 1 | 43 | `mixed_raw_seed43` | `61abbf9be91a94caefb8d817378d0539aedfca1f3e123c5de27eae4c46a5e8a9` | 84.32% | 84.49% |
| 1 | 44 | `mixed_raw_seed44` | `908117d9deaa9060369010768748d42cc530c29924f22aeb0f94925342c83cec` | 88.46% | 88.33% |
| 2 | 42 | `mixed_clahe_seed42` | `b41ace65efaf3429fbad74db6dbc99cf9789b9194589bd793baa07cd81564b6b` | 90.03% | 90.08% |
| 2 | 43 | `mixed_clahe_seed43` | `df6ce68cb42cc2858ae289d29670945b20e0d84424764be81165328a045c98ec` | 87.26% | 87.55% |
| 2 | 44 | `mixed_clahe_seed44` | `7ba2fcbb4061aa2ce745d98540766dc4f8b4c5034a704c8dc0f6eb9f061c721f` | 80.73% | 81.31% |
| 3 | 42 | `mixed_denoised_clahe_seed42` | `8ba88f3377bfd3652ed67d90b97e7be4767f2e5f5e571d9af2118e6ae69aa387` | 85.99% | 86.03% |
| 3 | 43 | `mixed_denoised_clahe_seed43` | `4b7716d73e3cf5e5c586c4da15138b200e0932b05185cc96866ac451d53dd952` | 90.01% | 90.17% |
| 3 | 44 | `mixed_denoised_clahe_seed44` | `046ebb6da964e1740f24e8adc230006ab48349b37167a9d9788aee1ed859d538` | 88.26% | 88.37% |
| 4 | 42 | `mixed_bilateral_seed42` | `d9d754fe4273f9fab59bf0807b77ab8707989fb777f19f04471f68c4080ee467` | 78.71% | 79.32% |
| 4 | 43 | `mixed_bilateral_seed43` | `e495045d58ef7d5457da76df9c37837ddaa1aac74cae951b13fd18449cb3dd9d` | 84.68% | 85.11% |
| 4 | 44 | `mixed_bilateral_seed44` | `e0c96aa2c619112ad05598e2c1d766fe04918c409450bb0f6653a6d45d8cb9e3` | 72.18% | 73.45% |
| 5 | 42 | `mixed_dual_bilateral_seed42` | `0dfd733db397da3514c3cb6703eb0813befaa7c95a099fe6fd7cde157ca7d781` | 89.96% | 90.09% |
| 5 | 43 | `mixed_dual_bilateral_seed43` | `2abe86667700b9eb396dc7894a235063062fae4c5092307566d2710a68fb9664` | 90.15% | 90.19% |
| 5 | 44 | `mixed_dual_bilateral_seed44` | `3b5c352de689e1834d0cded7690a38bca464c6c7ce6eaf2c3b0cab8a40f92d01` | 79.17% | 80.21% |
| 6 | 42 | `mixed_dual_seed42` | `6969735ca62f1121d445a551cc9f9b23dfaa04e68ff440d9df25d277247b3481` | 87.40% | 87.36% |
| 6 | 43 | `mixed_dual_seed43` | `f7cc11df92d101aea7e0705202b0cb0bf4c2d3f72a38f0202afe416b4659d926` | 78.16% | 79.01% |
| 6 | 44 | `mixed_dual_seed44` | `877c2174811155a8f1c200a0ff6316608d05364c511eb80587d3e69c6157aeb1` | 79.90% | 80.41% |
| 7 | 42 | `mixed_dual_denoised_seed42` | `17aa02c827243be8c906bc8fd303e5e72c4f05a6b96f0d9648266e882a9a9662` | 91.33% | 91.34% |
| 7 | 43 | `mixed_dual_denoised_seed43` | `65cf3293495b24c3fb8425329137012f68b22a6fd3daa5074ceeb01bbdf1387d` | 89.10% | 89.18% |
| 7 | 44 | `mixed_dual_denoised_seed44` | `18429cbaebc9062fc3a7d4b4b95504783b0b61405a951e90b7a1c8887d9288a6` | 88.53% | 88.67% |

## Verification

Each SHA-256 was calculated from the archived checkpoint bytes and matched against both training and evaluation completion records. All 21 runs had 10,920 predictions each. Recalculated condition metrics matched the evaluation CSVs, and aggregated results matched the local formal summary and the paper. The 13 condition manifests record the same input pixel fingerprints across all seven configurations.

Shared development image list SHA-256 `3c49283c6ca7b789d024814401b3321487e63a7e8704fed4cf7dd4ef777fef1a`.
