# Reproduce the final DS4023 Table II

The paper and the final presentation report seven A2 configurations evaluated on the same 840 development images. This directory contains the exact eight source files used for the formal ResNet18 training and evaluation, the frozen evaluation reference, and the saved Table II scores. All four configurations that apply bilateral filtering use `d=5, sigmaColor=12, sigmaSpace=2` during training and evaluation. CLAHE uses the LAB L channel, a clip limit of 2.0, and a 4 × 4 tile grid.

- [Table II checkpoint index](TABLE_II_CHECKPOINTS.md) identifies the 21 archived weights and the corresponding per-run predictions and metrics by path and SHA-256.
- [Training protocol](reference/training_protocol.json) records the architecture, training settings, split fingerprint, and runtime.
- [Condition reference](reference/conditions.json), [image list](reference/images.csv), and [per-seed metrics](reference/table_ii_by_seed_and_condition.csv) describe the published development evaluation.

The results cover one clean condition and three severities each of motion blur, Gaussian noise, darkening, and JPEG compression. Compute macro-F1 and accuracy for each condition and seed, average the conditions equally for each seed, then average seeds 42, 43, and 44 equally. The corrupted-only mean excludes clean images.

## Prepare the inputs

Run the examples in Bash from the repository root. Git Bash works for these commands on Windows with the Python environment activated. The published runs used Python 3.12.7, Torch 2.5.1 and Torchvision 0.20.1 with CUDA 12.4, NumPy 1.26.4, OpenCV 4.10.0, and an RTX 4060 Ti. Install the Torch build for your NVIDIA platform, then install the pinned Python dependencies from the [requirements file](../../handoffs/C_A2_GAP_Training_and_Clustering/requirements.txt). Linux and DGX Spark runs can check the input fingerprints below. Model scores and checkpoint hashes may vary with the runtime or GPU.

1. Download the complete [GTSRB training image archive](https://github.com/houbensebastian/GermanTrafficSignBenchmarks#gtsrb) and extract it so that `data/GTSRB/raw/GTSRB/Final_Training/Images/00001/` contains the original image files. This experiment uses the official training release with the repository's frozen [track split](../../results/pilot_split.csv).
2. Place the official ResNet18 initialization file under this reproduction directory. The archived trainer resolves initialization weights inside its own package directory.

```bash
PKG="$PWD/reproduction/formal_sigma12"
DATA="$PWD/data/GTSRB/raw"
SPLIT="$PWD/results/pilot_split.csv"
OUT="$PWD/results/formal_sigma12_rebuilt"
mkdir -p "$PKG/assets/weights"
curl -fL https://download.pytorch.org/models/resnet18-f37072fd.pth -o "$PKG/assets/weights/resnet18-f37072fd.pth"
printf '%s\n' "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec  $PKG/assets/weights/resnet18-f37072fd.pth" | sha256sum -c -
printf '%s\n' "de914a9199138474115a14776a61574651653ed87c72a26b9804bb35c5aa5359  $SPLIT" | sha256sum -c -
(cd "$PKG" && sha256sum -c SOURCE_SHA256.txt)
```

Use a fresh output path if `OUT` already exists. Verify the data before starting GPU training.

```bash
python "$PKG/experiments/evaluate_a13.py" --data-root "$DATA" --split "$SPLIT" --output "$OUT/prepare" --device cpu --prepare-only
```

Compare `split_sha256`, `data_fingerprint`, and the 13 `conditions` records in `$OUT/prepare/conditions.json` with [the saved reference](reference/conditions.json). Compare the two `images.csv` files by SHA-256. The 13 pixel fingerprints describe the common corrupted images before view-specific preprocessing.

## Train and evaluate

The first three commands run C, B, and three control configurations. The subsequent command trains the two configurations that use bilateral filtering without CLAHE. In total this produces 21 runs and an evaluation file for every seed and condition.

```bash
set -e
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export NVIDIA_TF32_OVERRIDE=0

train_and_evaluate() {
  local training="$1" evaluation="$2" expected="$3"
  shift 3
  local args=(--data-root "$DATA" --split "$SPLIT" --output-dir "$OUT/$training"
              --device cuda --epochs 10 --threads 6 --augmentations mixed
              --seeds 42 43 44 --inputs "$@")
  python "$PKG/experiments/run_resnet_study.py" "${args[@]}"
  python "$PKG/experiments/run_resnet_study.py" "${args[@]}" --verify-only
  python "$PKG/experiments/evaluate_a13.py" --data-root "$DATA" --split "$SPLIT" \
    --study "$OUT/$training" --output "$OUT/$evaluation" --device cuda --expect-runs "$expected"
}

train_and_evaluate train eval13 3 dual_denoised
train_and_evaluate train_B eval_B 3 denoised_clahe
train_and_evaluate train_controls eval_controls 9 raw clahe dual

python "$PKG/experiments/run_bilateral_study.py" --data-root "$DATA" --split "$SPLIT" \
  --reference "$PKG/reference/conditions.json" \
  --study "$OUT/train_bilateral" --eval-output "$OUT/eval_bilateral"
```

The archived controls used `raw`, `clahe`, and `dual` without bilateral filtering. Fresh control runs above reconstruct those inputs. Use the [checkpoint index](TABLE_II_CHECKPOINTS.md) to audit the archived Table II weights and scores themselves.

Each completed study stores `runs/<run_id>/model.pt`, `config.json`, and a completion manifest. Each 13-condition evaluation stores `<run_id>/metrics.csv` and `<run_id>/predictions.csv`. The evaluation `completion.json` records checkpoint and artifact hashes. Each evaluation has 13 × 840 predictions per seed. The original large checkpoints and per-image outputs remain in the project run archive.

The [single-file teaching entry](../../handoffs/C_A2_GAP_Training_and_Clustering/README.md) supports the preprocessing switches and clustering. Use the archived scripts in this directory for the paper's training and evaluation protocol.
