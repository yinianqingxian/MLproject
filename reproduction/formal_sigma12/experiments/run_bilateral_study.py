"""
用途：沿用正式 ResNet18 协议训练仅双边滤波的单路与双路补充对照。
核心职责：
- 注册两种不使用 CLAHE 的视图，并校验原有数据及十三条件输入。
- 调用统一训练和评估入口，记录补充入口的源码指纹。
"""

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch

from a_conditions import conditions, manifest
from cnn_robustness_study import INPUT_MODES
from run_c_study import file_sha256, prepare_data


BILATERAL_MODES = {
    "bilateral": ("single", ("bilateral",)),
    "dual_bilateral": ("learned", ("raw", "bilateral")),
}
SEEDS = ("42", "43", "44")


def bilateral_views(images):
    """Create paired views from the same post-corruption 32×32 input."""
    raw = [cv2.cvtColor(image, cv2.COLOR_BGR2RGB) for image in images]
    filtered = [cv2.cvtColor(cv2.bilateralFilter(image, 5, 12, 2), cv2.COLOR_BGR2RGB)
                for image in images]
    return {
        name: torch.from_numpy(np.stack(values)).permute(0, 3, 1, 2).float().div_(255)
        .contiguous(memory_format=torch.channels_last)
        for name, values in (("raw", raw), ("bilateral", filtered))
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True, help="C 正式十三条件评估的 conditions.json")
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--eval-output", type=Path)
    parser.add_argument("--stage", choices=("all", "train", "verify", "evaluate"), default="all")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.stage in ("all", "evaluate") and args.eval_output is None:
        parser.error("--eval-output is required for evaluation")
    if args.stage in ("all", "evaluate") and args.eval_output.exists():
        parser.error(f"Evaluation directory already exists: {args.eval_output}")

    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cv2.setNumThreads(1)

    import evaluate_a13 as evaluator
    import run_resnet_study as trainer

    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    if file_sha256(args.split) != reference["split_sha256"]:
        raise ValueError("Split differs from the existing C development evaluation")

    def frozen_data(data_root, split_path):
        data = prepare_data(data_root, split_path)
        if data["data_fingerprint"] != reference["data_fingerprint"]:
            raise ValueError("Dataset or generated pixels differ from existing formal runs")
        return data

    def frozen_conditions(data):
        specs = list(conditions(data))
        if manifest(specs) != reference["conditions"]:
            raise ValueError("The thirteen conditions differ from existing formal runs")
        return specs

    # Register these modes only in the supplemental process. Existing run hashes stay valid.
    INPUT_MODES.update(BILATERAL_MODES)
    trainer.MODES = (*trainer.MODES, *BILATERAL_MODES)
    trainer.CODE_FILES = (*trainer.CODE_FILES, Path(__file__).name)
    trainer.tensor_views = evaluator.tensor_views = bilateral_views
    trainer.prepare_data = evaluator.prepare_data = frozen_data
    evaluator.conditions = frozen_conditions

    data_args = ["--data-root", str(args.data_root), "--split", str(args.split)]
    train_args = [*data_args, "--output-dir", str(args.study), "--device", "cuda",
                  "--augmentations", "mixed", "--inputs", *BILATERAL_MODES, "--seeds", *SEEDS]
    if args.stage in ("all", "train"):
        trainer.main([*train_args, *(["--resume"] if args.resume else [])])
    if args.stage in ("all", "verify", "evaluate"):
        trainer.main([*train_args, "--verify-only"])
    if args.stage in ("all", "evaluate"):
        evaluator.main([*data_args, "--study", str(args.study), "--output", str(args.eval_output),
                        "--device", "cuda", "--expect-runs", "6"])


if __name__ == "__main__":
    main()
