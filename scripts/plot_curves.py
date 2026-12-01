# -*- coding: utf-8 -*-
"""跑验证集评估，并把 ultralytics 产出的曲线图 / 混淆矩阵 / 样本对照归集到
`results/figures/`，供 README 展示。

两种用法
--------
1. 完整流程：在数据集上重新评估并出图（需要数据集可访问）::

       python scripts/plot_curves.py --data datasets/deepfish/data.yaml

2. 只归集已有评估产物（不重新推理，产物目录由上一次 `model.val(plots=True)` 生成）::

       python scripts/plot_curves.py --existing-dir runs/detect/val

归集清单（源文件 -> 入库文件）：

    BoxPR_curve.png                  -> val_PR_curve.png
    BoxF1_curve.png                  -> val_F1_curve.png
    BoxP_curve.png                   -> val_P_curve.png
    BoxR_curve.png                   -> val_R_curve.png
    confusion_matrix.png             -> val_confusion_matrix.png
    confusion_matrix_normalized.png  -> val_confusion_matrix_norm.png
    val_batch1_labels.jpg            -> cases_gt.jpg
    val_batch1_pred.jpg              -> cases_pred.jpg
"""
import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.registry import register_custom_modules

# 源文件名 -> 入库文件名
COPY_MAP = {
    "BoxPR_curve.png": "val_PR_curve.png",
    "BoxF1_curve.png": "val_F1_curve.png",
    "BoxP_curve.png": "val_P_curve.png",
    "BoxR_curve.png": "val_R_curve.png",
    "confusion_matrix.png": "val_confusion_matrix.png",
    "confusion_matrix_normalized.png": "val_confusion_matrix_norm.png",
    "val_batch1_labels.jpg": "cases_gt.jpg",
    "val_batch1_pred.jpg": "cases_pred.jpg",
}


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate and collect validation plots")
    p.add_argument("--data", help="数据集 data.yaml；与 --existing-dir 二选一")
    p.add_argument("--weights", default=str(ROOT / "weights" / "exp28_best.pt"))
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--conf", type=float, default=0.001)
    p.add_argument("--iou", type=float, default=0.7)
    p.add_argument("--device", default="0")
    p.add_argument("--existing-dir", help="跳过评估，直接归集该已有 val 产物目录")
    p.add_argument("--outdir", default=str(ROOT / "results" / "figures"))
    return p.parse_args()


def collect(src_dir: Path, outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    missing = []
    for src_name, dst_name in COPY_MAP.items():
        src = src_dir / src_name
        if not src.exists():
            missing.append(src_name)
            continue
        shutil.copy2(src, outdir / dst_name)
        print(f"[plots] {src_name} -> results/figures/{dst_name}")
    if missing:
        print(f"[plots] 警告: 以下产物未找到: {missing}")


def main() -> None:
    args = parse_args()
    register_custom_modules()

    if args.existing_dir:
        src_dir = Path(args.existing_dir)
        if not src_dir.exists():
            raise SystemExit(f"产物目录不存在: {src_dir}")
    else:
        if not args.data:
            raise SystemExit("需要 --data 数据集配置，或用 --existing-dir 归集已有产物")
        from ultralytics import YOLO

        model = YOLO(args.weights)
        metrics = model.val(
            data=args.data,
            imgsz=args.imgsz,
            batch=args.batch,
            conf=args.conf,
            iou=args.iou,
            device=args.device,
            workers=0,
            plots=True,
        )
        src_dir = Path(metrics.save_dir)
        print(f"[plots] 评估产物目录: {src_dir}")

    collect(src_dir, Path(args.outdir))
    print("[plots] 完成")


if __name__ == "__main__":
    main()
