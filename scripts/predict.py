# -*- coding: utf-8 -*-
"""推理入口，支持单图、文件夹、视频。

示例：
    python scripts/predict.py --source samples/example_source.jpg --conf 0.25
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.registry import register_custom_modules

from ultralytics import YOLO


def parse_args():
    p = argparse.ArgumentParser(description="Run inference")
    p.add_argument("--source", required=True, help="图片/文件夹/视频路径")
    p.add_argument("--weights", default=str(ROOT / "weights" / "exp28_best.pt"))
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.7)
    p.add_argument("--device", default="0")
    p.add_argument("--project", default="runs/predict")
    p.add_argument("--name", default="exp28")
    args = p.parse_args()

    if not (0.0 < args.conf < 1.0):
        raise SystemExit("--conf 必须落在 (0, 1)")
    if not (0.0 < args.iou <= 1.0):
        raise SystemExit("--iou 必须落在 (0, 1]")
    if not Path(args.source).exists():
        raise SystemExit(f"推理源不存在: {args.source}")
    return args


def main():
    args = parse_args()
    register_custom_modules()

    model = YOLO(args.weights)
    model.predict(
        source=args.source,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        save=True,
        save_txt=False,
        project=args.project,
        name=args.name,
        exist_ok=True,
    )
    print(f"[predict] 结果保存在 {Path(args.project) / args.name}")


if __name__ == "__main__":
    main()
