# -*- coding: utf-8 -*-
"""验证集评估入口，输出 P / R / mAP50 / mAP50-95 / F1。

示例：
    python scripts/evaluate.py --data datasets/deepfish/data.yaml \
        --weights weights/exp28_best.pt
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.registry import register_custom_modules

from ultralytics import YOLO


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate detection metrics")
    p.add_argument("--data", required=True)
    p.add_argument("--weights", default=str(ROOT / "weights" / "exp28_best.pt"))
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--conf", type=float, default=0.001,
                   help="评估时保留低分框，以获得完整 PR 曲线")
    p.add_argument("--iou", type=float, default=0.7, help="NMS IoU")
    p.add_argument("--device", default="0")
    return p.parse_args()


def main():
    args = parse_args()
    register_custom_modules()

    model = YOLO(args.weights)
    m = model.val(
        data=args.data,
        imgsz=args.imgsz,
        batch=args.batch,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        workers=0,
        plots=True,
    )

    b = m.box
    p = float(b.mp)
    r = float(b.mr)
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0

    print("=" * 44)
    print(f"Precision    {p:.5f}")
    print(f"Recall       {r:.5f}")
    print(f"mAP50        {float(b.map50):.5f}")
    print(f"mAP50-95     {float(b.map):.5f}")
    print(f"F1           {f1:.5f}")
    print("=" * 44)


if __name__ == "__main__":
    main()
