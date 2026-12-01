# -*- coding: utf-8 -*-
"""验证集评估入口，输出 P / R / mAP50 / mAP50-95 / F1。

示例：
    python scripts/evaluate.py --data datasets/deepfish/data.yaml \
        --weights weights/exp28_best.pt --save-json
"""
import argparse
import json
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
    p.add_argument("--save-json", action="store_true",
                   help="把指标写入 results/eval_latest.json")
    args = p.parse_args()

    if args.imgsz <= 0 or args.batch <= 0:
        raise SystemExit("--imgsz 和 --batch 必须为正整数")
    if not (0.0 < args.conf < 1.0):
        raise SystemExit("--conf 必须落在 (0, 1)")
    if not (0.0 < args.iou <= 1.0):
        raise SystemExit("--iou 必须落在 (0, 1]")
    return args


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
    # metrics.speed 单位为 ms/图，取推理环节
    infer_ms = float(m.speed.get("inference", 0.0))

    result = {
        "P": round(p, 5),
        "R": round(r, 5),
        "mAP50": round(float(b.map50), 5),
        "mAP5095": round(float(b.map), 5),
        "F1": round(f1, 5),
        "infer_ms": round(infer_ms, 2),
        "imgsz": args.imgsz,
        "conf": args.conf,
        "iou": args.iou,
    }

    print("=" * 44)
    print(f"Precision    {result['P']:.5f}")
    print(f"Recall       {result['R']:.5f}")
    print(f"mAP50        {result['mAP50']:.5f}")
    print(f"mAP50-95     {result['mAP5095']:.5f}")
    print(f"F1           {result['F1']:.5f}")
    print(f"推理延迟     {result['infer_ms']:.2f} ms/图")
    print("=" * 44)

    if args.save_json:
        out = ROOT / "results" / "eval_latest.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        print(f"[evaluate] 指标已写入 {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
