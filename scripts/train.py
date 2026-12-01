# -*- coding: utf-8 -*-
"""训练入口。

示例：
    python scripts/train.py --data datasets/deepfish/data.yaml --epochs 100
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.registry import register_custom_modules

from ultralytics import YOLO


def parse_args():
    p = argparse.ArgumentParser(description="Train YOLO11n + P2 + HFCEv2")
    p.add_argument("--data", required=True, help="数据集 data.yaml 路径")
    p.add_argument("--config", default=str(ROOT / "configs" / "exp28_p2_hfcev2.yaml"),
                   help="模型结构 yaml")
    p.add_argument("--weights", default="yolo11n.pt",
                   help="预训练权重；留空字符串则随机初始化")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--optimizer", default="AdamW", help="优化器，与记录口径一致")
    p.add_argument("--lr0", type=float, default=0.002, help="初始学习率")
    p.add_argument("--device", default="0", help="GPU 编号，'cpu' 表示用 CPU")
    p.add_argument("--project", default="runs")
    p.add_argument("--name", default="exp28")
    args = p.parse_args()

    if args.epochs <= 0 or args.imgsz <= 0 or args.batch <= 0:
        raise SystemExit("--epochs / --imgsz / --batch 必须为正整数")
    if args.lr0 <= 0:
        raise SystemExit("--lr0 必须大于 0")
    return args


def main():
    args = parse_args()
    register_custom_modules(verbose=True)

    model = YOLO(args.config)

    if args.weights:
        w = Path(args.weights)
        if w.exists():
            model.load(str(w))
            print(f"[train] 已加载预训练权重: {w}")
        else:
            print(f"[train] 警告: 找不到 {w}，将使用随机初始化。"
                  f"建议先下载官方 yolo11n.pt 以获得可复现结果。")

    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        seed=args.seed,
        optimizer=args.optimizer,
        lr0=args.lr0,
        device=args.device,
        workers=0,          # Windows 上多进程 dataloader 容易卡死
        project=args.project,
        name=args.name,
        exist_ok=True,
        pretrained=False,   # 权重已由 model.load() 注入
    )


if __name__ == "__main__":
    main()
