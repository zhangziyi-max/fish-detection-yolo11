# -*- coding: utf-8 -*-
"""把归档的复评 JSON 整理成对比图，并派生 F1。

数据口径
--------
`results/all_metrics_eval.json` 是 21 组候选模型在同一验证集、同一复评口径下
离线评测得到的归档原始数据。这些候选权重（除主线 `weights/exp28_best.pt` 外）
未随仓库发布，因此本脚本**不重新评测模型**，只对归档 JSON 做：

  1. 派生 F1 = 2PR / (P + R)
  2. 生成主对比图与消融对比图到 `results/figures/`
  3. 在终端打印派生后的指标表，供与 README / comparison.md 核对

若要在本机对发布权重重新跑一次评测，使用 `scripts/evaluate.py`。

示例：
    python scripts/export_results.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
JSON_PATH = ROOT / "results" / "all_metrics_eval.json"
FIG_DIR = ROOT / "results" / "figures"

# 指标顺序与图上显示名（英文，避免无中文字体环境下乱码）
METRICS = ["P", "R", "mAP50", "mAP5095", "F1"]
METRIC_LABEL = {
    "P": "Precision",
    "R": "Recall",
    "mAP50": "mAP50",
    "mAP5095": "mAP50-95",
    "F1": "F1",
}

# 主对比图选取的归档条目 -> 图上短名
MAIN_PICKS = [
    ("官方640", "YOLO11n @640", "#9aa0a6"),
    ("官方960", "YOLO11n @960", "#5f6368"),
    ("P2+HFCEv2（主线）", "Ours (P2+HFCEv2)", "#e8710a"),
]

# 消融图选取的归档条目 -> 图上短名
ABLATION_PICKS = [
    ("官方960", "Baseline @960", "#9aa0a6"),
    ("Exp33 无P2", "w/o P2", "#9ecae1"),
    ("P2-only", "P2 only", "#3182bd"),
    ("P2+HFCEv2（主线）", "Ours", "#e8710a"),
]


def f1_of(p: float, r: float) -> float:
    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0


def load_records() -> dict:
    data = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    records = {}
    for item in data:
        rec = dict(item)
        rec["F1"] = f1_of(float(item["P"]), float(item["R"]))
        records[item["name"]] = rec
    return records


def plot_group(records: dict, picks: list, title: str, out_name: str) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    x = np.arange(len(METRICS))
    n = len(picks)
    width = 0.8 / n

    for i, (key, label, color) in enumerate(picks):
        rec = records.get(key)
        if rec is None:
            print(f"[warn] 归档 JSON 中找不到条目: {key}，已跳过")
            continue
        vals = [float(rec[m]) for m in METRICS]
        offset = (i - (n - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width, label=label, color=color)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels([METRIC_LABEL[m] for m in METRICS])
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    fig.tight_layout()

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / out_name
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[export] 已写出 {out.relative_to(ROOT)}")


def print_table(records: dict, picks: list) -> None:
    header = " | ".join(["model"] + [METRIC_LABEL[m] for m in METRICS])
    print("\n" + header)
    print("-" * len(header))
    for key, label, _ in picks:
        rec = records.get(key)
        if rec is None:
            continue
        row = [label] + [f"{rec[m]:.5f}" for m in METRICS]
        print(" | ".join(row))


def main() -> None:
    records = load_records()
    print(f"[export] 载入 {len(records)} 组归档记录: {JSON_PATH.relative_to(ROOT)}")

    print_table(records, MAIN_PICKS)
    plot_group(records, MAIN_PICKS, "Main comparison on DeepFish valid",
               "main_comparison.png")

    print_table(records, ABLATION_PICKS)
    plot_group(records, ABLATION_PICKS, "Ablation: P2 branch and HFCEv2",
               "ablation.png")

    # 主线 F1 与归档口径核对（README 记录为 0.95050，允许 ±0.0001 误差）
    main = records["P2+HFCEv2（主线）"]
    if abs(main["F1"] - 0.95050) > 1e-4:
        print(f"[warn] 主线派生 F1={main['F1']:.5f} 与归档 0.95050 偏差较大，请核对")
    print("\n[export] 完成")


if __name__ == "__main__":
    sys.exit(main())
