# -*- coding: utf-8 -*-
"""环境自检：确认自定义模块注册成功、模型能正确构建。

不训练、不需要数据集，几秒内跑完。用于 clone 后第一步验证。

    python scripts/verify_setup.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.registry import register_custom_modules

names = register_custom_modules(verbose=True)

from ultralytics import YOLO

CFG = ROOT / "configs" / "exp28_p2_hfcev2.yaml"

model = YOLO(str(CFG))
n_params = sum(p.numel() for p in model.model.parameters())
n_layers = len(model.model.model)

print("=" * 50)
print(f"已注册自定义模块 : {names}")
print(f"模型层数         : {n_layers}")
print(f"参数量           : {n_params:,}")
print("=" * 50)

# Exp28 归档记录的参数量为 2,671,237，允许极小误差
assert 2_600_000 < n_params < 2_750_000, f"参数量异常: {n_params}"
assert n_layers == 31, f"层数异常: {n_layers}"
print("OK: 结构自检通过，参数量与 Exp28 归档一致")
