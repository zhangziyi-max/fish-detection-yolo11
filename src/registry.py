# -*- coding: utf-8 -*-
"""把自研模块注入 ultralytics 的模块命名空间。

背景
----
ultralytics 的 `parse_model` 解析 yaml 时走这条链：

    nn. -> torch.nn / torchvision.ops. -> 否则 globals()[模块名]

也就是说 yaml 里写的层名必须在 `ultralytics.nn.tasks` 的全局命名空间里存在，
否则会直接抛 NameError。所以自定义层不能只是定义在某个 py 文件里，
必须在建模前注入进去。

兼容性
------
部分本地安装的 ultralytics 被手工 patch 过（在 parse_model 的模块白名单里
直接写入了 SPDConv / SE / C3k2_HF 等名字）。这种安装在没有注册这些名字时
会在建图阶段抛 NameError。下面的 `_fill_placeholders` 会用空壳类补齐缺失的
名字，使同一份代码在官方 ultralytics 与被 patch 过的安装上都能建图。
占位类只参与 `is` 身份比较，不会被实例化，因此不影响任何真实结构。

用法
----
    from src.registry import register_custom_modules
    register_custom_modules()
    from ultralytics import YOLO
    model = YOLO("configs/exp28_p2_hfcev2.yaml")
"""

import sys
import types

import torch.nn as nn
from ultralytics.nn import tasks

from .hfcev2 import HFCEv2, DetectRM32


CUSTOM_MODULES = {
    "HFCEv2": HFCEv2,
    "DetectRM32": DetectRM32,
}

# 权重 checkpoint 里 pickle 记录的模块路径。
# 训练时自研模块以 `hfcev2_modules` 这个模块名导出，因此 `exp28_best.pt`
# 反序列化时会按 `sys.modules["hfcev2_modules"]` 查找 `HFCEv2`；不补这个
# 别名，别人 clone 后直接加载权重会报 `ModuleNotFoundError: hfcev2_modules`。
_PICKLE_MODULE_NAME = "hfcev2_modules"

# 被 patch 过的 ultralytics 会在 parse_model 里按名字引用这些模块。
# 这里只补空壳，确保建图阶段不会因为缺少名字而崩溃。
_PATCH_COMPAT_NAMES = (
    "SPDConv",
    "SE",
    "C3k2_HF",
    "C3k2_HF_v2",
    "CARAFE",
    "EnhancedSPPF",
    "BiFPN_W",
    "ASFF_Detect",
)


def _fill_placeholders(verbose: bool = False):
    for name in _PATCH_COMPAT_NAMES:
        if not hasattr(tasks, name):
            setattr(tasks, name, type(name, (nn.Module,), {}))
            if verbose:
                print(f"[registry] {name} -> 占位类（兼容被 patch 的 ultralytics）")


def _register_pickle_alias():
    """把自研类挂到 checkpoint 记录的 `hfcev2_modules` 模块名下。"""
    mod = sys.modules.get(_PICKLE_MODULE_NAME)
    if mod is None:
        mod = types.ModuleType(_PICKLE_MODULE_NAME)
        sys.modules[_PICKLE_MODULE_NAME] = mod
    mod.HFCEv2 = HFCEv2
    mod.DetectRM32 = DetectRM32


def register_custom_modules(verbose: bool = False):
    """注入自研模块并补齐兼容占位，返回已注册的自研模块名列表。"""
    _fill_placeholders(verbose=verbose)
    _register_pickle_alias()
    for name, cls in CUSTOM_MODULES.items():
        setattr(tasks, name, cls)
        if verbose:
            print(f"[registry] {name} -> ultralytics.nn.tasks")
    return list(CUSTOM_MODULES)
