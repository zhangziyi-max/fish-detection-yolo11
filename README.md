# Fish Detection — YOLO11n + P2 Head + HFCEv2

![license](https://img.shields.io/badge/License-AGPL--3.0-blue)
![python](https://img.shields.io/badge/Python-3.14-3776AB)
![ultralytics](https://img.shields.io/badge/ultralytics-8.4.155-2EA44F)
![params](https://img.shields.io/badge/params-2.67M-orange)

在 DeepFish 单类鱼体检测数据集上，为 YOLO11n 增加一条 P2 高分辨率检测分支，并在该分支特征进入检测头之前插入轻量空间自适应高频增强模块 HFCEv2。统一 100 轮、960 输入口径下，Precision / Recall / mAP50 / F1 相对官方 YOLO11n@960 基线方向为正，但增益幅度在重复训练噪声量级；参数量增加约 3.1%。代价是 P2 高分辨率特征图使单图延迟约翻倍，mAP50-95 未超过基线（详见第 7 节）。

> 本项目基于 [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) 实现，遵循 AGPL-3.0。

---

## 1. 结果

统一评估口径：同一个 909 张验证集、`imgsz=960`、`conf=0.001`、`NMS IoU=0.7`、100 轮训练、AdamW `lr0=0.002`、`seed=0`。

| 模型 | Precision | Recall | mAP50 | mAP50-95 | F1 | 延迟 (ms/图) | 参数量 |
|---|---:|---:|---:|---:|---:|---:|---:|
| YOLO11n @640 | 94.39 | 92.14 | 96.75 | 63.45 | — | 6.69 | 2.59 M |
| YOLO11n @960（基线） | 94.93 | 94.50 | 97.91 | **65.85** | 94.71 | 6.46 | 2.59 M |
| **本模型（P2 + HFCEv2）** | **95.26** | **94.84** | **98.12** | 65.45 | **95.05** | 12.88 | 2.67 M |

- 相对 960 基线：P **+0.33pp**、R **+0.34pp**、mAP50 **+0.21pp**、F1 **+0.34pp**
- mAP50-95 为 **−0.40pp**，落在同配置重复训练观测到的噪声底（0.62pp）以内
- 延迟是基线的约 2 倍，来源是 P2 分支的高分辨率特征图（stride 4，960 输入下为 160×160），这是本方法真实的代价

### 消融对比

同一验证集、同一复评口径下，逐模块拆分：

| 配置 | P | R | mAP50 | mAP50-95 | F1 | 延迟 ms | 参数量 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 官方 YOLO11n @960 基线 | 94.93 | 94.50 | 97.91 | **65.85** | 94.71 | 6.46 | 2.59 M |
| 无 P2（主干侧 HFCEv2） | 94.81 | 94.19 | 97.57 | 65.56 | 94.50 | 7.46 | 2.60 M |
| P2-only（P2 分支，无 HFCEv2） | 95.35 | 94.00 | 98.06 | 65.49 | 94.67 | 10.75 | 2.67 M |
| **本模型（P2 + HFCEv2）** | **95.26** | **94.84** | **98.12** | 65.45 | **95.05** | 12.88 | 2.67 M |

读法：P2 分支主要把小目标 mAP50 抬上去；HFCEv2 在 P2 基础上补回召回与 F1；两者叠加后 mAP50-95 仍未超过基线。完整 21 组复评数据见 `results/all_metrics_eval.json`。

![主对比](results/figures/main_comparison.png)

![消融对比](results/figures/ablation.png)

### 评估曲线与混淆矩阵

统一口径（909 张验证集、imgsz 960、conf 0.001、NMS IoU 0.7）下：

| PR 曲线 | F1-置信度曲线 | 归一化混淆矩阵 |
|---|---|---|
| ![PR](results/figures/val_PR_curve.png) | ![F1](results/figures/val_F1_curve.png) | ![CM](results/figures/val_confusion_matrix_norm.png) |

### 样本对照（左：标注真值，右：模型预测）

| 标注真值 | 模型预测 |
|---|---|
| ![GT](results/figures/cases_gt.jpg) | ![Pred](results/figures/cases_pred.jpg) |

> 对照图可见：大部分鱼体被检出；少数被枝条遮挡、目标过小的样本置信度偏低或漏检，与第 6 节误差诊断一致。

![检测示例](samples/example_detection.jpg)

> 上图为验证集样本检测结果（原图见 `samples/example_source.jpg`），蓝色框为模型输出，标签后为置信度。

---

## 2. 方法

```
输入 960×960
   │
   ├─ Backbone (官方 YOLO11n) ─────────────────────┐
   │                                               │
   ├─ Neck: P2/4 ← upsample(→P3/8) ← upsample(→P4/16)
   │        │
   │        └─ HFCEv2 (32ch) ──┐
   │                                  │
   └─ Detect Head ← [P2, P3, P4, P5] ─┘
```

### 2.1 P2 检测分支

官方 YOLO11n 的三个检测尺度是 P3/P4/P5（stride 8/16/32）。在 960 输入下，小于 32px 的目标在 P3 上仅占 4 个格子以内，特征表达不足。本项目把颈部再上采样一级，接出一条 stride 4、160×160 的 P2 分支，让 <32px 目标有专属的高分辨率层。

### 2.2 HFCEv2

放在 P2 特征进入检测头之前，约 20K 参数，结构为：

1. **多尺度高频残差**：`hf_k = x − AvgPool_k(x)`，`k ∈ {3,5,7}`，并行估计三种尺度的低频背景
2. **高频融合**：三支 concat 后 1×1 卷积压到 32 通道
3. **空间门控**：由高频幅值先验 `sigmoid(conv3x3(|hf|))` 生成 `(b,1,h,w)` 权重，真实边缘处激活、平滑背景处抑制
4. **通道门控**：全局池化后回归 `alpha_c / gamma / beta` 三组参数，分别控制高频注入强度、对比度增益、色彩偏置
5. **融合**：`out = x + alpha_map·alpha_c·hf + (γ−1)(x−μ) + βμ`

设计动机来自误差诊断：早期的全局门控方案用整图单一标量控制增强强度，会把模糊背景的伪边缘一并放大，导致 Precision 下降 1.18pp；这里的空间门控改为只在真实边缘处增强、平滑背景处抑制，正是针对这一问题的修复。

---

## 3. 快速开始

```bash
git clone https://github.com/zhangziyi-max/fish-detection-yolo11.git
cd fish-detection-yolo11
pip install -r requirements.txt
```

### 实测环境

| 组件 | 版本 |
|---|---|
| Python | 3.14.2 |
| torch / torchvision | 2.14.0+cu126 / 0.29.0+cu126 |
| ultralytics | 8.4.155 |
| numpy / opencv-python | 2.5.2 / 5.0.0 |
| matplotlib | 3.11.2 |
| 测试设备 | RTX 3050 Laptop 4GB |

先跑自检，确认自定义模块注入成功、模型能正确构建（约 5 秒，不需要数据集）：

```bash
python scripts/verify_setup.py
# 期望输出: 模型层数 31 / 参数量 2,671,237
```

训练：

```bash
python scripts/train.py \
    --data datasets/deepfish/data.yaml \
    --weights yolo11n.pt \
    --epochs 100 --imgsz 960 --batch 4 --seed 0
```

评估：

```bash
python scripts/evaluate.py --data datasets/deepfish/data.yaml --save-json
```

生成结果图（两种，均可重复执行）：

```bash
# 由归档复评 JSON 生成主对比 / 消融柱状图（不需要数据集）
python scripts/export_results.py

# 在验证集上重跑评估，归集 PR / F1 曲线、混淆矩阵、样本对照图
python scripts/plot_curves.py --data datasets/deepfish/data.yaml
```

推理（单图 / 文件夹 / 视频）：

```bash
python scripts/predict.py --source samples/example_source.jpg --conf 0.25
```

本项目已提供训练好的权重 `weights/exp28_best.pt`，可直接用于评估和推理。

---

## 4. 数据集

[DeepFish](https://arxiv.org/abs/2004.12426)（Jalal et al.）单类鱼体检测数据集：

| 划分 | 图片 | 实例 |
|---|---:|---:|
| train | 3,596 | — |
| valid | 909 | 3,029 |

数据不入库。按下列结构放置后，把 `data.yaml` 的 `path` 改成实际路径即可：

```
datasets/deepfish/
├── data.yaml
├── images/
│   ├── train/
│   └── valid/
└── labels/
    ├── train/
    └── valid/
```

按 960 输入尺度折算，目标尺寸分布为：`<16px 2.53% / 16–32px 24.52% / 32–64px 31.51% / ≥64px 41.44%`。

---

## 5. 项目结构

```
fish-detection-yolo11/
├── configs/
│   └── exp28_p2_hfcev2.yaml      # 主线结构：P2 + HFCEv2 + 四尺度 Detect
├── src/
│   ├── hfcev2.py                 # HFCEv2 模块实现
│   └── registry.py               # 注入 ultralytics 模块命名空间
├── scripts/
│   ├── train.py                  # 训练入口
│   ├── evaluate.py               # P/R/mAP50/mAP50-95/F1 输出，可落盘 JSON
│   ├── predict.py                # 推理与可视化
│   ├── verify_setup.py           # 环境自检（不训练）
│   ├── export_results.py         # 归档 JSON → 主对比 / 消融柱状图
│   └── plot_curves.py             # 验证集评估 → PR/F1 曲线、混淆矩阵、样本对照
├── weights/
│   └── exp28_best.pt             # 训练好的权重
├── samples/
│   ├── example_source.jpg        # 示例原图
│   └── example_detection.jpg     # 示例检测结果
├── results/
│   ├── all_metrics_eval.json     # 21 个模型统一口径复评原始数据
│   ├── comparison.md             # 对比表
│   ├── figures/                  # README 展示图（对比 / 曲线 / 混淆矩阵 / 对照）
│   └── diagnostics/              # 五份误差诊断报告
├── docs/
│   ├── negative-results.md       # 20 个失败实验与机制归因
│   └── notes/                    # 关键实验完整记录（存档保留内部实验编号，仅作溯源）
├── requirements.txt
├── LICENSE                       # AGPL-3.0
└── README.md
```

### 关于 `registry.py`

Ultralytics 的 `parse_model` 通过 `globals()[模块名]` 解析 yaml 里的层名，所以自定义层必须在建模前注入 `ultralytics.nn.tasks` 的命名空间，否则会抛 `NameError`。`register_custom_modules()` 做的就是这件事。

另外，部分本地安装的 ultralytics 会被手工 patch（在模块白名单里直接写入额外层名），这种情况下建图会因为没有注册这些名字而崩溃。`registry.py` 会用空壳类补齐这些名字，使同一份代码在官方版与被 patch 过的安装上都能跑通。占位类只参与 `is` 比较，不会被实例化。

权重 checkpoint 的 pickle 记录的是训练时的模块名 `hfcev2_modules`，`register_custom_modules()` 会把该模块别名一并挂到 `sys.modules`，因此 `weights/exp28_best.pt` 可以直接反序列化加载，不需要额外改包名。

---

## 6. 误差诊断

诊断重点放在指标受限的原因上。五份报告在 `results/diagnostics/`：

| 报告 | 回答的问题 | 关键数字 |
|---|---|---|
| `error_profile_exp28.txt` | 漏检和误检具体长什么样 | 召回 95.94%；123 个漏检中 76.4% 是"框对了但分数不够"；FP/TP = 0.071 |
| `ap_under_label_jitter.txt` | 标注抖动对指标影响多大 | σ=1.0px 使 mAP50-95 **−2.56pp**，AP75 **−4.99pp** |
| `dfl_and_noise_probe.md` | DFL 是否存在量化瓶颈 | 输出为连续期望，P2 上最小可分辨变化 0.28px |
| `negative_fp_probe.txt` | 纯背景图上的误检率 | FP/图 **0.024**，仅 2.2% 的背景图有误检 |
| `docs/negative-results.md` | 哪些改动无效、为什么无效 | 20 个实验，逐项机制归因 |

其中最有说服力的一条是标注抖动诊断：模型与基线的 mAP50-95 只差 0.40pp，而 1 像素的标注抖动就能造成 2.56pp 的波动。这说明在这份数据上继续追 mAP50-95 的收益已经低于测量噪声，因此实验重心转向了 P/R/mAP50/F1 与工程可用性。

---

## 7. 已知局限

- **延迟翻倍**：P2 分支贡献了主要计算量，实时场景下需要权衡；本项目未做 TensorRT/ONNX 部署优化
- **mAP50-95 未超过基线**：差 0.40pp，在噪声底内，但确实没有正增益
- **单类、单数据集**：DeepFish 只有一个 `fish` 类别，跨域（不同水域、不同鱼种）泛化未验证
- **未做端到端导出验证**：`weights/exp28_best.pt` 仅在 PyTorch 前向路径上验证

---

## 8. 常见问题（FAQ）

**加载权重时报 `ModuleNotFoundError: hfcev2_modules`**

脚本入口都已先调用 `register_custom_modules()`。若在自己的代码里直接 `YOLO("weights/exp28_best.pt")`，需要先 `from src.registry import register_custom_modules; register_custom_modules()`，否则 pickle 反序列化找不到模块别名。

**建图时报 `NameError: HFCEv2`**

同上：自定义层必须在建模前注入 ultralytics 命名空间。先注册，再 `YOLO("configs/exp28_p2_hfcev2.yaml")`。

**CUDA out of memory**

4GB 显存下把 `--batch` 降到 1，或用 `--device cpu`；960 输入叠加 P2 高分辨率分支，显存占用本身偏高。

**Windows 上 dataloader 卡死**

脚本已固定 `workers=0`，不要自行调高；Windows 多进程 dataloader 容易挂起。

**ultralytics 版本报错 / API 对不上**

保持 `requirements.txt` 的 8.4.x 区间（实测 8.4.155）；8.4.204 之后存在 API 变更。

**复评指标和 README 对不上**

确认口径一致：`imgsz=960`、`conf=0.001`、NMS IoU 0.7、同一 valid 划分；不要把训练日志里的最佳峰值当作复评指标。

**数据集路径怎么配**

把 `datasets/deepfish/data.yaml` 的 `path` 指向本地 Deepfish 根目录（含 `images/`、`labels/`）；数据集本身不入库。

---

## 9. 许可与致谢

本项目基于 [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)，遵循 **AGPL-3.0** 许可，完整文本见 `LICENSE`。任何基于本项目的衍生作品同样需要以 AGPL-3.0 开源。

数据集 DeepFish 的版权与许可归其原作者所有，本仓库不再分发数据。
