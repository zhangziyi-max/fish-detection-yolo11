# -*- coding: utf-8 -*-
"""HFCEv2: 空间自适应高频-对比度双重增强模块。

设计要点:
  1) 空间门控: 由高频幅值先验引导 alpha_map (b,1,h,w),
     sigmoid(conv3x3(|hf| 均值幅值)) —— 真实目标边缘处≈1(增强),
     平滑背景/伪纹理处≈0(不增强), 压误检同时保留小目标增益
  2) 多尺度高频: AvgPool3/5/7 并行低频估计 -> 三支高频 concat -> 1x1 融合,
     对小目标与中目标自适应
  3) 通道门控: alpha_c(高频注入强度) + gamma(对比度增益 1~2) + beta(色彩偏置)

轻量: ~20K 参数, 端到端与检测损失联合训练, 检测头损失保持官方不变。
"""
import torch
import torch.nn as nn
from ultralytics.nn.modules.conv import Conv


class HFCEv2(nn.Module):
    """空间自适应高频-对比度双重增强 (v2)

    结构:
      hf_k = x - AvgPool_k(x), k in {3,5,7}   # 多尺度高频残差
      hf_enh = Conv1x1(concat(hf_3,hf_5,hf_7)) # 多尺度高频融合
      alpha_map = Sigmoid(Conv3x3(|hf_enh| 空间均值幅值))  # 空间门控(边缘先验)
      [alpha_c, gamma, beta] = 通道门控(x)     # 全局强度/对比度/色彩
      gamma = 1 + gamma                        # (1,2)
      out = x + alpha_map * alpha_c * hf_enh + (gamma-1)*(x-mean_c) + beta*mean_c
    """

    def __init__(self, c1, c2, k=3, s=1, p=None, g=1, act=True):
        super().__init__()
        self.c2 = c2
        # 1) 多尺度低频背景估计: 3/5/7 核, 保尺寸
        self.pools = nn.ModuleList(
            [nn.AvgPool2d(ks, stride=1, padding=ks // 2) for ks in (3, 5, 7)]
        )
        # 2) 多尺度高频融合: concat(3*c1) -> 1x1 -> c2
        self.hf_fuse = Conv(c1 * 3, c2, 1, 1, g=g, act=act)
        # 3) 空间门控: 高频幅值先验 -> (b,1,h,w)
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(1, 8, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(8, 1, 3, 1, 1),
            nn.Sigmoid(),
        )
        # 4) 通道门控: alpha_c(高频注入), gamma(对比度增益), beta(色彩偏置)
        hidden = max(c1 // 8, 8)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c1, hidden, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, c2 * 3, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        c2 = self.c2
        # 多尺度高频残差: 原特征 - 多尺度低频背景 (珊瑚/海草等低频纹理被抑制)
        hfs = [x - p(x) for p in self.pools]      # 3 x (b,c1,h,w)
        hf_enh = self.hf_fuse(torch.cat(hfs, 1))  # (b,c2,h,w)
        # 空间门控: 高频幅值先验 (真实边缘处激活, 平滑背景抑制)
        amp = hf_enh.abs().mean(dim=1, keepdim=True)   # (b,1,h,w)
        alpha_map = self.spatial_gate(amp)             # (b,1,h,w) in (0,1)
        # 通道门控
        g = self.gate(x)                               # (b,3*c2,1,1)
        alpha_c, gamma, beta = g[:, :c2], g[:, c2:2 * c2], g[:, 2 * c2:]
        gamma = 1.0 + gamma                            # (1,2)
        # 对比度-色彩修正
        mean_c = x.mean(dim=(2, 3), keepdim=True)
        contrast = (gamma - 1.0) * (x - mean_c) + beta * mean_c
        # 空间自适应融合
        return x + alpha_map * alpha_c * hf_enh + contrast
