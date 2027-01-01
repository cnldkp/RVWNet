import os
from typing import Optional, Sequence, Tuple

import cv2
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_scatter
from matplotlib import pyplot as plt, cm
from mmcv.cnn import (ConvModule, build_activation_layer, build_conv_layer,
                      build_norm_layer)
from mmcv.ops import DeformConv2dPack
from mmdet3d.registry import MODELS
from mmdet3d.utils import ConfigType, OptConfigType, OptMultiConfig
from mmengine.model import BaseModule
from torch import Tensor
import sys
from .frequency_fusion import FreqFusion
from .msfn_fusion import MSFNFusion
from .mask_aware_wavelet import MaskAwareWaveletRefinement
from .spatial_mamba import SpatialMamba3
from .frequency_context import OccupancyAwareFrequencyContext
from .anisotropic_wavelet import AnisotropicWaveletContext
from .dynamic_coordinate_sampler import DynamicCoordinateSampler




class GeometricFeatureEncoder(nn.Module):
    """从点级深度提取几何先验（深度、距离梯度、平面性）"""
    def __init__(self, hidden_dim=64):
        super().__init__()
        self.hidden_dim = hidden_dim
        # 深度梯度编码器
        self.depth_grad_encoder = nn.Sequential(
            nn.Linear(1, hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1, bias=False),
            nn.Sigmoid()  # 输出[0,1]的梯度权重
        )
        # 法向量估计器
        self.normal_encoder = nn.Sequential(
            nn.Linear(1, hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 3, bias=False),
            nn.Tanh()  # 输出[-1,1]的法向量
        )

    def forward(self, depth, pts_coors=None):
        """
        depth: (N, 1) 点级深度
        pts_coors: (N, 3) 点坐标，可选
        return: geom_feats (N, hidden_dim+4)
        """
        # 1) 深度梯度（近/中/远的分层权重）
        depth_norm = torch.clamp(depth / 100, 0, 1)  # 归一化到[0,1]
        depth_grad = self.depth_grad_encoder(depth_norm)  # (N, 1)

        # 2) 估计法向量（用深度推断点云局部法向量）
        normal = self.normal_encoder(depth_norm)  # (N, 3)

        # 3) 平面性（法向量的一致性）
        planarity = torch.abs(normal).mean(dim=1, keepdim=True)  # (N, 1)

        # 级联所有几何特征
        geom_feats = torch.cat([depth_norm, depth_grad, normal, planarity], dim=1)  # (N, 6)
        return geom_feats



class CoordinateAttention(nn.Module):
    """坐标注意力模块 — 沿水平和垂直方向分别编码空间信息。

    核心思路来自 MPCNet / Hou et al. (CVPR 2021)：
    - 将通道注意力分解为两个一维方向编码（水平 + 垂直）
    - 捕获长距离空间依赖的同时保留精确的位置信息
    - 对点云分割中的细小物体和稀疏类别尤为关键

    Args:
        channels: 输入/输出通道数
        reduction: 中间通道的缩减率
    """
    def __init__(self, channels: int, reduction: int = 32):
        super().__init__()
        # 沿 H 和 W 方向分别做自适应平均池化
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))   # (B, C, H, 1)
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))   # (B, C, 1, W)

        hidden = max(8, channels // reduction)

        # 共享的 1×1 卷积 — 融合 H 和 W 方向的信息
        self.shared_conv = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
        )
        # 分别生成 H 和 W 方向的注意力权重
        self.conv_h = nn.Conv2d(hidden, channels, kernel_size=1)
        self.conv_w = nn.Conv2d(hidden, channels, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: Tensor) -> Tensor:
        _, _, h, w = x.shape

        # 1) 沿两个方向分别编码
        x_h = self.pool_h(x)                       # (B, C, H, 1)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)   # (B, C, W, 1)

        # 2) 拼接后共享卷积交互
        y = torch.cat([x_h, x_w], dim=2)           # (B, C, H+W, 1)
        y = self.shared_conv(y)

        # 3) 拆分回两个方向，各自生成注意力图
        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)              # (B, C, 1, W)

        a_h = self.sigmoid(self.conv_h(x_h))        # (B, C, H, 1)
        a_w = self.sigmoid(self.conv_w(x_w))        # (B, C, 1, W)

        return x * a_h * a_w

class MPMBlock(BaseModule):
    """基于 MPCNet 多尺度感知模块 (MPM) 的深度感知残差块。

    核心改进（相比原 BasicBlock）：
    1. 通道分割 — 将输入通道等分为 4 组，每组用不同感受野的卷积核处理
       - 3×3：捕捉局部细节（细杆、薄壁、小物体边缘）
       - 5×5：中等上下文（物体与背景的过渡区域）
       - 7×7(d=1)：大范围上下文（标准感受野）
       - 7×7(d=2)：超大范围上下文（空洞卷积，感受野≈13×13，
         对远距离稀疏目标更有效）
    2. 空间自适应感受野选择 — 双路径（全局+空间）生成逐位置分支权重图
       (B,4,H,W)，替代原有的全局均匀标量权重 (B,4,1,1)。
       - 全局路径：AdaptiveAvgPool2d → MLP，感知场景级距离/稀疏度分布
       - 空间路径：1×1降维 → 5×5 depthwise 空间交互 → 1×1 投影，
         保持分辨率感知逐位置内容差异（细节 vs 平坦区）
       - 可学习融合系数 α 平衡两条路径，训练初期 α≈0.5 等权融合
       使路面等大面积区域自动偏向大感受野、细小物体边缘自动偏向小感受野
    3. 参数量可控 — 通道分割使每组只需 1/4 通道，双路径权重模块约
       ~4.5K 参数（inplanes=128 时），其中空间路径 depthwise conv 仅 225 参数

    适用场景：室外点云语义分割中细小物体和点数稀疏类别的分割
    """
    def __init__(self,
                 inplanes: int,
                 planes: int,
                 stride: int = 1,
                 dilation: int = 1,
                 downsample: Optional[nn.Module] = None,
                 conv_cfg: OptConfigType = None,
                 norm_cfg: ConfigType = dict(type='BN'),
                 act_cfg: ConfigType = dict(type='LeakyReLU'),
                 init_cfg: OptMultiConfig = None) -> None:
        super().__init__(init_cfg)

        # 通道数必须能被 4 整除（MPM 通道分割的前提）
        assert inplanes % 4 == 0, \
            f'MPMBlock: inplanes ({inplanes}) must be divisible by 4'
        assert planes % 4 == 0, \
            f'MPMBlock: planes ({planes}) must be divisible by 4'

        in_group = inplanes // 4
        out_group = planes // 4

        # ===== 分支 1：3×3 卷积 — 局部细节 =====
        self.branch_3x3 = nn.Sequential(
            build_conv_layer(conv_cfg, in_group, out_group, kernel_size=3,
                             stride=stride, padding=1, bias=False),
            build_norm_layer(norm_cfg, out_group)[1],
            build_activation_layer(act_cfg),
        )

        # ===== 分支 2：5×5 卷积 — 中等感受野 =====
        self.branch_5x5 = nn.Sequential(
            build_conv_layer(conv_cfg, in_group, out_group, kernel_size=5,
                             stride=stride, padding=2, bias=False),
            build_norm_layer(norm_cfg, out_group)[1],
            build_activation_layer(act_cfg),
        )

        # ===== 分支 3：7×7 卷积 — 大感受野（标准）=====
        self.branch_7x7 = nn.Sequential(
            build_conv_layer(conv_cfg, in_group, out_group, kernel_size=7,
                             stride=stride, padding=3, bias=False),
            build_norm_layer(norm_cfg, out_group)[1],
            build_activation_layer(act_cfg),
        )

        # ===== 分支 4：7×7 空洞卷积 — 超大感受野（d=2，感受野≈13×13）=====
        self.branch_7x7_dilated = nn.Sequential(
            build_conv_layer(conv_cfg, in_group, out_group, kernel_size=7,
                             stride=stride, padding=6, dilation=2, bias=False),
            build_norm_layer(norm_cfg, out_group)[1],
            build_activation_layer(act_cfg),
        )

        # ===== 空间自适应分支权重 — 逐位置生成感受野选择权重 =====
        # 核心创新：将全局均匀权重 (B,4,1,1) 升级为空间变化权重 (B,4,H,W)，
        # 使每个空间位置能独立选择最优感受野组合。
        #
        # 双路径设计：
        # 1. 全局路径 (Global)：AdaptiveAvgPool2d → MLP → (B,4,1,1)
        #    捕捉场景级统计先验（如"整张图以远距离为主"→全局偏向大感受野）
        # 2. 空间路径 (Spatial)：1×1降维 → 5×5 depthwise空间交互 → 1×1投影
        #    保持空间分辨率，捕捉逐位置的内容差异
        #    （如"这几个像素是杆状物边缘"→该位置偏向 3×3/5×5 小感受野）
        #
        # 设计原理：Range Image 中不同空间位置对应不同距离、不同尺度物体。
        # 路面（大面积、低纹理）→ 需要大感受野聚合上下文避免误分割；
        # 杆状物/行人/标志牌（小面积、高纹理）→ 需要小感受野保留精确边界。
        # 全局均值池化后的单一权重无法同时满足两者 → 空间自适应权重。
        weight_hidden = max(8, inplanes // 8)

        # --- 全局路径：保留场景级感知 ---
        self.weight_global = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),                               # (B, C, 1, 1)
            nn.Conv2d(inplanes, weight_hidden, 1, bias=False),     # (B, h, 1, 1)
            nn.BatchNorm2d(weight_hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(weight_hidden, 4, 1),                        # (B, 4, 1, 1)
        )

        # --- 空间路径：逐位置内容感知 ---
        # Bottleneck + Depthwise 设计保持高效率：
        #   1×1 降维：C → h，约 inplanes*weight_hidden 参数
        #   5×5 depthwise：h 组，仅 h*25 参数（h=16 时仅 400 参数）
        #   1×1 投影：h → 4，约 h*4 参数
        self.weight_spatial = nn.Sequential(
            # 通道压缩，减少后续 depthwise conv 的组数
            nn.Conv2d(inplanes, weight_hidden, 1, bias=False),     # (B, C, H, W) → (B, h, H, W)
            nn.BatchNorm2d(weight_hidden),
            nn.ReLU(inplace=True),
            # 5×5 depthwise conv：在保持空间分辨率的前提下提供足够感受野
            # 判断每个位置的局部上下文（是物体内部、边缘还是背景）
            nn.Conv2d(weight_hidden, weight_hidden, 5,
                      padding=2, groups=weight_hidden, bias=False),
            nn.BatchNorm2d(weight_hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(weight_hidden, 4, 1),                        # (B, h, H, W) → (B, 4, H, W)
        )

        # --- 可学习的全局-空间融合系数 ---
        # 初始化为 0 → sigmoid(0)=0.5 → 训练初期等权融合两条路径
        # 训练中自动收敛到最优平衡：
        #   α→1：场景均匀时（如全远距离高速公路），依赖全局先验
        #   α→0：场景复杂时（如城市混合交通），依赖空间感知
        self.weight_fusion = nn.Parameter(torch.zeros(1))

        # ===== 融合层 =====
        # 4 个分支输出 concat = planes 通道，不再额外拼接 identity
        # （去掉原来的 _concat_identity，避免 concat identity + residual add
        #   双重恒等路径导致训练不稳定）
        self.fuse_conv = nn.Sequential(
            build_conv_layer(conv_cfg, planes, planes, kernel_size=1, bias=False),
            build_norm_layer(norm_cfg, planes)[1],
        )

        self.relu = build_activation_layer(act_cfg)
        self.downsample = downsample

    def forward(self, x: Tensor) -> Tensor:
        identity = x

        # 1) 通道分割：沿 channel 维度等分为 4 组
        g1, g2, g3, g4 = torch.chunk(x, 4, dim=1)

        # 2) 多尺度并行卷积（各分支独立处理自己的通道组）
        o1 = self.branch_3x3(g1)
        o2 = self.branch_5x5(g2)
        o3 = self.branch_7x7(g3)
        o4 = self.branch_7x7_dilated(g4)

        # 3) 空间自适应感受野选择 — 双路径权重生成
        #    全局路径 (B,4,1,1)：场景级距离/稀疏度先验，感知整体分布
        #    空间路径 (B,4,H,W)：逐位置内容感知，区分细节 vs 平坦区域
        #    可学习融合系数 α ∈ [0,1] 平衡两条路径
        #    → Sigmoid 门控 → 广播乘到各分支输出
        w_global = self.weight_global(x)                     # (B, 4, 1, 1)
        w_spatial = self.weight_spatial(x)                   # (B, 4, H, W)
        alpha = torch.sigmoid(self.weight_fusion)            # 可学习融合系数 ∈ [0,1]
        dyn_weight = torch.sigmoid(
            alpha * w_global + (1 - alpha) * w_spatial
        )                                                    # (B, 4, H, W)

        w1, w2, w3, w4 = torch.chunk(dyn_weight, 4, dim=1)  # each (B, 1, H, W)

        # 若分支因 stride>1 导致输出尺寸缩小，同步下采样权重图
        # （使用 adaptive_avg_pool 保证可微且平滑）
        if o1.shape[2:] != w1.shape[2:]:
            w1 = F.adaptive_avg_pool2d(w1, o1.shape[2:])
            w2 = F.adaptive_avg_pool2d(w2, o2.shape[2:])
            w3 = F.adaptive_avg_pool2d(w3, o3.shape[2:])
            w4 = F.adaptive_avg_pool2d(w4, o4.shape[2:])

        o1 = o1 * w1
        o2 = o2 * w2
        o3 = o3 * w3
        o4 = o4 * w4

        # 4) 拼接分支输出
        fused = torch.cat([o1, o2, o3, o4], dim=1)       # (B, planes, H', W')

        # 5) 1×1 融合
        out = self.fuse_conv(fused)                       # (B, planes, H', W')

        # 6) 标准残差连接（只走 add 路径，不做 concat identity）
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        out = self.relu(out)

        return out




#TODO将伪图像划分为三个范围的距离图像，针对不同范围的距离图像设计不同的卷积核大小（例如近距离使用3x3，中距离使用5x5，远距离使用空洞卷积）来提取特征，并在融合时根据距离动态调整不同范围特征的权重，以增强模型对不同距离物体的感知能力。
class BasicBlock(BaseModule):
    def __init__(self,
                 inplanes: int,
                 planes: int,
                 stride: int = 1,
                 dilation: int = 1,
                 downsample: Optional[nn.Module] = None,
                 conv_cfg: OptConfigType = None,
                 norm_cfg: ConfigType = dict(type='BN'),
                 act_cfg: ConfigType = dict(type='LeakyReLU'),
                 init_cfg: OptMultiConfig = None) -> None:
        super(BasicBlock, self).__init__(init_cfg)

        # ===== 分支1：标准卷积 3x3 =====
        self.branch1 = nn.Sequential(
            build_conv_layer(conv_cfg, inplanes, planes, 3, stride=stride,
                             padding=1, bias=False),
            build_norm_layer(norm_cfg, planes)[1],
            build_activation_layer(act_cfg)
        )

        # ===== 分支2：大卷积 5x5 / 空洞卷积 =====
        self.branch2 = nn.Sequential(
            build_conv_layer(conv_cfg, inplanes, planes, 3, stride=stride,
                             padding=dilation*2, dilation=2, bias=False),
            build_norm_layer(norm_cfg, planes)[1],
            build_activation_layer(act_cfg)
        )

        # ===== 分支3：边缘增强（1x1降维 + 3x3）=====
        self.branch3 = nn.Sequential(
            build_conv_layer(conv_cfg, inplanes, planes, 1, stride=1, padding=0, bias=False),
            build_norm_layer(norm_cfg, planes)[1],
            build_activation_layer(act_cfg),
            build_conv_layer(conv_cfg, planes, planes, 3, stride=stride, padding=1, bias=False),
            build_norm_layer(norm_cfg, planes)[1],
            build_activation_layer(act_cfg)
        )

        # ===== 融合层 (1x1卷积融合多分支输出) =====
        self.fuse = nn.Sequential(
            build_conv_layer(conv_cfg, planes*3, planes, 1, bias=False),
            build_norm_layer(norm_cfg, planes)[1]
        )

        self.relu = build_activation_layer(act_cfg)
        self.downsample = downsample

        # self.branch1 = nn.Sequential(
        #     HorizontalCircularConv2d(inplanes, planes, kernel_size=3, stride=stride,
        #                             dilation=1, bias=False, conv_cfg=conv_cfg),
        #     build_norm_layer(norm_cfg, planes)[1],
        #     build_activation_layer(act_cfg)
        # )

        # self.branch2 = nn.Sequential(
        #     HorizontalCircularConv2d(inplanes, planes, kernel_size=3, stride=stride,
        #                             dilation=2, bias=False, conv_cfg=conv_cfg),
        #     build_norm_layer(norm_cfg, planes)[1],
        #     build_activation_layer(act_cfg)
        # )

        # self.branch3 = nn.Sequential(
        #     build_conv_layer(conv_cfg, inplanes, planes, 1, stride=1, padding=0, bias=False),
        #     build_norm_layer(norm_cfg, planes)[1],
        #     build_activation_layer(act_cfg),
        #     HorizontalCircularConv2d(planes, planes, kernel_size=3, stride=stride,
        #                             dilation=1, bias=False, conv_cfg=conv_cfg),
        #     build_norm_layer(norm_cfg, planes)[1],
        #     build_activation_layer(act_cfg)
        # )


    def forward(self, x: Tensor) -> Tensor:
        identity = x

        # 三分支并行
        out1 = self.branch1(x)
        out2 = self.branch2(x)
        out3 = self.branch3(x)

        # 拼接融合
        out = torch.cat([out1, out2, out3], dim=1)
        out = self.fuse(out)

        # 残差
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        out = self.relu(out)

        return out


class LightDepthFusion1D(nn.Module):
    def __init__(self, in_map, in_pts, out_dim, hidden_dim=64, num_heads=4):
        super().__init__()
        assert hidden_dim % num_heads == 0
        self.h = num_heads
        self.dh = hidden_dim // num_heads

        # d (N,1) -> query
        self.q_proj = nn.Linear(1, hidden_dim)

        # map/point -> K,V
        self.k_map = nn.Linear(in_map, hidden_dim)
        self.v_map = nn.Linear(in_map, hidden_dim)
        self.k_pts = nn.Linear(in_pts, hidden_dim)
        self.v_pts = nn.Linear(in_pts, hidden_dim)

        # 输出
        self.fc_out = nn.Linear(hidden_dim, out_dim)

    def _split(self, x):
        # (N, hidden) -> (N, H, dh)
        return x.view(x.size(0), self.h, self.dh)

    def _merge(self, x):
        # (N, H, dh) -> (N, hidden)
        return x.reshape(x.size(0), -1)

    def forward(self, map_feats, point_feats, depth):
        """
        map_feats   : (N, M1)
        point_feats : (N, M2)
        depth       : (N, 1)   # 每个点的深度/距离
        """
        # 投影
        Q = self._split(self.q_proj(depth))   # (N,H,dh)
        Km, Vm = self._split(self.k_map(map_feats)), self._split(self.v_map(map_feats))
        Kp, Vp = self._split(self.k_pts(point_feats)), self._split(self.v_pts(point_feats))

        # 打分
        scale = 1.0 / math.sqrt(self.dh)
        Sm = (Q * Km).sum(-1) * scale   # (N,H)
        Sp = (Q * Kp).sum(-1) * scale   # (N,H)
        weights = F.softmax(torch.stack([Sm, Sp], dim=-1), dim=-1)  # (N,H,2)

        # 融合
        fused_h = weights[...,0].unsqueeze(-1)*Vm + weights[...,1].unsqueeze(-1)*Vp
        fused = self._merge(fused_h)  # (N, hidden)

        return self.fc_out(fused), weights

# class LightDepthFusion1D(nn.Module):
#     def __init__(self, in_map, in_pts, out_dim, hidden_dim=64, num_heads=4,
#                  query_dim=6):
#         super().__init__()
#         assert hidden_dim % num_heads == 0
#         self.h = num_heads
#         self.dh = hidden_dim // num_heads
#         self.hidden_dim = hidden_dim
#         self.out_dim = out_dim

#         # 几何 query 编码
#         self.q_proj = nn.Sequential(
#             nn.Linear(query_dim, hidden_dim, bias=False),
#             nn.LayerNorm(hidden_dim),
#             nn.GELU(),
#             nn.Linear(hidden_dim, hidden_dim, bias=False),
#             nn.LayerNorm(hidden_dim),
#         )

#         # query 门控：决定几何先验保留多少
#         self.q_gate = nn.Sequential(
#             nn.Linear(hidden_dim, hidden_dim // 2, bias=False),
#             nn.ReLU(inplace=True),
#             nn.Linear(hidden_dim // 2, hidden_dim, bias=True),
#             nn.Sigmoid()
#         )

#         # map/point -> K,V
#         self.k_map = nn.Linear(in_map, hidden_dim, bias=False)
#         self.v_map = nn.Linear(in_map, hidden_dim, bias=False)
#         self.k_pts = nn.Linear(in_pts, hidden_dim, bias=False)
#         self.v_pts = nn.Linear(in_pts, hidden_dim, bias=False)

#         # attention residual gate
#         self.fuse_gate = nn.Sequential(
#             nn.Linear(hidden_dim * 2, hidden_dim, bias=False),
#             nn.ReLU(inplace=True),
#             nn.Linear(hidden_dim, hidden_dim, bias=True),
#             nn.Sigmoid()
#         )

#         self.out_proj = nn.Linear(hidden_dim, out_dim, bias=True)

#     def _split(self, x):
#         return x.reshape(x.size(0), self.h, self.dh)

#     def _merge(self, x):
#         return x.reshape(x.size(0), -1)

#     def forward(self, map_feats, point_feats, geom_feats):
#         """
#         map_feats   : (N, M1)
#         point_feats : (N, M2)
#         geom_feats  : (N, 6)  # 直接来自 GeometricFeatureEncoder
#         """
#         q = self.q_proj(geom_feats)       # (N, hidden)
#         q_prior = q * self.q_gate(q)       # 几何先验增强

#         Q = self._split(q_prior)
#         Km = self._split(self.k_map(map_feats))
#         Vm = self._split(self.v_map(map_feats))
#         Kp = self._split(self.k_pts(point_feats))
#         Vp = self._split(self.v_pts(point_feats))

#         scale = 1.0 / math.sqrt(self.dh)
#         Sm = (Q * Km).sum(-1) * scale
#         Sp = (Q * Kp).sum(-1) * scale
#         weights = F.softmax(torch.stack([Sm, Sp], dim=-1), dim=-1)  # (N,H,2)

#         fused_h = weights[..., 0].unsqueeze(-1) * Vm + weights[..., 1].unsqueeze(-1) * Vp
#         fused = self._merge(fused_h)

#         # ATTENTION RESIDUALS：融合结果 + 几何 prior
#         gate = self.fuse_gate(torch.cat([fused, q_prior], dim=-1))
#         fused = gate * fused + (1.0 - gate) * q_prior

#         return self.out_proj(fused), weights

@MODELS.register_module()
class RVWNetBackbone(BaseModule):

    arch_settings = {
        11: (BasicBlock, (1, 1, 1, 1)),
        18: (BasicBlock, (2, 2, 2, 2)),
        3 : (BasicBlock, (3, 3, 3, 3)),
        34: (BasicBlock, (3, 4, 6, 3))
    }
    # arch_settings = {
    #     11: (MPMBlock, (1, 1, 1, 1)),
    #     18: (MPMBlock, (2, 2, 2, 2)),
    #     3 : (MPMBlock, (3, 3, 3, 3)),
    #     34: (MPMBlock, (3, 4, 6, 3))
    # }


    def __init__(self,
                 in_channels: int,
                 point_in_channels: int,
                 output_shape: Sequence[int],
                 depth: int,
                 stem_channels: int = 128,
                 num_stages: int = 4,
                 out_channels: Sequence[int] = (128, 128, 128, 128),
                 strides: Sequence[int] = (1, 2, 2, 2),
                 dilations: Sequence[int] = (1, 1, 1, 1),
                 fuse_channels: Sequence[int] = (256, 128),
                 conv_cfg: OptConfigType = None,
                 norm_cfg: ConfigType = dict(type='BN'),
                 point_norm_cfg: ConfigType = dict(type='BN1d'),
                 act_cfg: ConfigType = dict(type='LeakyReLU'),
                 init_cfg: OptMultiConfig = None,
                 wavelet_cfg: Optional[dict] = None,
                 context_cfg: Optional[dict] = None) -> None:
        super(RVWNetBackbone, self).__init__(init_cfg)

        if depth not in self.arch_settings:
            raise KeyError(f'invalid depth {depth} for RVWNetBackbone.')

        self.block, stage_blocks = self.arch_settings[depth]
        if wavelet_cfg is not None and not isinstance(wavelet_cfg, dict):
            raise TypeError('wavelet_cfg must be a dictionary or None')
        if context_cfg is not None and not isinstance(context_cfg, dict):
            raise TypeError('context_cfg must be a dictionary or None')
        context_cfg = dict(context_cfg or {})
        occupancy_mode = context_cfg.get('occupancy_mode', 'real')
        if occupancy_mode not in ('real', 'all_one'):
            raise ValueError('occupancy_mode must be either real or all_one')
        self.occupancy_mode = occupancy_mode
        if wavelet_cfg is not None:
            legacy = dict(wavelet_cfg)
            context_cfg.setdefault('wavelet_refine', {})
            context_cfg['wavelet_refine'] = dict(
                context_cfg['wavelet_refine'])
            context_cfg['wavelet_refine'].setdefault('enabled', True)
            if 'wavelet_channels' in legacy:
                context_cfg['wavelet_refine'].setdefault(
                    'wavelet_channels', legacy['wavelet_channels'])
        self.output_shape = output_shape
        self.ny = output_shape[0]
        self.nx = output_shape[1]
        assert len(stage_blocks) == len(out_channels) == len(strides) == len(
            dilations) == num_stages, \
            'The length of stage_blocks, out_channels, strides and ' \
            'dilations should be equal to num_stages.'
        self.conv_cfg = conv_cfg
        self.norm_cfg = norm_cfg
        self.point_norm_cfg = point_norm_cfg
        self.act_cfg = act_cfg
        self.stem = self._make_stem_layer(in_channels, stem_channels)
        self.point_stem = self._make_point_layer(point_in_channels,
                                                 stem_channels)
        self.fusion_stem = self._make_fusion_layer(stem_channels * 2,
                                                   stem_channels)
        wavelet_refine_cfg = dict(context_cfg.get('wavelet_refine', {}))
        if not isinstance(wavelet_refine_cfg, dict):
            raise TypeError('wavelet_refine must be a dictionary')
        wavelet_enabled = bool(wavelet_refine_cfg.get('enabled', False))
        self.wavelet_refinement = None
        if wavelet_enabled:
            self.wavelet_refinement = MaskAwareWaveletRefinement(
                range_channels=in_channels,
                wavelet_channels=wavelet_refine_cfg.get('wavelet_channels', 64),
                use_checkpoint=bool(wavelet_refine_cfg.get(
                    'use_checkpoint', False)))

        mamba_wavelet_cfg = dict(context_cfg.get('mamba_after_wavelet', {}))
        if not isinstance(mamba_wavelet_cfg, dict):
            raise TypeError('mamba_after_wavelet must be a dictionary')
        self.wavelet_mamba = None
        self.wavelet_mamba_input = None
        self.wavelet_mamba_fusion = None
        if bool(mamba_wavelet_cfg.get('enabled', False)):
            mamba_channels = mamba_wavelet_cfg.get('channels', 64)
            if (not isinstance(mamba_channels, int)
                    or isinstance(mamba_channels, bool)
                    or mamba_channels <= 0):
                raise ValueError('mamba_after_wavelet.channels must be positive')
            self.wavelet_mamba_input = nn.Sequential(
                nn.Conv2d(in_channels, mamba_channels, 1, bias=False),
                build_norm_layer(norm_cfg, mamba_channels)[1],
                build_activation_layer(act_cfg))
            self.wavelet_mamba = SpatialMamba3(
                mamba_channels, mamba_wavelet_cfg.get('mamba3_cfg'),
                use_checkpoint=bool(mamba_wavelet_cfg.get(
                    'use_checkpoint', False)))
            self.wavelet_mamba_fusion = nn.Sequential(
                nn.Conv2d(in_channels + mamba_channels, in_channels, 1,
                          bias=False),
                build_norm_layer(norm_cfg, in_channels)[1],
                build_activation_layer(act_cfg))

        frequency_cfg = dict(context_cfg.get('frequency_context', {}))
        if not isinstance(frequency_cfg, dict):
            raise TypeError('frequency_context must be a dictionary')
        self.frequency_context_stem = None
        self.frequency_context_stages = nn.ModuleDict()
        if bool(frequency_cfg.get('enabled', False)):
            frequency_channels = frequency_cfg.get('wavelet_channels', 64)
            frequency_mamba_cfg = frequency_cfg.get('mamba3_cfg', {})
            phase_views = frequency_cfg.get(
                'phase_views', ('base', 'width_roll', 'height_reflect'))
            if bool(frequency_cfg.get('stem_enabled', True)):
                self.frequency_context_stem = OccupancyAwareFrequencyContext(
                    channels=stem_channels,
                    wavelet_channels=frequency_channels,
                    mamba3_cfg=frequency_mamba_cfg,
                    phase_views=phase_views)
            requested_frequency_stages = tuple(
                frequency_cfg.get('stages', range(1, num_stages + 1)))
            if any(not isinstance(stage, int) or isinstance(stage, bool)
                   or stage < 1 or stage > num_stages
                   for stage in requested_frequency_stages):
                raise ValueError(
                    'frequency_context.stages must be between 1 and num_stages')
            if len(set(requested_frequency_stages)) != len(
                    requested_frequency_stages):
                raise ValueError('frequency_context.stages must be unique')
            for stage in requested_frequency_stages:
                self.frequency_context_stages[str(stage)] = (
                    OccupancyAwareFrequencyContext(
                        channels=out_channels[stage - 1],
                        wavelet_channels=frequency_channels,
                        mamba3_cfg=frequency_mamba_cfg,
                        phase_views=phase_views))

        stem_mamba_cfg = dict(context_cfg.get('stem_mamba_context', {}))
        if not isinstance(stem_mamba_cfg, dict):
            raise TypeError('stem_mamba_context must be a dictionary')
        self.stem_mamba_context = None
        self.stem_mamba_input = None
        self.stem_mamba_fusion = None
        self.stem_mamba_gate = None
        if bool(stem_mamba_cfg.get('enabled', False)):
            stem_mamba_channels = stem_mamba_cfg.get('channels', stem_channels)
            if (not isinstance(stem_mamba_channels, int)
                    or isinstance(stem_mamba_channels, bool)
                    or stem_mamba_channels <= 0):
                raise ValueError('stem_mamba_context.channels must be positive')
            self.stem_mamba_input = nn.Sequential(
                nn.Conv2d(stem_channels, stem_mamba_channels, 1, bias=False),
                build_norm_layer(norm_cfg, stem_mamba_channels)[1],
                build_activation_layer(act_cfg))
            self.stem_mamba_context = SpatialMamba3(
                stem_mamba_channels, stem_mamba_cfg.get('mamba3_cfg'),
                use_checkpoint=bool(stem_mamba_cfg.get(
                    'use_checkpoint', False)))
            self.stem_mamba_fusion = nn.Sequential(
                nn.Conv2d(stem_channels + stem_mamba_channels,
                          stem_channels, 1, bias=False),
                build_norm_layer(norm_cfg, stem_channels)[1],
                build_activation_layer(act_cfg))
            self.stem_mamba_gate = nn.Parameter(torch.zeros(()))

        anisotropic_cfg = dict(
            context_cfg.get('stage_anisotropic_wavelet', {}))
        if not isinstance(anisotropic_cfg, dict):
            raise TypeError('stage_anisotropic_wavelet must be a dictionary')
        self.stage_anisotropic_wavelets = nn.ModuleDict()
        if bool(anisotropic_cfg.get('enabled', False)):
            anisotropic_channels = anisotropic_cfg.get('wavelet_channels', 64)
            requested_anisotropic_stages = tuple(
                anisotropic_cfg.get('stages', range(1, num_stages + 1)))
            if any(not isinstance(stage, int) or isinstance(stage, bool)
                   or stage < 1 or stage > num_stages
                   for stage in requested_anisotropic_stages):
                raise ValueError(
                    'stage_anisotropic_wavelet.stages must be between 1 and num_stages')
            if len(set(requested_anisotropic_stages)) != len(
                    requested_anisotropic_stages):
                raise ValueError(
                    'stage_anisotropic_wavelet.stages must be unique')
            levels_cfg = anisotropic_cfg.get('levels', {})
            if isinstance(levels_cfg, (list, tuple)):
                levels_cfg = {i + 1: value for i, value in
                              enumerate(levels_cfg)}
            if not isinstance(levels_cfg, dict):
                raise TypeError('stage_anisotropic_wavelet.levels must be a dict')
            checkpoint_stages = tuple(anisotropic_cfg.get(
                'checkpoint_stages', requested_anisotropic_stages
                if anisotropic_cfg.get('use_checkpoint', False) else ()))
            if any(stage not in requested_anisotropic_stages
                   for stage in checkpoint_stages):
                raise ValueError(
                    'stage_anisotropic_wavelet.checkpoint_stages must be '
                    'a subset of stages')
            for stage in requested_anisotropic_stages:
                levels = levels_cfg.get(stage, levels_cfg.get(str(stage), (1, 1)))
                self.stage_anisotropic_wavelets[str(stage)] = (
                    AnisotropicWaveletContext(
                        channels=out_channels[stage - 1],
                        wavelet_channels=anisotropic_channels,
                        levels=tuple(levels),
                        use_checkpoint=stage in checkpoint_stages))

        stage_mamba_cfg = dict(
            context_cfg.get('mamba_after_res_layers', {}))
        if not isinstance(stage_mamba_cfg, dict):
            raise TypeError('mamba_after_res_layers must be a dictionary')
        requested_stages = tuple(stage_mamba_cfg.get('stages', ()))
        if any(not isinstance(stage, int) or isinstance(stage, bool)
               or stage < 1 or stage > num_stages for stage in requested_stages):
            raise ValueError('stage indices must be between 1 and num_stages')
        self.stage_mambas = nn.ModuleDict()
        self.stage_mamba_gates = nn.ParameterDict()
        if bool(stage_mamba_cfg.get('enabled', False)):
            for stage in requested_stages:
                channels = out_channels[stage - 1]
                self.stage_mambas[str(stage)] = SpatialMamba3(
                    channels, stage_mamba_cfg.get('mamba3_cfg'))
                self.stage_mamba_gates[str(stage)] = nn.Parameter(
                    torch.zeros(()))

        inplanes = stem_channels
        self.res_layers = []
        self.point_fusion_layers = nn.ModuleList()
        self.pixel_fusion_layers = nn.ModuleList()
        self.attention_layers = nn.ModuleList()

        self.depth_attention_layers = nn.ModuleList()

        self.geometric_encoder = GeometricFeatureEncoder(hidden_dim=64)
        # learnable residual gating strengths for geometric prior
        # stem 后与每个 stage 前分别使用一个可学习的缩放因子，初始为0
        self.geom_alpha_stem = nn.Parameter(torch.tensor(0.0))

        self.strides = []
        overall_stride = 1
        for i, num_blocks in enumerate(stage_blocks):
            stride = strides[i]
            overall_stride = stride * overall_stride
            self.strides.append(overall_stride)
            dilation = dilations[i]
            planes = out_channels[i]
            res_layer = self.make_res_layer(
                block=self.block,
                inplanes=inplanes,
                planes=planes,
                num_blocks=num_blocks,
                stride=stride,
                dilation=dilation,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg,
                act_cfg=act_cfg)


            # self.point_fusion_layers.append(
            #     LightDepthFusion1D(in_map=128, in_pts=128, out_dim=128, hidden_dim=64, num_heads=4)
            # )
            self.point_fusion_layers.append(
                            LightDepthFusion1D(in_map=planes, in_pts=inplanes, out_dim=planes, hidden_dim=64, num_heads=4)
            )
            # self.point_fusion_layers.append(
            #     LightDepthFusion1D(128, 128, 128, 4, 4)
            # )
            self.pixel_fusion_layers.append(
                self._make_fusion_layer(planes * 2, planes)
            )
            self.attention_layers.append(self._make_attention_layer(planes))

            # self.depth_attention_layers.append(
            #     self._make_depth_attention_layer(planes)
            # )

            inplanes = planes
            layer_name = f'layer{i + 1}'
            self.add_module(layer_name, res_layer)
            self.res_layers.append(layer_name)

        in_channels = stem_channels + sum(out_channels)

        #-----------start----------------
        ms_in_channels = [stem_channels] + list(out_channels)

        # 针对每个待处理尺度构建用于扩大感受野的空洞卷积（含BN和激活）
        self.dilated_convs = nn.ModuleList()
        # 从最后一个尺度特征开始向上融合，初始通道数为末尾尺度的通道
        curr_channels = ms_in_channels[-1]

        for i in range(len(ms_in_channels) - 1, 0, -1):
            # 添加带有空洞卷积模块的 Sequential
            # padding保持跟dilation一致（如kernel_size=3, dilation=2, padding=2），在此维持特征图尺寸不变
            self.dilated_convs.append(
                nn.Sequential(
                    nn.Conv2d(curr_channels, curr_channels, kernel_size=3, padding=2, dilation=2, bias=False),
                    build_norm_layer(norm_cfg, curr_channels)[1],
                    build_activation_layer(act_cfg)
                )
            )
            # 每拼接前一个尺度后，通道数累加，用于下一级的卷积
            curr_channels += ms_in_channels[i - 1]
        #-----------end----------------

        dynamic_scale_cfg = dict(
            context_cfg.get('dynamic_scale_fusion', {}))
        if not isinstance(dynamic_scale_cfg, dict):
            raise TypeError('dynamic_scale_fusion must be a dictionary')
        self.dynamic_scale_samplers = nn.ModuleList()
        if bool(dynamic_scale_cfg.get('enabled', False)):
            max_offset = dynamic_scale_cfg.get('max_offset', 1.0)
            if max_offset < 0:
                raise ValueError(
                    'dynamic_scale_fusion.max_offset must be non-negative')
            sampler_channels = ms_in_channels[-1]
            for i in range(len(ms_in_channels) - 1, 0, -1):
                self.dynamic_scale_samplers.append(
                    DynamicCoordinateSampler(sampler_channels, max_offset))
                sampler_channels += ms_in_channels[i - 1]

        self.fuse_layers = []
        self.point_fuse_layers = []
        for i, fuse_channel in enumerate(fuse_channels):
            fuse_layer = ConvModule(
                in_channels,
                fuse_channel,
                kernel_size=3,
                padding=1,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg,
                act_cfg=act_cfg)

            point_fuse_layer = self._make_point_layer(in_channels,
                                                      fuse_channel)
            in_channels = fuse_channel
            layer_name = f'fuse_layer{i + 1}'
            point_layer_name = f'point_fuse_layer{i + 1}'
            self.add_module(layer_name, fuse_layer)
            self.add_module(point_layer_name, point_fuse_layer)
            self.fuse_layers.append(layer_name)
            self.point_fuse_layers.append(point_layer_name)

    #TODO 这里的 stem 层可以改成更复杂的结构（例如 ResNet 的前几层，或者引入注意力机制的卷积块）来增强初始特征提取能力
    def _make_stem_layer(self, in_channels: int,
                         out_channels: int) -> nn.Module:
        #20->64->32->128
        return nn.Sequential(
            build_conv_layer(
                self.conv_cfg,
                in_channels,
                out_channels // 2,
                kernel_size=3,
                padding=1,
                bias=False),
            build_norm_layer(self.norm_cfg, out_channels // 2)[1],
            build_activation_layer(self.act_cfg),
            build_conv_layer(
                self.conv_cfg,
                out_channels // 2,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False),
            build_norm_layer(self.norm_cfg, out_channels)[1],
            build_activation_layer(self.act_cfg),
            build_conv_layer(
                self.conv_cfg,
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False),
            build_norm_layer(self.norm_cfg, out_channels)[1],
            build_activation_layer(self.act_cfg))


    def _make_point_layer(self, in_channels: int,
                          out_channels: int) -> nn.Module:
        return nn.Sequential(
            nn.Linear(in_channels, out_channels, bias=False),
            build_norm_layer(self.point_norm_cfg, out_channels)[1],
            nn.ReLU(inplace=True))

    def _make_fusion_layer(self, in_channels: int,
                           out_channels: int) -> nn.Module:
        return nn.Sequential(
            build_conv_layer(
                self.conv_cfg,
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False),
            build_norm_layer(self.norm_cfg, out_channels)[1],
            build_activation_layer(self.act_cfg))


    def _make_attention_layer(self, channels: int) -> nn.Module:
        return nn.Sequential(
            build_conv_layer(
                self.conv_cfg,
                channels,
                channels,
                kernel_size=3,
                padding=1,
                bias=False),
            build_norm_layer(self.norm_cfg, channels)[1],
            build_activation_layer(self.act_cfg),
            build_conv_layer(
                self.conv_cfg,
                channels,
                channels,
                kernel_size=3,
                padding=1,
                bias=False),
            build_norm_layer(self.norm_cfg, channels)[1], nn.Sigmoid())
    # def _make_attention_layer(self, channels: int) -> nn.Module:
    #     return LightCircularAttention(channels, reduction=16, kernel_size=7)

    def _make_depth_attention_layer(self, channels: int) -> nn.Module:
        return nn.Sequential(
            build_conv_layer(
                self.conv_cfg,
                1,
                channels,
                kernel_size=3,
                padding=1,
                bias=False),
            build_norm_layer(self.norm_cfg, channels)[1],
            build_activation_layer(self.act_cfg),
            build_conv_layer(
                self.conv_cfg,
                channels,
                channels,
                kernel_size=3,
                padding=1,
                bias=False),
            build_norm_layer(self.norm_cfg, channels)[1],
            nn.Sigmoid())

    def make_res_layer(
        self,
        block: nn.Module,
        inplanes: int,
        planes: int,
        num_blocks: int,
        stride: int,
        dilation: int,
        conv_cfg: OptConfigType = None,
        norm_cfg: ConfigType = dict(type='BN'),
        act_cfg: ConfigType = dict(type='LeakyReLU')
    ) -> nn.Module:
        downsample = None
        if stride != 1 or inplanes != planes:
            downsample = nn.Sequential(
                build_conv_layer(
                    conv_cfg,
                    inplanes,
                    planes,
                    kernel_size=1,
                    stride=stride,
                    bias=False),
                build_norm_layer(norm_cfg, planes)[1])

        layers = []
        layers.append(
            block(
                inplanes=inplanes,
                planes=planes,
                stride=stride,
                dilation=dilation,
                downsample=downsample,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg,
                act_cfg=act_cfg))
        inplanes = planes
        for _ in range(1, num_blocks):
            layers.append(
                block(
                    inplanes=inplanes,
                    planes=planes,
                    stride=1,
                    dilation=dilation,
                    conv_cfg=conv_cfg,
                    norm_cfg=norm_cfg,
                    act_cfg=act_cfg))
        return nn.Sequential(*layers)


    def forward(self, voxel_dict: dict) -> dict:

        point_feats = voxel_dict['point_feats'][-1]
        voxel_feats = voxel_dict['voxel_feats']
        voxel_coors = voxel_dict['voxel_coors']
        pts_coors = voxel_dict['coors']
        depth = voxel_dict['depth']
        batch_size = pts_coors[-1, 0].item() + 1

        x = self.frustum2pixel(voxel_feats, voxel_coors, batch_size, stride=1)
        pre_wavelet_x = x if self.wavelet_mamba is not None else None
        occupancy = self.frustum2pixel(
            voxel_feats.new_ones((voxel_feats.shape[0], 1)), voxel_coors,
            batch_size, stride=1)
        occupancy = self._resolve_wavelet_occupancy(occupancy)
        if self.wavelet_refinement is not None:
            x = x + self.wavelet_refinement(x, occupancy)
        if self.wavelet_mamba is not None:
            wavelet_context = self.wavelet_mamba(self.wavelet_mamba_input(x))
            x = self.wavelet_mamba_fusion(
                torch.cat((pre_wavelet_x, wavelet_context), dim=1))
        # self.plot_attention_heatmap(x)
        x = self.stem(x) # 这里是提取图像的特征
        if self.stem_mamba_context is not None:
            stem_context = self.stem_mamba_context(
                self.stem_mamba_input(x))
            fused_stem = self.stem_mamba_fusion(
                torch.cat((x, stem_context), dim=1))
            x = x + torch.tanh(self.stem_mamba_gate) * (fused_stem - x)
        if self.frequency_context_stem is not None:
            x = x + self.frequency_context_stem(x, occupancy)


        # # 步骤1：提取几何特征
        # geom_feats = self.geometric_encoder(depth)  # (N, 6)
        # # --- 2) 在 stem 后做一次几何残差门控（轻量前置注入） ---
        # # 将几何先验还原到当前 stride=1 的像素空间用于门控
        # geom_coors = pts_coors.clone()
        # geom_coors[:, 1] = pts_coors[:, 1] // 1
        # geom_coors[:, 2] = pts_coors[:, 2] // 1
        # geom_voxel_coors, geom_inverse_map = torch.unique(
        #     geom_coors, return_inverse=True, dim=0)
        # geom_frustum_feats = torch_scatter.scatter_max(
        #     geom_feats, geom_inverse_map, dim=0)[0]
        # geom_pixel_feats = self.frustum2pixel(
        #     geom_frustum_feats, geom_voxel_coors, batch_size, stride=1)

        # depth_attention = geom_pixel_feats[:, 1:2, :, :]
        # normal_attention = torch.abs(geom_pixel_feats[:, 2:5, :, :]).mean(dim=1, keepdim=True)
        # planarity_attention = geom_pixel_feats[:, 5:6, :, :]
        # geom_gate = torch.sigmoid(depth_attention + normal_attention + planarity_attention)

        # # 残差式前置注入，alpha 初始为 0，训练中可学习到合适权重
        # x = x + self.geom_alpha_stem * (x * geom_gate)

        #TODO可以不做描述的部分
        map_point_feats = self.pixel2point(x, pts_coors, stride=1) # 根据前面得到的位置还原到点云特征
        fusion_point_feats = torch.cat((map_point_feats, point_feats), dim=1)
        point_feats = self.point_stem(fusion_point_feats)
        stride_voxel_coors, frustum_feats = self.point2frustum(
            point_feats, pts_coors, stride=1)
        pixel_feats = self.frustum2pixel(
            frustum_feats, stride_voxel_coors, batch_size, stride=1)

        fusion_pixel_feats = torch.cat((pixel_feats, x), dim=1)
        x = self.fusion_stem(fusion_pixel_feats)

        # # 3) 导出辅助监督输入
        # voxel_dict['aux_feats'] = {
        #     'point_feats': point_feats,
        #     'pixel_feats': x,
        #     'pts_coors': pts_coors,
        # }

        outs = [x]
        out_points = [point_feats]

        for i, layer_name in enumerate(self.res_layers):
            res_layer = getattr(self, layer_name)
            x = res_layer(x)
            stage_key = str(i + 1)
            if (stage_key in self.frequency_context_stages
                    or stage_key in self.stage_anisotropic_wavelets):
                stage_occupancy_coors = voxel_coors.clone()
                stage_occupancy_coors[:, 1] = (
                    stage_occupancy_coors[:, 1] // self.strides[i])
                stage_occupancy_coors[:, 2] = (
                    stage_occupancy_coors[:, 2] // self.strides[i])
                stage_occupancy = self._occupancy_to_pixel(
                    stage_occupancy_coors,
                    batch_size,
                    stride=self.strides[i])
                stage_occupancy = self._resolve_wavelet_occupancy(
                    stage_occupancy)
                if stage_occupancy.shape[-2:] != x.shape[-2:]:
                    stage_occupancy = F.interpolate(
                        stage_occupancy,
                        size=x.shape[-2:],
                        mode='nearest')
            if stage_key in self.stage_anisotropic_wavelets:
                x = self.stage_anisotropic_wavelets[stage_key](
                    x, stage_occupancy)
            if stage_key in self.frequency_context_stages:
                x = x + self.frequency_context_stages[stage_key](
                    x, stage_occupancy)
            if stage_key in self.stage_mambas:
                x = x + torch.tanh(self.stage_mamba_gates[stage_key]) * \
                    self.stage_mambas[stage_key](x)

            # frustum-to-point fusion
            map_point_feats = self.pixel2point(
                x, pts_coors, stride=self.strides[i])
            # fusion_point_feats = torch.cat((map_point_feats, point_feats),
            #                                dim=1)
            # point_feats = self.point_fusion_layers[i](fusion_point_feats)




            # # 步骤1：提取几何特征
            # geom_feats = self.geometric_encoder(depth)  # (N, 6)

            #为什么要在3D点中利用注意力机制
            point_feats, weights = self.point_fusion_layers[i](
                map_point_feats, point_feats, depth
            )

            # point_feats, weights = self.point_fusion_layers[i](
            #     map_point_feats, point_feats, geom_feats
            # )

            # point-to-frustum fusion
            stride_voxel_coors, frustum_feats = self.point2frustum(
                point_feats, pts_coors, stride=self.strides[i])
            pixel_feats = self.frustum2pixel(
                frustum_feats,
                stride_voxel_coors,
                batch_size,
                stride=self.strides[i])




            # # 步骤2：把几何特征还原到当前 stage 的 frustum/pixel 空间
            # geom_coors = pts_coors.clone()
            # geom_coors[:, 1] = pts_coors[:, 1] // max(self.strides[i], 1)
            # geom_coors[:, 2] = pts_coors[:, 2] // max(self.strides[i], 1)
            # geom_voxel_coors, geom_inverse_map = torch.unique(
            #     geom_coors, return_inverse=True, dim=0)
            # geom_frustum_feats = torch_scatter.scatter_max(
            #     geom_feats, geom_inverse_map, dim=0)[0]
            # geom_pixel_feats = self.frustum2pixel(
            #     geom_frustum_feats,
            #     geom_voxel_coors,
            #     batch_size,
            #     stride=self.strides[i])  # (B, 6, H, W)

            # # 步骤3：用几何特征做 attention residual 门控
            # # 分别提取深度、法向量、平面性
            # depth_attention = geom_pixel_feats[:, 1:2, :, :]  # (B, 1, H, W)
            # normal_attention = torch.abs(geom_pixel_feats[:, 2:5, :, :]).mean(dim=1, keepdim=True)  # (B, 1, H, W)
            # planarity_attention = geom_pixel_feats[:, 5:6, :, :]  # (B, 1, H, W)

            # # 组合几何门控
            # geom_gate = torch.sigmoid(
            #     depth_attention + normal_attention + planarity_attention
            # )  # (B, 1, H, W)

            # # 步骤4：attention residual 融合
            # fusion_pixel_feats = torch.cat((pixel_feats, x), dim=1)
            # pixel_residual = pixel_feats  # 保留原始 pixel_feats

            # # 先通过卷积得到融合特征
            # fuse_out = self.pixel_fusion_layers[i](fusion_pixel_feats)

            # # 用几何门控做残差加权
            # fuse_out = fuse_out * (1 + geom_gate) + pixel_residual * geom_gate


            fusion_pixel_feats = torch.cat((pixel_feats, x), dim=1)
            fuse_out = self.pixel_fusion_layers[i](fusion_pixel_feats)

            # residual-attentive
            #TODO 可以改成基于深度的自注意力机制
            attention_map = self.attention_layers[i](fuse_out)

            x = fuse_out * attention_map + x

            outs.append(x)
            out_points.append(point_feats)

        outs = [out.float() for out in outs]

        # 低通与高通之间的关联方式 freqfusion 替代 线性插值
        # 目标其实是为了特征维度对齐 以方便后续的特征融合 将所有的特征柔和在一起
        # _, outs[3], outs[4] = self.ff1(hr_feat=outs[3], lr_feat=outs[4])
        # _, outs[2], outs[3] = self.ff2(hr_feat=outs[2], lr_feat=outs[3])
        # _, outs[1], outs[2] = self.ff3(hr_feat=outs[1], lr_feat=outs[2])
        # _, outs[3], outs[4] = self.ff4(hr_feat=outs[3], lr_feat=outs[4])
        # _, outs[2], outs[3] = self.ff5(hr_feat=outs[2], lr_feat=outs[3])
        # _, outs[3], outs[4] = self.ff6(hr_feat=outs[3], lr_feat=outs[4])


        # TODO 使用最近邻插值，并利用了加权融合多尺度特征
        # Resize all branch outputs to the reference spatial size using
        # nearest neighbour (faster and avoids interpolation smoothing),
        # then fuse branches with a lightweight data-dependent weighting
        # (no extra learnable params): compute per-branch energy via
        # global mean(abs(.)) and softmax across branches, then weighted-sum.

        # ref_size = outs[0].size()[2:]
        # resized_outs = []
        # for i in range(len(outs)):
        #     if outs[i].size()[2:] != ref_size:
        #         outs[i] = F.interpolate(outs[i], size=ref_size, mode='nearest')
        #     else:
        #         outs[i] = outs[i]
        #     resized_outs.append(outs[i])

        # # Compute lightweight per-branch scores: use mean absolute activation
        # # across channel and spatial dims -> shape (B, 1, 1, 1) per branch
        # scores = [r.detach().abs().mean(dim=(1, 2, 3), keepdim=True) for r in resized_outs]
        # # stack -> (B, num_branches, 1, 1)
        # scores = torch.cat(scores, dim=1)
        # # softmax over branch dimension
        # weights = F.softmax(scores, dim=1)

        # # weighted per-branch scaling, then concatenate along channel dim
        # # to preserve the original expected input channel size for subsequent
        # # fuse layers (which expect sum(C_i) channels).
        # scaled_outs = []
        # for i, r in enumerate(resized_outs):
        #     w = weights[:, i:i+1, ...]  # (B,1,1,1)
        #     scaled_outs.append(r * w)

        # outs[0] = torch.cat(scaled_outs, dim=1)


        # -------------------------
        #TODO 是否可以使用转置卷积
        for i in range(len(outs)):
            if outs[i].shape != outs[0].shape:
                outs[i] = F.interpolate(
                    outs[i],
                    size=outs[0].size()[2:],
                    mode='bilinear',
                    align_corners=True)

        outs[0] = torch.cat(outs, dim=1)

        #使用转置卷积替代双线性插值操作提高图像分辨率
        # target_size = outs[0].size()[2:]
        # for i in range(len(outs)):
        #     if outs[i].shape != outs[0].shape:
        #         # 调用我们在__init__定义的转置卷积层
        #         # 使用 output_size 防止在尺寸不是基准整数倍时发生小的下采样漂移误差
        #         outs[i] = self.upsample_layers[i](outs[i], output_size=target_size)



        # # 从最后一个特征图开始，逐步增加感受野、上采样并与前一个尺度拼接
        # fused_feat = outs[-1]

        # # 定义一个步数计数以便按序索引我们在__init__定义的空洞卷积层
        # step = 0
        # for i in range(len(outs) - 2, -1, -1):
        #     # 第一步：通过空洞卷积扩大感受野，并维持形状不变
        #     fused_feat = self.dilated_convs[step](fused_feat)

        #     # 第二步：利用最邻近插值上采样到前一个尺度（outs[i]）的分辨率大小
        #     target_size = outs[i].shape[2:]
        #     if fused_feat.shape[2:] != target_size:
        #         if len(self.dynamic_scale_samplers) > 0:
        #             fused_feat = self.dynamic_scale_samplers[step](
        #                 fused_feat, target_size)
        #         else:
        #             fused_feat = F.interpolate(
        #                 fused_feat, size=target_size, mode='nearest')

        #     # 第三步：与前一个尺度的特征图进行沿通道维度拼接
        #     fused_feat = torch.cat([outs[i], fused_feat], dim=1)

        #     # 为下一次迭代递增模块序号
        #     step += 1

        # # 最终拼接产物的通道数等于 in_channels（即 sum(ms_in_channels)）
        # # 将逐步融合结束后的结果赋值给 outs[0] 以进入下游的 fuse_layers
        # outs[0] = fused_feat



        out_points[0] = torch.cat(out_points, dim=1)

        for layer_name, point_layer_name in zip(self.fuse_layers,
                                                self.point_fuse_layers):
            fuse_layer = getattr(self, layer_name)
            outs[0] = fuse_layer(outs[0])
            point_fuse_layer = getattr(self, point_layer_name)
            out_points[0] = point_fuse_layer(out_points[0])

        voxel_dict['voxel_feats'] = outs
        voxel_dict['point_feats_backbone'] = out_points
        return voxel_dict

    def frustum2pixel(self,
                      frustum_features: Tensor,
                      coors: Tensor,
                      batch_size: int,
                      stride: int = 1) -> Tensor:
        nx = self.nx // stride
        ny = self.ny // stride
        pixel_features = torch.zeros(
            (batch_size, ny, nx, frustum_features.shape[-1]),
            dtype=frustum_features.dtype,
            device=frustum_features.device)
        pixel_features[coors[:, 0], coors[:, 1], coors[:,
                                                       2]] = frustum_features
        pixel_features = pixel_features.permute(0, 3, 1, 2).contiguous()
        return pixel_features

    def _occupancy_to_pixel(self,
                            coors: Tensor,
                            batch_size: int,
                            stride: int = 1) -> Tensor:
        """Rasterize already stride-scaled coordinates as a binary mask."""
        nx = self.nx // stride
        ny = self.ny // stride
        occupancy = torch.zeros(
            (batch_size, 1, ny, nx),
            dtype=torch.float32,
            device=coors.device)
        if coors.numel() and bool(
                ((coors[:, 0] < 0) | (coors[:, 0] >= batch_size)
                 | (coors[:, 1] < 0) | (coors[:, 1] >= ny)
                 | (coors[:, 2] < 0) | (coors[:, 2] >= nx)).any()):
            raise IndexError(
                'occupancy coordinates are outside the stride grid')
        occupancy[coors[:, 0], 0, coors[:, 1], coors[:, 2]] = 1.0
        return occupancy

    def _resolve_wavelet_occupancy(self, occupancy: Tensor) -> Tensor:
        if self.occupancy_mode == 'all_one':
            return torch.ones_like(occupancy)
        return occupancy

    def pixel2point(self,
                    pixel_features: Tensor,
                    coors: Tensor,
                    stride: int = 1) -> Tensor:
        pixel_features = pixel_features.permute(0, 2, 3, 1).contiguous()
        point_feats = pixel_features[coors[:, 0], coors[:, 1] // stride,
                                     coors[:, 2] // stride]
        return point_feats

    def point2frustum(self,
                      point_features: Tensor,
                      pts_coors: Tensor,
                      stride: int = 1) -> Tuple[Tensor, Tensor]:
        coors = pts_coors.clone()
        coors[:, 1] = pts_coors[:, 1] // stride
        coors[:, 2] = pts_coors[:, 2] // stride
        voxel_coors, inverse_map = torch.unique(
            coors, return_inverse=True, dim=0)
        frustum_features = torch_scatter.scatter_max(
            point_features, inverse_map, dim=0)[0]
        return voxel_coors, frustum_features
