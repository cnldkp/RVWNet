import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import build_conv_layer, build_norm_layer, build_activation_layer

class MSFNFusionProgressive(nn.Module):
    """逐级融合版：从最深层出发，逐级 ×2 上采样并与相邻上层做 GELU 门控融合。"""

    def __init__(self, in_channels_list, out_channels, conv_cfg=None,
                 norm_cfg=dict(type='BN'), act_cfg=dict(type='LeakyReLU')):
        super().__init__()
        n = len(in_channels_list)
        hidden = in_channels_list[0]
        dilations = [1, 1, 2, 2, 3]

        self.branch_convs = nn.ModuleList()
        for i, ch in enumerate(in_channels_list):
            d = dilations[i] if i < len(dilations) else 1
            self.branch_convs.append(nn.Sequential(
                build_conv_layer(conv_cfg, ch, hidden, 1, bias=False),
                build_norm_layer(norm_cfg, hidden)[1],
                build_activation_layer(act_cfg),
                build_conv_layer(
                    conv_cfg, hidden, hidden, 3,
                    padding=d, dilation=d, groups=hidden, bias=False),
                build_norm_layer(norm_cfg, hidden)[1],
                build_conv_layer(conv_cfg, hidden, hidden, 1, bias=False),
                build_norm_layer(norm_cfg, hidden)[1],
            ))

        self.fuse_convs = nn.ModuleList([
            nn.Sequential(
                build_conv_layer(conv_cfg, hidden, hidden, 3, padding=1, bias=False),
                build_norm_layer(norm_cfg, hidden)[1],
            )
            for _ in range(n - 1)
        ])

        self.project_out = nn.Sequential(
            build_conv_layer(conv_cfg, hidden, out_channels, 1, bias=False),
            build_norm_layer(norm_cfg, out_channels)[1],
            build_activation_layer(act_cfg))

    def forward(self, feat_list):
        aligned = [conv(f) for conv, f in zip(self.branch_convs, feat_list)]

        fused = aligned[-1]
        step = 0
        for i in range(len(aligned) - 2, -1, -1):
            target = aligned[i].shape[2:]
            if fused.shape[2:] != target:
                fused = F.interpolate(fused, size=target, mode='nearest')
            fused = F.gelu(aligned[i]) * fused + fused
            fused = self.fuse_convs[step](fused)
            step += 1

        return self.project_out(fused)

class MSFNFusion(nn.Module):
    """借鉴 MSFN 多尺度特征网络：用多 dilation 空洞卷积 + 元素级乘法门控
    取代简单的通道拼接，实现更高效的多尺度特征融合。

    核心设计:   78
        1. 每个尺度特征先经 1×1 通道对齐 + 不同 dilation 深度可分离卷积，
           覆盖多种感受野；
        2. 相邻尺度间 GELU 门控乘法交互，强化有效特征、抑制冗余；
        3. 1×1 投影至目标通道数，即插即用。

    Args:
        in_channels_list: 各尺度输入通道数列表, e.g. [128, 128, 128, 128, 128]
        out_channels:     输出通道数 (与下游 fuse_layers 对齐)
        conv_cfg / norm_cfg / act_cfg: 构建卷积/BN/激活的配置
    """

    def __init__(self, in_channels_list, out_channels, conv_cfg=None,
                 norm_cfg=dict(type='BN'), act_cfg=dict(type='LeakyReLU')):
        super().__init__()
        hidden = in_channels_list[0]  # 各分支统一到 hidden 维度
        dilations = [1, 1, 2, 2, 3]  # 浅→深 dilation 递增

        # 每个尺度分支：1×1 对齐 → 深度可分离空洞卷积 → 1×1 通道混合
        self.branch_convs = nn.ModuleList()
        for i, ch in enumerate(in_channels_list):
            d = dilations[i] if i < len(dilations) else 1
            self.branch_convs.append(nn.Sequential(
                build_conv_layer(conv_cfg, ch, hidden, 1, bias=False),
                build_norm_layer(norm_cfg, hidden)[1],
                build_activation_layer(act_cfg),
                build_conv_layer(conv_cfg, hidden, hidden, 3,
                                 padding=d, dilation=d,
                                 groups=hidden, bias=False),
                build_norm_layer(norm_cfg, hidden)[1],
                build_conv_layer(conv_cfg, hidden, hidden, 1, bias=False),
                build_norm_layer(norm_cfg, hidden)[1],
            ))

        # 输出：hidden → out_channels
        self.project_out = nn.Sequential(
            build_conv_layer(conv_cfg, hidden, out_channels, 1, bias=False),
            build_norm_layer(norm_cfg, out_channels)[1],
            build_activation_layer(act_cfg))

    def forward(self, feat_list):
        """feat_list: 长度为 N 的列表，每个元素 [B, C_i, H, W]"""
        branches = [conv(f) for conv, f in zip(self.branch_convs, feat_list)]

        # 相邻尺度 GELU 门控乘法 + 逐对累加（避免多项连乘数值不稳定）
        fused = F.gelu(branches[0]) * branches[1]
        for i in range(2, len(branches)):
            fused = fused + F.gelu(branches[i - 1]) * branches[i]

        return self.project_out(fused)

