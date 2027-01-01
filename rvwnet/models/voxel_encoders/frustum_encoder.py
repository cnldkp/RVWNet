from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch_scatter
from mmcv.cnn import build_norm_layer
from mmdet3d.registry import MODELS
from mmdet3d.utils import ConfigType


class LocalChannelAttention(nn.Module):
    def __init__(self, channel: int, reduction: int = 16, gate_type: str = "res") -> None:
        super().__init__()
        hidden = max(channel // reduction, 8)

        self.reduce = nn.Sequential(
            nn.Linear(channel, hidden, bias=False),
            nn.ReLU(inplace=True)
        )

        self.branch_1 = nn.Sequential(nn.Linear(hidden, hidden, bias=False), nn.ReLU(inplace=True))
        self.branch_2 = nn.Sequential(nn.Linear(hidden, hidden, bias=False), nn.ReLU(inplace=True))
        self.branch_3 = nn.Sequential(nn.Linear(hidden, hidden, bias=False), nn.ReLU(inplace=True))
        self.branch_4 = nn.Sequential(nn.Linear(hidden, hidden, bias=False), nn.ReLU(inplace=True))

        self.project = nn.Linear(hidden * 5, channel, bias=False)
        self.sigmoid = nn.Sigmoid()
        self.gate_type = gate_type
        self.alpha = nn.Parameter(torch.tensor(0.1))

    def forward(self, x, inverse_map):
        voxel_mean = torch_scatter.scatter_mean(x, inverse_map, dim=0)
        voxel_max = torch_scatter.scatter_max(x, inverse_map, dim=0)[0]
        pooled = 0.5 * (voxel_mean + voxel_max)

        base = self.reduce(pooled)
        b1 = self.branch_1(base)
        b2 = self.branch_2(base)
        b3 = self.branch_3(base)
        b4 = self.branch_4(base)

        att = torch.cat([base, b1, b2, b3, b4], dim=-1)
        att = self.sigmoid(self.project(att))
        att = att[inverse_map]

        if self.gate_type == "mul":
            return x * att
        return x + self.alpha * (x * att)


@MODELS.register_module()
class FrustumFeatureEncoder(nn.Module):
    """Frustum Feature Encoder.

    Args:
        in_channels (int): Number of input features, either x, y, z or
            x, y, z, r. Defaults to 4.
        feat_channels (Sequence[int]): Number of features in each of the N
            FFELayers. Defaults to [].
        with_distance (bool): Whether to include Euclidean distance to points.
            Defaults to False.
        with_cluster_center (bool): Whether to include cluster center.
            Defaults to False.
        norm_cfg (dict or :obj:`ConfigDict`): Config dict of normalization
            layers. Defaults to dict(type='BN1d', eps=1e-5, momentum=0.1).
        with_pre_norm (bool): Whether to use the norm layer before input ffe
            layer. Defaults to False.
        feat_compression (int, optional): The frustum feature compression
            channels. Defaults to None.
    """

    def __init__(self,
                 in_channels: int = 4,
                 feat_channels: Sequence[int] = [],
                 with_distance: bool = False,
                 with_cluster_center: bool = False,
                 with_intensity: bool = False,
                 intensity_0=False,
                 norm_cfg: ConfigType = dict(
                     type='BN1d', eps=1e-5, momentum=0.1),
                 with_pre_norm: bool = False,
                 feat_compression: Optional[int] = None) -> None:
        super(FrustumFeatureEncoder, self).__init__()
        assert len(feat_channels) > 0

        if with_distance:
            in_channels += 1
        if with_cluster_center:
            in_channels += 4
        if with_intensity:
            in_channels += 1
        self.in_channels = in_channels
        self._with_distance = with_distance
        self._with_cluster_center = with_cluster_center
        self._with_intensity = with_intensity
        self.intensity_0 = intensity_0
        feat_channels = [self.in_channels] + list(feat_channels)
        if with_pre_norm:
            self.pre_norm = build_norm_layer(norm_cfg, self.in_channels)[1]
        else:
            self.pre_norm = None

        ffe_layers = []
        for i in range(len(feat_channels) - 1):
            in_filters = feat_channels[i]
            out_filters = feat_channels[i + 1]
            norm_layer = build_norm_layer(norm_cfg, out_filters)[1]
            if i == len(feat_channels) - 2:
                ffe_layers.append(nn.Linear(in_filters, out_filters))
            else:
                ffe_layers.append(
                    nn.Sequential(
                        nn.Linear(in_filters, out_filters, bias=False),
                        norm_layer, nn.ReLU(inplace=True)))
        self.ffe_layers = nn.ModuleList(ffe_layers)

        #--------------start----------------
        # TODO update to local channel attention
        # Local Channel Attention (LCA) — one per FFE layer
        lca_layers = []
        for i in range(len(feat_channels) - 1):
            out_ch = feat_channels[i + 1]
            lca_layers.append(LocalChannelAttention(out_ch, reduction=16))
        self.lca_layers = nn.ModuleList(lca_layers)
        #--------------end----------------


        self.compression_layers = None
        if feat_compression is not None:
            self.compression_layers = nn.Sequential(
                nn.Linear(feat_channels[-1]*2, feat_compression),
                nn.ReLU(inplace=True)
            )

    def forward(self, voxel_dict: dict) -> dict:
        features = voxel_dict['voxels']
        coors = voxel_dict['coors']
        features_ls = [features]
        range = None
        voxel_coors, inverse_map = torch.unique(
            coors, return_inverse=True, dim=0)

        # # 1️⃣ 每个点到原点 (0,0,0) 的距离
        # point_dist_origin = torch.norm(features[:, :3], dim=1)  # [N_points]
        #
        # # 2️⃣ 将同一 voxel 的点距离连续排列（按 inverse_map 排序）
        # order = torch.argsort(inverse_map)  # [N_points]
        # sorted_dist_origin = point_dist_origin[order]  # 排序后距离
        # sorted_voxel_ids = inverse_map[order]  # 对应 voxel 索引
        #
        # # 3️⃣ 计算每个 voxel 的点数（每个 voxel 有多少点）
        # voxel_counts = torch.bincount(inverse_map, minlength=voxel_coors.shape[0])
        #
        # # 4️⃣ 用 torch.split 把一维距离数组按每个 voxel 的点数划分成多个子 tensor
        # #     这一步无显式 for 循环，内部是 C 实现
        # grouped_dist_origin = torch.split(sorted_dist_origin, voxel_counts.tolist())

        if self.intensity_0:
            I = features[:, 3]
            I_index = torch.where(I==0.0)[0]
            mask = I!=0.0
            I_ = I[mask]
            inverse_map_ = inverse_map[mask]
            voxel_mean = torch_scatter.scatter_mean( # 包含0
                I, inverse_map, dim=0)
            voxel_mean_0 = torch_scatter.scatter_mean( # 不包含0
                # 每一个区域内的排除0.0后 强度均值
                I_, inverse_map_, dim=0)
            I_mean_low = voxel_mean[inverse_map] # 每一个点对应的区域均值
            features[I_index,3]= I_mean_low[I_index]

        if self._with_distance:
            points_dist = torch.norm(features[:, :3], 2, 1, keepdim=True)
            features_ls.append(points_dist)
            voxel_dict['depth'] = points_dist

        # Find distance of x, y, and z from frustum center
        if self._with_cluster_center:
            # voxel_mean = torch_scatter.scatter_mean(
            #     features, inverse_map, dim=0)
            # points_mean = voxel_mean[inverse_map]
            # f_cluster = features[:, :3] - points_mean[:, :3]
            # features_ls.append(f_cluster)
            voxel_mean = torch_scatter.scatter_mean(
                features, inverse_map, dim=0)
            points_mean = voxel_mean[inverse_map]
            f_cluster = features[:, :3] - points_mean[:, :3]
            features_ls.append(torch.norm(f_cluster[:, :3], 2, 1, keepdim=True))
            features_ls.append(f_cluster)
        if  self._with_intensity:
            # 强度差作为特征
            I = features[:,3].unsqueeze(1)
            voxel_mean = torch_scatter.scatter_mean(
                I, inverse_map, dim=0)
            I_mean = voxel_mean[inverse_map]
            I_cluster = I-I_mean
            features_ls.append(I_cluster)
        # Combine together feature decorations
        features = torch.cat(features_ls, dim=-1)
        if self.pre_norm is not None:
            features = self.pre_norm(features)

        point_feats = []
        for ffe in self.ffe_layers:
            features = ffe(features) # 全局关联
            point_feats.append(features)


        # TODO局部通道注意力的应用
        # point_feats = []
        # for i, ffe in enumerate(self.ffe_layers):
        #     features = ffe(features)
        #     if i >= len(self.ffe_layers) // 2:
        #         features = self.lca_layers[i](features, inverse_map)
        #     point_feats.append(features)

        # features = torch.cat([point_feats[-2], point_feats[-1]], dim=-1)

        voxel_feats = torch_scatter.scatter_max(features, inverse_map, dim=0)[0]

        voxel_feats_mean = torch_scatter.scatter_mean(features,inverse_map, dim=0)



        if self.compression_layers is not None:
            ffff = torch.cat([voxel_feats, voxel_feats_mean], dim=-1)
            voxel_feats = self.compression_layers(ffff)


        voxel_dict['voxel_feats'] = voxel_feats
        voxel_dict['voxel_coors'] = voxel_coors
        voxel_dict['inverse_map'] = inverse_map
        voxel_dict['point_feats'] = point_feats

        return voxel_dict
