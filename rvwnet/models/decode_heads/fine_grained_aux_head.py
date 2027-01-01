import torch
import torch.nn as nn
from mmengine.model import BaseModule
from mmengine.registry import MODELS


@MODELS.register_module()
class FineGrainedAuxHead(BaseModule):

    def __init__(self,
                 point_in_channels: int,
                 pixel_in_channels: int,
                 hidden_channels: int = 64,
                 ignore_index: int = 19,
                 loss_weight: float = 0.2,
                 bicyclist_id: int = 6,
                 motorcyclist_id: int = 7,
                 road_id: int = 8,
                 parking_id: int = 9,
                 sidewalk_id: int = 10,
                 other_ground_id: int = 11,
                 loss_ce_rider: dict = dict(
                     type='mmdet.CrossEntropyLoss',
                     use_sigmoid=False,
                     class_weight=[0.2, 1.0, 3.0],
                     loss_weight=1.0),
                 loss_ce_ground: dict = dict(
                     type='mmdet.CrossEntropyLoss',
                     use_sigmoid=False,
                     class_weight=[0.1, 1.0, 1.0, 1.0, 3.0],
                     loss_weight=1.0),
                 **kwargs):
        super().__init__(**kwargs)

        self.ignore_index = ignore_index
        self.loss_weight = loss_weight

        self.bicyclist_id = bicyclist_id
        self.motorcyclist_id = motorcyclist_id
        self.road_id = road_id
        self.parking_id = parking_id
        self.sidewalk_id = sidewalk_id
        self.other_ground_id = other_ground_id

        self.fuse = nn.Sequential(
            nn.Linear(point_in_channels + pixel_in_channels, hidden_channels, bias=False),
            nn.BatchNorm1d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
        )
        self.rider_cls = nn.Linear(hidden_channels, 3)
        self.ground_cls = nn.Linear(hidden_channels, 5)

        self.loss_rider = MODELS.build(loss_ce_rider)
        self.loss_ground = MODELS.build(loss_ce_ground)

    def _sample_pixel_feats(self, pixel_feats, pts_coors):
        b = pts_coors[:, 0].long()
        y = pts_coors[:, 1].long()
        x = pts_coors[:, 2].long()
        return pixel_feats[b, :, y, x]

    def _remap_labels(self, gt, mapping):
        out = torch.full_like(gt, self.ignore_index)
        valid = torch.zeros_like(gt, dtype=torch.bool)

        for new_id, old_id in mapping.items():
            mask = (gt == old_id)
            out[mask] = new_id
            valid |= mask

        out[(~valid) & (gt != self.ignore_index)] = 0
        return out

    def forward(self, voxel_dict: dict):
        aux_feats = voxel_dict['aux_feats']
        point_feats = aux_feats['point_feats']
        pixel_feats = aux_feats['pixel_feats']
        pts_coors = aux_feats['pts_coors']

        pixel_point_feats = self._sample_pixel_feats(pixel_feats, pts_coors)
        fused = torch.cat([point_feats, pixel_point_feats], dim=1)
        fused = self.fuse(fused)

        rider_logits = self.rider_cls(fused)
        ground_logits = self.ground_cls(fused)
        return rider_logits, ground_logits

    def loss(self, voxel_dict: dict, batch_data_samples, train_cfg=None, **kwargs):
        rider_logits, ground_logits = self.forward(voxel_dict)

        gt = torch.cat([
            data_sample.gt_pts_seg.pts_semantic_mask
            for data_sample in batch_data_samples
        ], dim=0).long()

        rider_gt = self._remap_labels(gt, {
            1: self.bicyclist_id,
            2: self.motorcyclist_id,
        })

        ground_gt = self._remap_labels(gt, {
            1: self.road_id,
            2: self.parking_id,
            3: self.sidewalk_id,
            4: self.other_ground_id,
        })

        loss_r = self.loss_rider(
            rider_logits, rider_gt, ignore_index=self.ignore_index)
        loss_g = self.loss_ground(
            ground_logits, ground_gt, ignore_index=self.ignore_index)

        return {
            'loss_aux_rider': loss_r * self.loss_weight,
            'loss_aux_ground': loss_g * self.loss_weight,
        }
