from typing import List, Optional, Sequence

import numpy as np
import torch
from mmcv.transforms import BaseTransform, Compose
from mmdet3d.registry import TRANSFORMS
from mmengine.evaluator import BaseMetric
from mmengine.utils import is_list_of

from .hough_voting import point_cloud_to_range_image_KITTI
@TRANSFORMS.register_module()
class FrustumMix(BaseTransform):

    def __init__(self,
                 H: int,
                 W: int,
                 fov_up: float,
                 fov_down: float,
                 num_areas: List[int],
                 pre_transform: Optional[Sequence[dict]] = None,
                 prob: float = 1.0) -> None:
        assert is_list_of(num_areas, int)
        self.num_areas = num_areas
        self.H = H
        self.W = W
        self.fov_up = fov_up / 180 * np.pi
        self.fov_down = fov_down / 180 * np.pi
        self.fov = abs(self.fov_down) + abs(self.fov_up)

        self.prob = prob
        if pre_transform is None:
            self.pre_transform = pre_transform
        else:
            self.pre_transform = Compose(pre_transform)


    def frustum_vertical_mix_transform(self, input_dict: dict,
                                       mix_results: dict) -> dict:
        points = input_dict['points']
        pts_semantic_mask = input_dict['pts_semantic_mask']

        mix_points = mix_results['points']
        mix_pts_semantic_mask = mix_results['pts_semantic_mask']
        RV = point_cloud_to_range_image_KITTI(                 width=self.W,
                                                               grid_sizes=[1, self.W, self.W, ],
                                                               pc_range=[-51.2, -51.2, -3., 51.2, 51.2, 1.],
                                                               log=False,
                                                               inverse=False)
        # depth = torch.linalg.norm(points.coord[:, :3], 2, dim=1)
        # pitch = torch.arcsin(points.coord[:, 2] / depth)
        # coors = 1.0 - (pitch + abs(self.fov_down)) / self.fov
        # coors *= self.H
        # coors = torch.floor(coors)
        # coors = torch.clamp(coors, min=0, max=self.H - 1).type(torch.int64)
        _ , coors = RV.__call__(points.tensor)

        # mix_depth = torch.linalg.norm(mix_points.coord[:, :3], 2, dim=1)
        # mix_pitch = torch.arcsin(mix_points.coord[:, 2] / mix_depth)
        # mix_coors = 1.0 - (mix_pitch + abs(self.fov_down)) / self.fov
        # mix_coors *= self.H
        # mix_coors = torch.floor(mix_coors)
        # mix_coors = torch.clamp(
        #     mix_coors, min=0, max=self.H - 1).type(torch.int64)
        _, mix_coors = RV.__call__(mix_points.tensor)

        num_areas = np.random.choice(self.num_areas, size=1)[0]
        row_list = np.linspace(0, self.H, num_areas + 1, dtype=np.int64)
        out_points = []
        out_pts_semantic_mask = []
        for i in range(num_areas):
            start_row = row_list[i]
            end_row = row_list[i + 1]
            if i % 2 == 0:
                idx = (coors >= start_row) & (coors < end_row)
                out_points.append(points[idx])
                out_pts_semantic_mask.append(pts_semantic_mask[idx.numpy()])
            else:
                idx = (mix_coors >= start_row) & (mix_coors < end_row)
                out_points.append(mix_points[idx])
                out_pts_semantic_mask.append(
                    mix_pts_semantic_mask[idx.numpy()])
        out_points = points.cat(out_points)
        out_pts_semantic_mask = np.concatenate(out_pts_semantic_mask, axis=0)
        input_dict['points'] = out_points
        input_dict['pts_semantic_mask'] = out_pts_semantic_mask
        return input_dict

    def frustum_horizontal_mix_transform(self, input_dict: dict,
                                         mix_results: dict) -> dict:
        points = input_dict['points']
        pts_semantic_mask = input_dict['pts_semantic_mask']

        mix_points = mix_results['points']
        mix_pts_semantic_mask = mix_results['pts_semantic_mask']
        RV = point_cloud_to_range_image_KITTI(width=self.W,
                                              grid_sizes=[1, self.W, self.W, ],
                                              pc_range=[-51.2, -51.2, -3., 51.2, 51.2, 1.],
                                              log=False,
                                              inverse=False)
        # yaw = -torch.atan2(points.coord[:, 1], points.coord[:, 0])
        # coors = 0.5 * (yaw / np.pi + 1.0)
        # coors *= self.W
        # coors = torch.floor(coors)
        # coors = torch.clamp(coors, min=0, max=self.W - 1).type(torch.int64)
        coors , _ = RV.__call__(points.tensor)

        # mix_yaw = -torch.atan2(mix_points.coord[:, 1], mix_points.coord[:, 0])
        # mix_coors = 0.5 * (mix_yaw / np.pi + 1.0)
        # mix_coors *= self.W
        # mix_coors = torch.floor(mix_coors)
        # mix_coors = torch.clamp(
        #     mix_coors, min=0, max=self.W - 1).type(torch.int64)
        mix_coors , _ = RV.__call__(mix_points.tensor)

        start_col = np.random.randint(0, self.W // 2)
        end_col = start_col + self.W // 2

        idx = (coors < start_col) | (coors >= end_col)
        mix_idx = (mix_coors >= start_col) & (mix_coors < end_col)
        pass
        out_points = points.cat([points[idx], mix_points[mix_idx]])
        out_pts_semantic_mask = np.concatenate(
            (pts_semantic_mask[idx.numpy()],
             mix_pts_semantic_mask[mix_idx.numpy()]),
            axis=0)
        input_dict['points'] = out_points
        input_dict['pts_semantic_mask'] = out_pts_semantic_mask
        return input_dict

    def transform(self, input_dict: dict) -> dict:
        if np.random.rand() > self.prob:
            return input_dict

        assert 'dataset' in input_dict, \
            '`dataset` is needed to pass through FrustumMix, while not found.'
        dataset = input_dict['dataset']

        # get index of other point cloud
        index = np.random.randint(0, len(dataset))

        mix_results = dataset.get_data_info(index)

        if self.pre_transform is not None:
            # pre_transform may also require dataset
            mix_results.update({'dataset': dataset})
            # before frustummix need to go through the necessary pre_transform
            mix_results = self.pre_transform(mix_results)
            mix_results.pop('dataset')

        if np.random.rand() > 0.5:
            # frustummix along vertical direction
            input_dict = self.frustum_vertical_mix_transform(
                input_dict, mix_results)
        else:
            # frustummix along horizontal direction
            input_dict = self.frustum_horizontal_mix_transform(
                input_dict, mix_results)
        return input_dict

    def __repr__(self) -> str:
        """str: Return a string that describes the module."""
        repr_str = self.__class__.__name__
        repr_str += f'(H={self.H}, '
        repr_str += f'W={self.W}, '
        repr_str += f'fov_up={self.fov_up}, '
        repr_str += f'fov_down={self.fov_down}, '
        repr_str += f'num_areas={self.num_areas}, '
        repr_str += f'pre_transform={self.pre_transform}, '
        repr_str += f'prob={self.prob})'
        return repr_str

# @TRANSFORMS.register_module()
# class RangeInterpolation(BaseTransform):
#
#     def __init__(self,
#                  H: int = 64,
#                  W: int = 2048,
#                  fov_up: float = 3.0,
#                  fov_down: float = -25.0,
#                  ignore_index: int = 19) -> None:
#         self.H = H
#         self.W = W
#         self.fov_up = fov_up / 180.0 * np.pi
#         self.fov_down = fov_down / 180.0 * np.pi
#         self.fov = abs(self.fov_down) + abs(self.fov_up)
#         self.ignore_index = ignore_index
#
#     def transform(self, input_dict: dict) -> dict:
#         points_numpy = input_dict['points'].detach().cpu().numpy()
#         input_dict['num_points'] = points_numpy.shape[0]
#
#         # Initialize with -1, using float32 for image data
#         proj_image = np.full((self.H, self.W, 4), -1, dtype=np.float32)
#         # Initialize with -1, using int64 for indices
#         proj_idx = np.full((self.H, self.W), -1, dtype=np.int64)
#
#         RV = point_cloud_to_range_image_KITTI_numpy(
#             width=self.W,
#             grid_sizes=[1, self.W, self.W, ],
#             pc_range=[-25.6, -25.6, -3., 25.6, 25.6, 1.],
#             log=False,
#             inverse=False
#         )
#
#         # Get depth of all points
#         depth = np.linalg.norm(points_numpy[:, :3], 2, axis=1)
#
#         # Get projection coordinates
#         proj_x, proj_y = RV.__call__(points_numpy)
#
#         # Ensure proj_x and proj_y are int64 and within bounds
#         proj_x = np.clip(proj_x.astype(np.int64), 0, self.W - 1)
#         proj_y = np.clip(proj_y.astype(np.int64), 0, self.H - 1)
#
#         # Order in decreasing depth
#         # Using advanced indexing to directly place points
#         indices = np.arange(depth.shape[0])
#         order = np.argsort(depth)[::-1]  # Sorts indices
#
#         # Apply order to projection coordinates and original indices
#         ordered_proj_y = proj_y[order]
#         ordered_proj_x = proj_x[order]
#         ordered_indices = indices[order]
#         ordered_points_numpy = points_numpy[order]
#
#         # Populate proj_idx and proj_image using ordered indices directly
#         # This will handle duplicates by taking the point with largest depth (farthest)
#         proj_idx[ordered_proj_y, ordered_proj_x] = ordered_indices
#         proj_image[ordered_proj_y, ordered_proj_x] = ordered_points_numpy
#
#         proj_mask = (proj_idx != -1).astype(np.int32)  # Updated to check for -1
#
#         proj_sem_label = None
#         if 'pts_semantic_mask' in input_dict:
#             pts_semantic_mask = np.array(input_dict['pts_semantic_mask'], copy=True)
#             proj_sem_label = np.full((self.H, self.W),
#                                      self.ignore_index,
#                                      dtype=np.int64)
#             # Apply order to semantic mask and populate proj_sem_label
#             proj_sem_label[ordered_proj_y, ordered_proj_x] = pts_semantic_mask[order]
#
#         # --- Vectorized Interpolation ---
#         # Find pixels that are not masked but have masked neighbors
#         # We need to find (y, x) where proj_mask[y, x] == 0 but proj_mask[y, x-1] == 1 and proj_mask[y, x+1] == 1
#
#         # Create shifted masks to find neighbors
#         mask_left = np.zeros_like(proj_mask)
#         mask_right = np.zeros_like(proj_mask)
#         mask_left[:, 1:] = proj_mask[:, :-1]
#         mask_right[:, :-1] = proj_mask[:, 1:]
#
#         # Identify pixels that need interpolation
#         # Condition: current pixel is unmasked (0), left neighbor is masked (1), right neighbor is masked (1)
#         interp_condition = (proj_mask == 0) & (mask_left == 1) & (mask_right == 1)
#
#         # Get (y, x) coordinates of pixels that need interpolation
#         interp_y, interp_x = np.where(interp_condition)
#
#         if interp_y.size > 0:
#             # Get points from left and right neighbors for these pixels
#             points_left = proj_image[interp_y, interp_x - 1, :]
#             points_right = proj_image[interp_y, interp_x + 1, :]
#
#             # Calculate mean points
#             interpolated_points_data = (points_left + points_right) / 2.0
#
#             # Update proj_image and proj_mask for interpolated points
#             proj_image[interp_y, interp_x] = interpolated_points_data
#             proj_mask[interp_y, interp_x] = 1  # Mark as masked after interpolation
#
#             # Semantic label interpolation
#             if 'pts_semantic_mask' in input_dict:
#                 labels_left = proj_sem_label[interp_y, interp_x - 1]
#                 labels_right = proj_sem_label[interp_y, interp_x + 1]
#
#                 # If labels are the same, use that label, otherwise use ignore_index
#                 interpolated_labels_data = np.where(
#                     labels_left == labels_right,
#                     labels_left,
#                     self.ignore_index
#                 )
#                 proj_sem_label[interp_y, interp_x] = interpolated_labels_data
#
#         # Concatenate interpolated points and labels to original data
#         if interp_y.size > 0:
#             # Need to get the actual interpolated points from proj_image after updates
#             # Or use interpolated_points_data directly which is more efficient
#             points_numpy = np.vstack((points_numpy, interpolated_points_data.astype(np.float32)))
#             input_dict['points'] = input_dict['points'].new_point(points_numpy)
#
#             if 'pts_semantic_mask' in input_dict:
#                 pts_semantic_mask = np.concatenate((pts_semantic_mask, interpolated_labels_data.astype(np.int64)),
#                                                    axis=0)
#                 input_dict['pts_semantic_mask'] = pts_semantic_mask
#
#         return input_dict
#
#     def __repr__(self) -> str:
#         """str: Return a string that describes the module."""
#         repr_str = self.__class__.__name__
#         repr_str += f'(H={self.H}, '
#         repr_str += f'W={self.W}, '
#         repr_str += f'fov_up={self.fov_up}, '
#         repr_str += f'fov_down={self.fov_down}, '
#         repr_str += f'ignore_index={self.ignore_index})'
#         return repr_str

@TRANSFORMS.register_module()
class point_cloud_to_range_image_numpy:
    def __init__(self,
                 width=1024,
                 grid_sizes=[1, 1024, 1024],
                 pc_range=[-25.6, -25.6, -3., 25.6, 25.6, 1.],
                 log=False,
                 normalize_volume_densities=True,
                 inverse=False):
        self.height = None
        self.zenith = None
        self.incl = None
        self.range_fill_value = np.array([100, 0])
        self.width = width
        self.grid_sizes = grid_sizes
        self.pc_range = pc_range
        self.log = log
        self.normalize_volume_densities = normalize_volume_densities
        self.inverse = inverse
        self.mean = 20.
        self.std = 40.

    def get_row_inds(self, pc):
        raise NotImplementedError

    def __call__(self, pc):
        row_inds = self.get_row_inds(pc)

        azi = np.arctan2(pc[:, 1], pc[:, 0])  # 方位角
        col_inds = self.width - 1.0 + 0.5 - (azi + np.pi) / (2.0 * np.pi) * self.width
        col_inds = np.round(col_inds).astype(np.int32)
        col_inds = np.clip(col_inds, 0, self.width - 1)

        return col_inds, row_inds

@TRANSFORMS.register_module()
class point_cloud_to_range_image_KITTI_numpy(point_cloud_to_range_image_numpy):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.height = np.array(
            [0.20966667, 0.2092, 0.2078, 0.2078, 0.2078,
             0.20733333, 0.20593333, 0.20546667, 0.20593333, 0.20546667,
             0.20453333, 0.205, 0.2036, 0.20406667, 0.2036,
             0.20313333, 0.20266667, 0.20266667, 0.20173333, 0.2008,
             0.2008, 0.2008, 0.20033333, 0.1994, 0.20033333,
             0.19986667, 0.1994, 0.1994, 0.19893333, 0.19846667,
             0.19846667, 0.19846667, 0.12566667, 0.1252, 0.1252,
             0.12473333, 0.12473333, 0.1238, 0.12333333, 0.1238,
             0.12286667, 0.1224, 0.12286667, 0.12146667, 0.12146667,
             0.121, 0.12053333, 0.12053333, 0.12053333, 0.12006667,
             0.12006667, 0.1196, 0.11913333, 0.11866667, 0.1182,
             0.1182, 0.1182, 0.11773333, 0.11726667, 0.11726667,
             0.1168, 0.11633333, 0.11633333, 0.1154],
            dtype=np.float32
        )
        self.zenith = np.array([
            0.03373091, 0.02740409, 0.02276443, 0.01517224, 0.01004049,
            0.00308099, -0.00155868, -0.00788549, -0.01407172, -0.02103122,
            -0.02609267, -0.032068, -0.03853542, -0.04451074, -0.05020488,
            -0.0565317, -0.06180405, -0.06876355, -0.07361411, -0.08008152,
            -0.08577566, -0.09168069, -0.09793721, -0.10398284, -0.11052055,
            -0.11656618, -0.12219002, -0.12725147, -0.13407038, -0.14067839,
            -0.14510716, -0.15213696, -0.1575499, -0.16711043, -0.17568678,
            -0.18278688, -0.19129293, -0.20247031, -0.21146846, -0.21934183,
            -0.22763699, -0.23536977, -0.24528179, -0.25477201, -0.26510582,
            -0.27326038, -0.28232882, -0.28893683, -0.30004392, -0.30953414,
            -0.31993824, -0.32816311, -0.33723155, -0.34447224, -0.352908,
            -0.36282001, -0.37216965, -0.38292524, -0.39164219, -0.39895318,
            -0.40703745, -0.41835542, -0.42777535, -0.43621111
        ], dtype=np.float32)
        self.incl = -self.zenith
        self.H = 64

    def get_row_inds(self, pc):
        xy_norm = np.linalg.norm(pc[:, :2], axis=1)  # (N,)

        # error_list = []
        # for i in range(len(self.incl)):
        #     h = self.height[i]
        #     theta = self.incl[i]
        #     error = np.abs(theta - np.arctan2(h - pc[:, 2], xy_norm))
        #     error_list.append(error)
        h = np.array(self.height)[:, None]    # 变成 (N,1)
        theta = np.array(self.incl)[:, None]  # 变成 (N,1)

        # pc[:,2] 和 xy_norm 假设是 (M,)
        z = pc[:, 2][None, :]  # 变成 (1,M)
        xy = xy_norm[None, :]  # 变成 (1,M)

        # 广播计算 (N, M) 结果
        error = np.abs(theta - np.arctan2(h - z, xy))
        error_list = list(error)  # 每一行对应原来循环中的 error

        all_error = np.stack(error_list, axis=-1)
        row_inds = np.argmin(all_error, axis=-1)

        return row_inds

import traceback
from torch import Tensor
import logging
import gc
logger = logging.getLogger(__name__)
@TRANSFORMS.register_module()
class RangeInterpolation(BaseTransform):

    def __init__(self,
                 H: int = 64,
                 W: int = 2048,
                 fov_up: float = 3.0,
                 fov_down: float = -25.0,
                 ignore_index: int = 19,
                 max_points: int = 400000) -> None:  # 添加最大点数限制
        self.H = H
        self.W = W
        self.fov_up = fov_up / 180.0 * torch.pi
        self.fov_down = fov_down / 180.0 * torch.pi
        self.fov = abs(self.fov_down) + abs(self.fov_up)
        self.ignore_index = ignore_index
        self.max_points = max_points  # 防止内存溢出的安全限制

        # 预计算网格坐标用于向量化操作
        self.y_grid, self.x_grid = torch.meshgrid(
            torch.arange(self.H, dtype=torch.float32),
            torch.arange(self.W, dtype=torch.float32),
            indexing='ij'
        )
        self.y_grid = self.y_grid.unsqueeze(-1)
        self.x_grid = self.x_grid.unsqueeze(-1)

    def _safe_tensor_conversion(self, data, device='cpu'):
        """安全地将数据转换为张量"""
        try:
            if isinstance(data, Tensor):
                return data.to(device)
            elif hasattr(data, 'numpy'):
                return torch.from_numpy(data.numpy()).to(device)
            else:
                return torch.tensor(data, device=device)
        except Exception as e:
            logger.warning(f"张量转换失败: {e}")
            return None

    def _safe_memory_cleanup(self):
        """安全地清理内存"""
        try:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as e:
            logger.warning(f"内存清理失败: {e}")

    def transform(self, input_dict: dict) -> dict:
        init_input_dict = input_dict.copy()  # 创建原始数据的深拷贝

        try:
            # 安全检查输入数据
            if 'points' not in input_dict:
                logger.warning("输入数据缺少 'points' 键")
                return init_input_dict

            # 安全地获取点和设备信息
            points_data = input_dict['points']
            device = points_data.device if hasattr(points_data, 'device') else 'cpu'

            # 安全转换为张量
            points = self._safe_tensor_conversion(points_data, device)
            if points is None:
                return init_input_dict

            # 检查点数是否超过安全限制
            if points.shape[0] > self.max_points:
                logger.warning(f"点数超过安全限制 ({points.shape[0]} > {self.max_points}), 跳过插值")
                return init_input_dict

            input_dict['num_points'] = points.shape[0]

            # 初始化投影图像和索引
            proj_image = torch.full((self.H, self.W, points.shape[1]), -1,
                                    dtype=torch.float32, device=device)
            proj_idx = torch.full((self.H, self.W), -1,
                                  dtype=torch.int64, device=device)

            # 安全计算深度
            try:
                depth = torch.norm(points[:, :3], dim=1)
                # 检查深度值是否有效
                if torch.any(torch.isnan(depth)) or torch.any(depth <= 0):
                    logger.warning("深度计算出现无效值，跳过插值")
                    return init_input_dict
            except Exception as e:
                logger.warning(f"深度计算失败: {e}")
                return init_input_dict

            # 安全计算角度
            try:
                yaw = -torch.atan2(points[:, 1], points[:, 0])
                pitch = torch.asin(points[:, 2] / depth)

                # 检查角度值是否有效
                if torch.any(torch.isnan(yaw)) or torch.any(torch.isnan(pitch)):
                    logger.warning("角度计算出现无效值，跳过插值")
                    return init_input_dict
            except Exception as e:
                logger.warning(f"角度计算失败: {e}")
                return init_input_dict

            # 获取图像坐标投影
            proj_x = 0.5 * (yaw / np.pi + 1.0)
            proj_y = 1.0 - (pitch + abs(self.fov_down)) / self.fov

            # 缩放到图像大小
            proj_x *= self.W
            proj_y *= self.H

            # 取整并限制范围
            proj_x = torch.floor(proj_x)
            proj_x = torch.clamp(proj_x, 0, self.W - 1).long()
            proj_y = torch.floor(proj_y)
            proj_y = torch.clamp(proj_y, 0, self.H - 1).long()

            # 按深度排序（从大到小）
            indices = torch.arange(depth.shape[0], device=device)
            order = torch.argsort(depth, descending=True)

            # 填充投影图像和索引
            proj_idx[proj_y[order], proj_x[order]] = indices[order]
            proj_image[proj_y[order], proj_x[order]] = points[order]
            proj_mask = (proj_idx >= 0).int()

            # 安全处理语义掩码
            proj_sem_label = None
            pts_semantic_mask = None
            if 'pts_semantic_mask' in input_dict:
                try:
                    pts_semantic_mask = self._safe_tensor_conversion(
                        input_dict['pts_semantic_mask'], device)
                    if pts_semantic_mask is not None:
                        proj_sem_label = torch.full((self.H, self.W), self.ignore_index,
                                                    dtype=torch.int64, device=device)
                        proj_sem_label[proj_y[order], proj_x[order]] = pts_semantic_mask[order]
                except Exception as e:
                    logger.warning(f"语义掩码处理失败: {e}")
                    # 继续处理，但不使用语义信息

            # 找出需要插值的像素位置
            invalid_mask = (proj_mask == 0)

            # 检查左右邻居是否有效
            left_valid = torch.zeros_like(proj_mask, dtype=torch.bool)
            right_valid = torch.zeros_like(proj_mask, dtype=torch.bool)

            # 设置边界条件
            left_valid[:, 1:] = (proj_mask[:, :-1] == 1)
            right_valid[:, :-1] = (proj_mask[:, 1:] == 1)

            # 找出可以插值的位置: 当前像素无效且左右邻居都有效
            interpolate_mask = invalid_mask & left_valid & right_valid

            # 获取可以插值的坐标
            y_coords, x_coords = torch.where(interpolate_mask)

            interpolated_points = []
            interpolated_labels = []

            if len(y_coords) > 0:
                try:
                    # 计算插值点
                    left_points = proj_image[y_coords, x_coords - 1]
                    right_points = proj_image[y_coords, x_coords + 1]
                    mean_points = (left_points + right_points) / 2

                    # 更新投影图像和掩码
                    proj_image[y_coords, x_coords] = mean_points
                    proj_mask[y_coords, x_coords] = 1

                    # 收集插值点
                    interpolated_points = mean_points

                    if proj_sem_label is not None and pts_semantic_mask is not None:
                        # 处理语义标签
                        left_labels = proj_sem_label[y_coords, x_coords - 1]
                        right_labels = proj_sem_label[y_coords, x_coords + 1]

                        # 确定插值标签
                        same_mask = (left_labels == right_labels)
                        cur_labels = torch.where(same_mask, left_labels,
                                                 torch.tensor(self.ignore_index, device=device))

                        # 更新投影语义标签
                        proj_sem_label[y_coords, x_coords] = cur_labels

                        # 收集插值标签
                        interpolated_labels = cur_labels
                except Exception as e:
                    logger.warning(f"插值计算失败: {e}")
                    # 继续处理，但不添加插值点

            # 安全拼接所有插值点和标签
            try:
                if len(interpolated_points) > 0:
                    # 检查插值后点数是否超过限制
                    if points.shape[0] + len(interpolated_points) > self.max_points:
                        logger.warning(f"插值后点数超过安全限制，跳过插值")
                        return init_input_dict

                    points = torch.cat([points, interpolated_points], dim=0)
                    input_dict['points'] = input_dict['points'].new_point(points.detach().cpu().numpy())

                    if (pts_semantic_mask is not None and
                            len(interpolated_labels) > 0):
                        pts_semantic_mask = torch.cat([pts_semantic_mask, interpolated_labels], dim=0)
                        input_dict['pts_semantic_mask'] = pts_semantic_mask
            except Exception as e:
                logger.warning(f"数据拼接失败: {e}")
                return init_input_dict

            # 清理内存
            self._safe_memory_cleanup()

            return input_dict

        except Exception as e:
            logger.error(f"[RangeInterpolation] 插值失败: {e}")
            logger.error(traceback.format_exc())
            # 清理内存
            self._safe_memory_cleanup()
            return init_input_dict  # 直接返回原始数据

    def __repr__(self) -> str:
        """str: Return a string that describes the module."""
        repr_str = self.__class__.__name__
        repr_str += f'(H={self.H}, '
        repr_str += f'W={self.W}, '
        repr_str += f'fov_up={self.fov_up}, '
        repr_str += f'fov_down={self.fov_down}, '
        repr_str += f'ignore_index={self.ignore_index}, '
        repr_str += f'max_points={self.max_points})'
        return repr_str


@TRANSFORMS.register_module()
class InstanceCopy(BaseTransform):

    def __init__(self,
                 instance_classes: List[int],
                 pre_transform: Optional[Sequence[dict]] = None,
                 prob: float = 1.0) -> None:
        assert is_list_of(instance_classes, int), \
            'instance_classes should be a list of int'
        self.instance_classes = instance_classes
        self.prob = prob
        if pre_transform is None:
            self.pre_transform = None
        else:
            self.pre_transform = Compose(pre_transform)

    def copy_instance(self, input_dict: dict, mix_results: dict) -> dict:
        points = input_dict['points']
        pts_semantic_mask = input_dict['pts_semantic_mask']

        mix_points = mix_results['points']
        mix_pts_semantic_mask = mix_results['pts_semantic_mask']

        concat_points = [points]
        concat_pts_semantic_mask = [pts_semantic_mask]
        for instance_class in self.instance_classes:
            mix_idx = mix_pts_semantic_mask == instance_class
            concat_points.append(mix_points[mix_idx])
            concat_pts_semantic_mask.append(mix_pts_semantic_mask[mix_idx])
        points = points.cat(concat_points)
        pts_semantic_mask = np.concatenate(concat_pts_semantic_mask, axis=0)

        input_dict['points'] = points
        input_dict['pts_semantic_mask'] = pts_semantic_mask
        return input_dict

    def transform(self, input_dict: dict) -> dict:
        if np.random.rand() > self.prob:
            return input_dict

        assert 'dataset' in input_dict
        dataset = input_dict['dataset']

        # get index of other point cloud
        index = np.random.randint(0, len(dataset))

        mix_results = dataset.get_data_info(index)

        if self.pre_transform is not None:
            # pre_transform may also require dataset
            mix_results.update({'dataset': dataset})
            # before instancecopy need to go through
            # the necessary pre_transform
            mix_results = self.pre_transform(mix_results)
            mix_results.pop('dataset')

        input_dict = self.copy_instance(input_dict, mix_results)
        return input_dict

    def __repr__(self) -> str:
        """str: Return a string that describes the module."""
        repr_str = self.__class__.__name__
        repr_str += f'(instance_classes={self.instance_classes}, '
        repr_str += f'pre_transform={self.pre_transform}, '
        repr_str += f'prob={self.prob})'
        return repr_str


from mmengine.registry import METRICS  # MMEngine 中的指标注册器

@METRICS.register_module()
class NoOpEvaluator(BaseMetric):  # 和 SegMetric 同级
    def __init__(self, **kwargs):
        super().__init__()

    def reset(self):
        """重置状态，但不做任何操作"""
        pass

    def process(self, data_batch, data_samples):
        """处理批次数据，但不做任何操作"""
        pass

    def evaluate(self, **kwargs):
        """返回空结果"""
        return {}

    def compute_metrics(self, results):
        """空操作，直接返回空字典"""
        return {}
