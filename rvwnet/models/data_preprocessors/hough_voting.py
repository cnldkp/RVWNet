import cv2
import numpy
import numpy as np
import torch

from typing import Optional, Tuple,Any

from plyfile import PlyData
import torch_scatter

@torch.no_grad()
def adjust_columns_by_range_intensity(
    pc: torch.Tensor,
    row_inds: torch.Tensor,
    col_inds: torch.Tensor,
    width: int,
    range_bins: torch.Tensor = None,
    wrap: bool = True,
    #
    # 强度次级平移相关参数（可选）
    use_intensity: bool = True,
    intensity_bins: str = "quantile",          # "quantile" | "fixed" | "none"
    intensity_bins_values: torch.Tensor = None,# 当 intensity_bins=="fixed" 时生效，如 torch.tensor([0.2, 0.5, 0.8])
    max_intensity_shift: int = 2,              # 强度分档带来的额外最多右移列数
):
    """
    根据“距离分桶 + 强度参照”把同一 (row, col) 集合内的点拆到相邻列，降低远近/强度差带来的冲突与噪声。

    Args:
        pc: (N,3/4/...) 点云，至少前三维为 x,y,z；若有强度在第4维（pc[:,3]）。
        row_inds: (N,) 行索引（已由你的 get_row_inds 计算好）。
        col_inds: (N,) 列索引（已由你的 __call__ 里根据方位角计算好）。
        width: 投影图的列数（图像宽度）。
        range_bins: 距离分桶边界，一维张量升序，如 tensor([0,5,10,15,20,30,40,60,80,120])。
                    若为 None，则使用一个较通用的默认边界。
        wrap: True -> 列平移后做取余环绕；False -> 夹紧到 [0,width-1]。
        use_intensity: 是否启用强度作为次级参照。
        intensity_bins: 强度分桶策略：
            - "quantile": 基于分位数自适应生成分桶（对不同传感器自适应性更好）；
            - "fixed": 使用 intensity_bins_values 指定的固定边界；
            - "none": 不做强度次级平移。
        intensity_bins_values: 当 intensity_bins=="fixed" 时提供，如 tensor([0.1, 0.3, 0.6, 0.85])。
        max_intensity_shift: 强度分档带来的最多额外右移列数（防止漂移太多）。

    Returns:
        col_inds_adj: (N,) 调整后的列索引（int32）。
    """
    # ---- 设备/类型准备 ----
    device = row_inds.device
    col_inds = col_inds.to(torch.int32)
    row_inds = row_inds.to(torch.int64)  # 用于构键
    width_t = int(width)

    # ---- 距离分桶（主平移）----
    r = torch.norm(pc[:, :3], dim=1)
    if range_bins is None:
        # 默认：近处更细，远处更粗；请按你的数据量程自行调整
        # 单位保持与你的坐标一致（米）
        range_bins = torch.tensor([0., 5., 10., 15., 20., 30., 40., 60., 80., 120., 200.],
                                  dtype=r.dtype, device=r.device)
    else:
        range_bins = range_bins.to(device=r.device, dtype=r.dtype)

    bin_idx = torch.bucketize(r, range_bins, right=False)  # (N,)
    bin_idx = torch.clamp(bin_idx, 0, len(range_bins))     # 保险起见

    # 以 (row, col) 为组键，计算每组最小桶号作为基准
    key = row_inds * width_t + col_inds.to(torch.int64)        # (N,)
    _, inverse = torch.unique(key, return_inverse=True)        # inverse: (N,)
    group_min_bin = torch_scatter.scatter_min(bin_idx, inverse, dim=0)[0]  # (n_groups,)
    base_bin = group_min_bin[inverse]                          # (N,)

    # 主偏移 = 当前点桶号 - 该组最小桶号
    offset = (bin_idx - base_bin).to(torch.int32)
    col_adj = col_inds + offset

    # 环绕/夹紧
    if wrap:
        col_adj = torch.remainder(col_adj, width_t)
    else:
        col_adj = torch.clamp(col_adj, 0, width_t - 1)

    # ---- 强度次级平移（可选）----
    if use_intensity and pc.shape[1] > 3 and intensity_bins.lower() != "none":
        I = pc[:, 3].float()

        # 生成强度分桶边界
        if intensity_bins.lower() == "quantile":
            # 用分位数做 4 档例子：20/40/60/80%
            q = torch.tensor([0.2, 0.4, 0.6, 0.8], device=I.device, dtype=I.dtype)
            # 若极端情况 I 全相等，quantile 会退化；容错处理
            if (I.max() - I.min()) < 1e-6:
                I_bins = torch.tensor([I.min() + 1e-6], device=I.device, dtype=I.dtype)
            else:
                I_bins = torch.quantile(I, q)
        elif intensity_bins.lower() == "fixed":
            assert intensity_bins_values is not None and intensity_bins_values.numel() > 0, \
                "When intensity_bins=='fixed', provide intensity_bins_values."
            I_bins = intensity_bins_values.to(device=I.device, dtype=I.dtype)
        else:
            I_bins = None

        if I_bins is not None and I_bins.numel() > 0 and max_intensity_shift > 0:
            Ibin = torch.bucketize(I, I_bins, right=False)  # (N,)

            # 以 (row, col_adj) 为组键，组内最小强度档为基准
            key2 = row_inds * width_t + col_adj.to(torch.int64)
            _, inv2 = torch.unique(key2, return_inverse=True)
            group_min_Ibin = torch_scatter.scatter_min(Ibin, inv2, dim=0)[0]
            base_Ibin = group_min_Ibin[inv2]

            # 次级偏移：限制在 [0, max_intensity_shift]
            offset_I = torch.clamp((Ibin - base_Ibin), 0, max_intensity_shift).to(torch.int32)
            col_adj = col_adj + offset_I

            # 再做一次环绕/夹紧
            if wrap:
                col_adj = torch.remainder(col_adj, width_t)
            else:
                col_adj = torch.clamp(col_adj, 0, width_t - 1)

    return col_adj.to(torch.int32)

@torch.no_grad()
def refine_columns_by_similarity(
    pc: torch.Tensor,
    row_inds: torch.Tensor,
    col_inds: torch.Tensor,
    width: int,
    neighbor_offsets: torch.Tensor = None,
    wrap: bool = True,
    use_intensity: bool = True,
    range_weight: float = 1.0,
    intensity_weight: float = 0.5,
):
    """
    依据“距离 + 强度”与邻近列的相似度，对水平投影列索引做局部纠正。

    逻辑：先按 (row, col) 聚合得到该列的平均距离/强度，再对每个点在
    邻近列上计算相似度，选择最相似的列作为最终投影列。
    """
    device = col_inds.device
    width_t = int(width)

    row_inds = row_inds.to(torch.int64)
    col_inds = col_inds.to(torch.int64)

    if neighbor_offsets is None:
        neighbor_offsets = torch.tensor([-2, -1, 0, 1, 2], device=device, dtype=torch.int64)
    else:
        neighbor_offsets = neighbor_offsets.to(device=device, dtype=torch.int64)

    # 距离与强度
    r = torch.norm(pc[:, :3], dim=1)
    if use_intensity and pc.shape[1] > 3:
        I = pc[:, 3].float()
        I_min = I.min()
        I_max = I.max()
        I_den = (I_max - I_min).clamp(min=1e-6)
        I_norm = (I - I_min) / I_den
    else:
        I_norm = None

    # 构建每个 (row, col) 的统计
    num_rows = int(row_inds.max().item()) + 1 if row_inds.numel() > 0 else 0
    num_cells = max(num_rows * width_t, 1)
    key = row_inds * width_t + col_inds
    key = torch.clamp(key, 0, num_cells - 1)

    ones = torch.ones_like(r)
    sum_r = torch_scatter.scatter_add(r, key, dim=0, dim_size=num_cells)
    cnt = torch_scatter.scatter_add(ones, key, dim=0, dim_size=num_cells)
    mean_r = sum_r / cnt.clamp(min=1.0)

    if I_norm is not None:
        sum_I = torch_scatter.scatter_add(I_norm, key, dim=0, dim_size=num_cells)
        mean_I = sum_I / cnt.clamp(min=1.0)
    else:
        mean_I = None

    valid = cnt > 0

    # 候选列（邻域）
    cand_col = col_inds[:, None] + neighbor_offsets[None, :]
    if wrap:
        cand_col = torch.remainder(cand_col, width_t)
    else:
        cand_col = torch.clamp(cand_col, 0, width_t - 1)

    cand_key = row_inds[:, None] * width_t + cand_col
    mean_r_c = mean_r[cand_key]
    valid_c = valid[cand_key]

    diff_r = (r[:, None] - mean_r_c).abs() / (mean_r_c.abs() + 1e-3)
    score = range_weight * diff_r

    if mean_I is not None:
        mean_I_c = mean_I[cand_key]
        diff_I = (I_norm[:, None] - mean_I_c).abs()
        score = score + intensity_weight * diff_I

    score = torch.where(valid_c, score, torch.full_like(score, 1e6))
    best_idx = torch.argmin(score, dim=1)
    refined_col = cand_col[torch.arange(cand_col.shape[0], device=device), best_idx]

    return refined_col.to(torch.int32)

class point_cloud_to_range_image:
    def __init__(self,
                 width=1024,
                 grid_sizes=[1, 1024, 1024, ],
                 pc_range=[-25.6, -25.6, -3., 25.6, 25.6, 1.],
                 log=False,
                 normalize_volume_densities=True,
                 inverse=False, ) -> None:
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

    def __call__(self, pc) -> Any:
        row_inds = self.get_row_inds(pc)

        azi = torch.atan2(pc[:, 1], pc[:, 0])
        col_inds = self.width - 1.0 + 0.5 - (azi + torch.pi) / (2.0 * torch.pi) * self.width
        col_inds = torch.round(col_inds).to(torch.int32)
        col_inds = torch.clamp(col_inds, min=0, max=self.width - 1)

        # gamma = 1.01  # <1 放大前向；>1 压缩前向
        # u = torch.clamp((azi + torch.pi) / (2.0 * torch.pi), 0.0, 1.0 - 1e-8).pow(gamma)
        # col_f = self.width - 1.0 + 0.5 - u * self.width
        # col_inds = torch.round(col_f).to(torch.int32)
        # col_inds = torch.clamp(col_inds, min=0, max=self.width - 1)


        #-----------------------UPdata-start----------------------------------
        #TODO
        # 基于“距离 + 强度”与邻近列相似度做局部纠正，减少远近点落在同列的冲突
        # col_inds = refine_columns_by_similarity(
        #     pc=pc,
        #     row_inds=row_inds,
        #     col_inds=col_inds,
        #     width=self.width,
        #     neighbor_offsets=None,  # 默认 [-2,-1,0,1,2]
        #     wrap=True,
        #     use_intensity=True,
        #     range_weight=1.0,
        #     intensity_weight=0.5,
        # )
        #----------------------UPdata-end------------------------------------
        # col_inds = adjust_columns_by_range_intensity(
        #     pc=pc,
        #     row_inds=row_inds,
        #     col_inds=col_inds,
        #     width=1024,
        #     # 可调参数:
        #     # range_bins=torch.tensor([...], device=pts_torch.device),
        #     wrap=True,
        #     use_intensity=True,
        #     intensity_bins="quantile",  # 或 "fixed" + intensity_bins_values=...
        #     max_intensity_shift=2
        # )

        return col_inds, row_inds

    @staticmethod
    def fill_noise(data, miss_inds, width):
        data_shift1pxl = data[:, list(range(1, width)) + [0, ], :]
        data[miss_inds, :] = data_shift1pxl[miss_inds, :]
        return data

    def process_miss_value(self, range_image):
        range_image_mask = range_image[..., 0] > 0
        height, width, _ = range_image.shape
        miss_inds = range_image[:, :, 0] == -1

        range_image = self.fill_noise(range_image, miss_inds, width)
        range_image_mask = self.fill_noise(range_image_mask[:, :, None], miss_inds, width).squeeze()

        still_miss_inds = range_image[:, :, 0] == -1

        shift_down_2px = range_image[[height - 2, height - 1] + list(range(height - 2)), :, 0]
        shift_top_2px = range_image[list(range(2, height)) + [0, 1], :, 0]
        shift_right_2px = range_image[:, [width - 2, width - 1] + list(range(width - 2)), 0]
        shift_left_2px = range_image[:, list(range(2, width)) + [0, 1], 0]

        car_window_mask = still_miss_inds & ((shift_down_2px != -1) | (shift_top_2px != -1) |
                                             (shift_right_2px != -1) | (shift_left_2px != -1))

        if self.log:
            range_image[still_miss_inds, :] = np.log2(self.range_fill_value + 1) / 6
        elif self.inverse:
            range_image[still_miss_inds, :] = np.array([1 / self.range_fill_value[0], self.range_fill_value[1]])
        else:
            range_image[still_miss_inds, :] = self.range_fill_value

            # How much are the intensity and elongation of car windows
        # range_image[car_window_mask, :] = np.array([0, 0])

        return range_image, range_image_mask, car_window_mask

    def normalize(self, range_image):
        if not self.log and not self.inverse:
            range_image[..., 0] = (range_image[..., 0] - self.mean) / self.std
        return range_image

    def to_pc_torch(self, range_images):
        '''
        range_images: Bx2xWxH
        output:
            point_cloud: BxNx4
        '''
        device = range_images.device
        incl_t = torch.from_numpy(self.incl).to(device)
        height_t = torch.from_numpy(self.height).to(device)
        batch_size, channels, width_dim, height_dim = range_images.shape

        # Extract point range and remission
        if self.log:
            point_range = 2 ** (range_images[:, 0, :, :] * 6) - 1
        elif self.inverse:
            point_range = 1 / torch.max(range_images[:, 0, :, :], torch.Tensor([0.0001]).to(device))
        else:
            point_range = range_images[:, 0, :, :] * self.std + self.mean  # BxWxH
        if range_images.shape[1] > 1:
            remission = range_images[:, 1, :, :].reshape(batch_size, -1)

        # Calculate theta
        theta = torch.pi / 2 - incl_t

        r_true = point_range

        r_true[r_true < 0] = self.range_fill_value[0]

        # Calculate z
        z = (height_t[None, None, :] - r_true * torch.sin(incl_t[None, None, :])).reshape(batch_size, -1)

        # Calculate xy_norm
        xy_norm = r_true * torch.cos(incl_t[None, None, :])

        # Calculate azi
        width = width_dim
        azi = (width - 0.5 - torch.arange(0, width, device=device)) / width * 2. * torch.pi - torch.pi

        # Calculate x and y
        x = (xy_norm * torch.cos(azi[None, :, None])).reshape(batch_size, -1)
        y = (xy_norm * torch.sin(azi[None, :, None])).reshape(batch_size, -1)

        # Concatenate the arrays to create the point cloud
        if range_images.shape[1] > 1:
            point_cloud = torch.stack([x, y, z, remission], dim=2)
        else:
            point_cloud = torch.stack([x, y, z], dim=2)

        return point_cloud

    def to_voxel(self, range_images):
        batch_size = range_images.shape[0]
        pc = self.to_pc_torch(range_images)
        grid_sizes = torch.LongTensor(self.grid_sizes).to(pc.device)
        pc_range = torch.Tensor(self.pc_range).to(pc.device)
        pc[:, :, :3] -= (pc_range[None, None, 3:] + pc_range[None, None, :3]) / 2
        pc[:, :, :3] /= (pc_range[None, None, 3:] - pc_range[None, None, :3]) / 2
        volume_densities = torch.zeros(batch_size, np.prod(self.grid_sizes), 1).to(pc.device)
        volume_features = torch.zeros(batch_size, 1, np.prod(self.grid_sizes)).to(pc.device)
        volume_features, volume_densities = _splat_points_to_volumes(pc[:, :, :3], pc[:, :, 3:], volume_densities,
                                                                     volume_features, grid_sizes)
        if self.normalize_volume_densities:
            volume_densities = torch.log(volume_densities + 1)  # normalize volume_densities
        volume_densities = volume_densities.view(batch_size, *self.grid_sizes)
        volume_features = volume_features.view(batch_size, *self.grid_sizes)
        voxel = torch.cat([volume_densities, volume_features], dim=1)
        return voxel

def _splat_points_to_volumes(
    points_3d: torch.Tensor,
    points_features: torch.Tensor,
    volume_densities: torch.Tensor,
    volume_features: torch.Tensor,
    grid_sizes: torch.LongTensor,
    min_weight: float = 1e-4,
    mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Convert a batch of point clouds to a batch of volumes using trilinear
    splatting into a volume.

    Args:
        points_3d: Batch of 3D point cloud coordinates of shape
            `(minibatch, N, 3)` where N is the number of points
            in each point cloud. Coordinates have to be specified in the
            local volume coordinates (ranging in [-1, 1]).
        points_features: Features of shape `(minibatch, N, feature_dim)`
            corresponding to the points of the input point cloud `points_3d`.
        volume_features: Batch of input *flattened* feature volumes
            of shape `(minibatch, feature_dim, N_voxels)`
        volume_densities: Batch of input *flattened* feature volume densities
            of shape `(minibatch, N_voxels, 1)`. Each voxel should
            contain a non-negative number corresponding to its
            opaqueness (the higher, the less transparent).
        grid_sizes: `LongTensor` of shape (3) representing the
            spatial resolutions of each of the the non-flattened `volumes` tensors.
            Note that the following has to hold:
                `torch.prod(grid_sizes)==N_voxels`
        min_weight: A scalar controlling the lowest possible total per-voxel
            weight used to normalize the features accumulated in a voxel.
        mask: A binary mask of shape `(minibatch, N)` determining which 3D points
            are going to be converted to the resulting volume.
            Set to `None` if all points are valid.
    Returns:
        volume_features: Output volume of shape `(minibatch, D, N_voxels)`.
        volume_densities: Occupancy volume of shape `(minibatch, 1, N_voxels)`
            containing the total amount of votes cast to each of the voxels.
    """

    _, n_voxels, density_dim = volume_densities.shape
    ba, n_points, feature_dim = points_features.shape

    # minibatch x n_points x feature_dim -> minibatch x feature_dim x n_points
    points_features = points_features.permute(0, 2, 1).contiguous()

    # XYZ = the upper-left volume index of the 8-neighborhood of every point
    # grid_sizes is of the form (minibatch, depth-height-width)
    grid_sizes_xyz = grid_sizes[None, [2, 1, 0]]

    # Convert from points_3d in the range [-1, 1] to
    # indices in the volume grid in the range [0, grid_sizes_xyz-1]
    points_3d_indices = ((points_3d + 1) * 0.5) * (
        grid_sizes_xyz[:, None].type_as(points_3d) - 1
    )
    XYZ = points_3d_indices.floor().long()
    rXYZ = points_3d_indices - XYZ.type_as(points_3d)  # remainder of floor

    # split into separate coordinate vectors
    X, Y, Z = XYZ.split(1, dim=2)
    # rX = remainder after floor = 1-"the weight of each vote into
    #      the X coordinate of the 8-neighborhood"
    rX, rY, rZ = rXYZ.split(1, dim=2)

    # get random indices for the purpose of adding out-of-bounds values
    rand_idx = X.new_zeros(X.shape).random_(0, n_voxels)

    # iterate over the x, y, z indices of the 8-neighborhood (xdiff, ydiff, zdiff)
    for xdiff in (0, 1):
        X_ = X + xdiff
        wX = (1 - xdiff) + (2 * xdiff - 1) * rX
        for ydiff in (0, 1):
            Y_ = Y + ydiff
            wY = (1 - ydiff) + (2 * ydiff - 1) * rY
            for zdiff in (0, 1):
                Z_ = Z + zdiff
                wZ = (1 - zdiff) + (2 * zdiff - 1) * rZ

                # weight of each vote into the given cell of 8-neighborhood
                w = wX * wY * wZ

                # valid - binary indicators of votes that fall into the volume
                valid = (
                    (0 <= X_)
                    * (X_ < grid_sizes_xyz[:, None, 0:1])
                    * (0 <= Y_)
                    * (Y_ < grid_sizes_xyz[:, None, 1:2])
                    * (0 <= Z_)
                    * (Z_ < grid_sizes_xyz[:, None, 2:3])
                ).long()

                # linearized indices into the volume
                idx = (Z_ * grid_sizes[None, None, 1:2] + Y_) * grid_sizes[
                    None, None, 2:3
                ] + X_

                # out-of-bounds features added to a random voxel idx with weight=0.
                idx_valid = idx * valid + rand_idx * (1 - valid)
                w_valid = w * valid.type_as(w)
                if mask is not None:
                    w_valid = w_valid * mask.type_as(w)[:, :, None]

                # scatter add casts the votes into the weight accumulator
                # and the feature accumulator
                volume_densities.scatter_add_(1, idx_valid, w_valid)

                # reshape idx_valid -> (minibatch, feature_dim, n_points)
                idx_valid = idx_valid.view(ba, 1, n_points).expand_as(points_features)
                w_valid = w_valid.view(ba, 1, n_points)

                # volume_features of shape (minibatch, feature_dim, n_voxels)
                volume_features.scatter_add_(2, idx_valid, w_valid * points_features)

    # divide each feature by the total weight of the votes
    volume_features = volume_features / volume_densities.view(ba, 1, n_voxels).clamp(
        min_weight
    )

    return volume_features, volume_densities

class point_cloud_to_range_image_KITTI(point_cloud_to_range_image):
    def __init__(self,
                **kwargs,) -> None:
        super().__init__(**kwargs)
        self.height = torch.tensor(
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
            dtype=torch.float32
        )
        self.zenith = torch.tensor([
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
        ], dtype=torch.float32)
        self.incl = -self.zenith
        self.H = 64

    def get_row_inds(self, pc):
        xy_norm = torch.norm(pc[:, :2], p=2, dim=1)  # (N,)

        error_list = []
        for i in range(len(self.incl)):
            h = self.height[i]
            theta = self.incl[i]
            error = torch.abs(theta - torch.atan2(h - pc[:, 2], xy_norm))
            error_list.append(error)
        all_error = torch.stack(error_list, dim=-1)
        row_inds = torch.argmin(all_error, dim=-1)



        return row_inds

class point_cloud_to_range_image_nuScenes(point_cloud_to_range_image):
    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.height = torch.tensor(
            [-0.00216031, -0.00098729, -0.00020528,  0.00174976,  0.0044868 , -0.00294233,
             -0.00059629, -0.00020528,  0.00174976, -0.00294233, -0.0013783 ,  0.00018573,
              0.00253177, -0.00098729,  0.00018573,  0.00096774, -0.00411535, -0.0013783,
              0.00018573,  0.00018573, -0.00294233, -0.0013783 , -0.00098729, -0.00020528,
              0.00018573,  0.00018573,  0.00018573, -0.00020528,  0.00018573,  0.00018573,
              0.00018573,  0.00018573], dtype=torch.float32
        )

        self.zenith = torch.tensor(
            [ 1.86705767e-01,  1.63245357e-01,  1.39784946e-01,  1.16324536e-01,
              9.28641251e-02,  7.01857283e-02,  4.67253177e-02,  2.32649071e-02,
             -1.95503421e-04, -2.28739003e-02, -4.63343109e-02, -6.97947214e-02,
             -9.32551320e-02, -1.15933529e-01, -1.39393939e-01, -1.62854350e-01,
             -1.85532747e-01, -2.08993157e-01, -2.32453568e-01, -2.55913978e-01,
             -2.78592375e-01, -3.02052786e-01, -3.25513196e-01, -3.48973607e-01,
             -3.72434018e-01, -3.95894428e-01, -4.19354839e-01, -4.42033236e-01,
             -4.65493646e-01, -4.88954057e-01, -5.12414467e-01, -5.35874878e-01], dtype=torch.float32
        )

        self.incl = -self.zenith
        self.H = 32

    def __call__(self, pc: torch.Tensor):
        # depth = torch.linalg.norm(pc[:, :3], dim=1, ord=2)
        # mask = depth >= 0
        # pc = pc[mask, :]
        return super().__call__(pc)

    def get_row_inds(self, pc: torch.Tensor):
        row_inds = 31 - pc[:, 4].to(torch.int32)  # nuscenes already has the row_inds
        return row_inds

def load_ply(ply_path):

    ply_data = PlyData.read(ply_path)
    x = np.asarray(ply_data['vertex']['x'])  # Extract x coordinates
    y = np.asarray(ply_data['vertex']['y'])  # Extract y coordinates
    z = np.asarray(ply_data['vertex']['z'])  # Extract z coordinates
    return np.stack([x, y, z], axis=1)  # Combine into a single array


if __name__ == '__main__':
    RV = point_cloud_to_range_image_KITTI(width=1024,
        grid_sizes=[1, 1024, 1024, ],
        pc_range=[-25.6, -25.6, -3., 25.6, 25.6, 1.],
        log=False,
        inverse=False)
    PC = numpy.fromfile(r"E:\SRMamba-2\专利\0000000000.bin",dtype=np.float32).reshape(-1,4)
    rangeImage,x = RV.__call__(PC)
