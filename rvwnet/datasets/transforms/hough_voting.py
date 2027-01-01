import cv2
import numpy
import numpy as np
import torch

from typing import Optional, Tuple,Any

from plyfile import PlyData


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
    RV = point_cloud_to_range_image_KITTI(                    width=1024,
                                                                   grid_sizes=[1, 1024, 1024, ],
                                                                   pc_range=[-25.6, -25.6, -3., 25.6, 25.6, 1.],
                                                                   log=False,
                                                                   inverse=False)
    PC = numpy.fromfile(r"E:\SRMamba-2\专利\0000000000.bin",dtype=np.float32).reshape(-1,4)
    rangeImage,x = RV.__call__(PC)
