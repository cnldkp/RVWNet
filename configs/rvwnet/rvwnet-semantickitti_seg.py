_base_ = [
    '../_base_/datasets/semantickitti_seg.py', '../_base_/models/rvwnet.py',
    '../_base_/schedules/onecycle-50k.py', '../_base_/default_runtime.py'
]

custom_imports = dict(
    imports=['rvwnet.datasets', 'rvwnet.datasets.transforms', 'rvwnet.models',
             'tools.hooks.seg_metric_hook','tools.hooks.resume_state_hook',
        'tools.datasets.stateful_infinite_sampler','tools.loops.fast_resume_iter_based_train_loop',],
    allow_failed_imports=False)

model = dict(
    data_preprocessor=dict(
        H=64, W=1024, fov_up=3.0, fov_down=-25.0, ignore_index=19),
    backbone=dict(output_shape=(64, 1024)),
    decode_head=dict(num_classes=20, ignore_index=19),
    auxiliary_head=[
        # dict(
        #     type='FineGrainedAuxHead',
        #     point_in_channels=128,   # 按你 backbone 中间特征维度改
        #     pixel_in_channels=128,   # 按你 backbone 中间特征维度改
        #     hidden_channels=128,
        #     ignore_index=19,
        #     loss_weight=0.25,
        #     bicyclist_id=6,
        #     motorcyclist_id=7,
        #     road_id=8,
        #     parking_id=9,
        #     sidewalk_id=10,
        #     other_ground_id=11,
        # ),
        dict(
            type='FrustumHead',
            channels=128,
            num_classes=20,
            dropout_ratio=0,
            loss_ce=dict(
                type='mmdet.CrossEntropyLoss',
                use_sigmoid=False,
                class_weight=None,
                loss_weight=1.0),
            loss_lovasz=dict(
                type='LovaszLoss', loss_weight=1.5, reduction='none'),
            loss_boundary=dict(type='BoundaryLoss', loss_weight=1.0),
            conv_seg_kernel_size=1,
            ignore_index=19),
        dict(
            type='FrustumHead',
            channels=128,
            num_classes=20,
            dropout_ratio=0,
            loss_ce=dict(
                type='mmdet.CrossEntropyLoss',
                use_sigmoid=False,
                class_weight=None,
                loss_weight=1.0),
            loss_lovasz=dict(
                type='LovaszLoss', loss_weight=1.5, reduction='none'),
            loss_boundary=dict(type='BoundaryLoss', loss_weight=1.0),
            conv_seg_kernel_size=1,
            ignore_index=19,
            indices=2),
        dict(
            type='FrustumHead',
            channels=128,
            num_classes=20,
            dropout_ratio=0,
            loss_ce=dict(
                type='mmdet.CrossEntropyLoss',
                use_sigmoid=False,
                class_weight=None,
                loss_weight=1.0),
            loss_lovasz=dict(
                type='LovaszLoss', loss_weight=1.5, reduction='none'),
            loss_boundary=dict(type='BoundaryLoss', loss_weight=1.0),
            conv_seg_kernel_size=1,
            ignore_index=19,
            indices=3),
        dict(
            type='FrustumHead',
            channels=128,
            num_classes=20,
            dropout_ratio=0,
            loss_ce=dict(
                type='mmdet.CrossEntropyLoss',
                use_sigmoid=False,
                class_weight=None,
                loss_weight=1.0),
            loss_lovasz=dict(
                type='LovaszLoss', loss_weight=1.5, reduction='none'),
            loss_boundary=dict(type='BoundaryLoss', loss_weight=1.0),
            conv_seg_kernel_size=1,
            ignore_index=19,
            indices=4),
    ])

