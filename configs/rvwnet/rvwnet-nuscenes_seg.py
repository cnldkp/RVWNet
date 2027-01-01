_base_ = [
    '../_base_/datasets/nuscenes_seg.py', '../_base_/models/rvwnet.py',
    '../_base_/schedules/onecycle-150k.py', '../_base_/default_runtime.py'
]
custom_imports = dict(
    # imports=['rvwnet.datasets', 'rvwnet.datasets.transforms', 'rvwnet.models'],
    imports=['rvwnet.datasets', 'rvwnet.datasets.transforms', 'rvwnet.models',
                 'tools.hooks.seg_metric_hook','tools.hooks.resume_state_hook',
            'tools.datasets.stateful_infinite_sampler','tools.loops.fast_resume_iter_based_train_loop',],
    allow_failed_imports=False)

model = dict(
    data_preprocessor=dict(
        H=32, W=512, fov_up=10.0, fov_down=-30.0, ignore_index=16),
    backbone=dict(output_shape=(32, 512)),
    decode_head=dict(num_classes=17, ignore_index=16),
    # loss_lovasz=None
    auxiliary_head=[
        dict(
            type='FrustumHead',
            channels=128,
            num_classes=17,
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
            ignore_index=16),
        dict(
            type='FrustumHead',
            channels=128,
            num_classes=17,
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
            ignore_index=16,
            indices=2),
        dict(
            type='FrustumHead',
            channels=128,
            num_classes=17,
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
            ignore_index=16,
            indices=3),
        dict(
            type='FrustumHead',
            channels=128,
            num_classes=17,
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
            ignore_index=16,
            indices=4),
    ])

# Dataset-specific metric metadata; preserve the shared resume hook.
custom_hooks = [
    dict(type='SegMetricHook', num_classes=17, ignore_index=16),
    dict(type='ResumeStateHook', state_filename='last_resume_state.pth', interval=1000)]
