_base_ = ['./rvwnet-semantickitti_seg.py']
# _base_ = ['./rvwnet-nuscenes_seg.py']

model = dict(
    backbone=dict(
        context_cfg=dict(
            occupancy_mode='real',
            # occupancy_mode='all_one',
            wavelet_refine=dict(
                enabled=True,
                wavelet_channels=64,
                use_checkpoint=False),
            frequency_context=dict(
                enabled=False,
                stem_enabled=True,
                stages=(3, 4),
                wavelet_channels=64,
                # phase_views=('base', 'width_roll', 'height_reflect'),
                phase_views=('base',),
                mamba3_cfg=dict(
                    d_state=16,
                    expand=2,
                    headdim=64,
                    chunk_size=64,
                    layer_idx=0)),
            stem_mamba_context=dict(
                enabled=False,
                channels=128,
                use_checkpoint=False,
                mamba3_cfg=dict(
                    d_state=16,
                    expand=2,
                    headdim=64,
                    chunk_size=64,
                    layer_idx=0)),
            stage_anisotropic_wavelet=dict(
                enabled=True,
                stages=(1, 2, 3, 4),
                wavelet_channels=96,
                use_checkpoint=False,
                checkpoint_stages=(1, 2,3,4),
                # levels={
                #     1: (6, 6),
                #     2: (6, 6),
                #     3: (6, 6),
                #     4: (6, 6)}
                levels={
                        1: (5, 6),
                        2: (4, 5),
                        3: (4, 4),
                        4: (3, 3)}
                        ),
            dynamic_scale_fusion=dict(
                enabled=False,
                max_offset=1.0),
            mamba_after_wavelet=dict(
                enabled=False,
                mamba3_cfg=dict(
                    d_state=16,
                    expand=2,
                    headdim=64,
                    chunk_size=64,
                    layer_idx=0)),
            mamba_after_res_layers=dict(
                enabled=False,
                stages=(3, 4),
                mamba3_cfg=dict(
                    d_state=16,
                    expand=2,
                    headdim=64,
                    chunk_size=64,
                    layer_idx=0)))))

# Keep the Mamba/wavelet experiment protected from transient AMP spikes
# without changing the baseline SemanticKITTI schedule.
optim_wrapper = dict(
    clip_grad=dict(max_norm=1.0, error_if_nonfinite=False))
