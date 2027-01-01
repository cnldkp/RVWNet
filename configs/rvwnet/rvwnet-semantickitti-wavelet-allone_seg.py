_base_ = ['./rvwnet-semantickitti-wavelet_seg.py']

# B3: keep the complete Haar architecture, but replace the real occupancy
# mask with a dense all-one mask for the wavelet branches.
model = dict(
    backbone=dict(
        context_cfg=dict(
            occupancy_mode='all_one')))


