# Functions fid_features_to_statistics and fid_statistics_to_metric are adapted from
#   https://github.com/bioinf-jku/TTUR/blob/master/fid.py commit id d4baae8
#   Distributed under Apache License 2.0: https://github.com/bioinf-jku/TTUR/blob/master/LICENSE

import numpy as np
from torch.utils.data import DataLoader
from generative.metrics import MultiScaleSSIMMetric
from tqdm import tqdm

from torch_fidelity.helpers import get_kwarg, vprint
from torch_fidelity.utils import (
    prepare_input_from_id,
)

KEY_METRIC_MS_SSIM = "multi_scale_structural_similarity"

ms_ssim = MultiScaleSSIMMetric(spatial_dims=2, data_range=1.0, kernel_size=7)

def calculate_ms_ssim(input_id1, input_id2, **kwargs):
    input_desc1 = prepare_input_from_id(input_id1, **kwargs)
    input_desc2 = prepare_input_from_id(input_id2, **kwargs)
    bs = get_kwarg("batch_size", kwargs)

    dl1 = DataLoader(input_desc1, batch_size=bs)
    dl2 = DataLoader(input_desc2, batch_size=bs)

    cuda = get_kwarg("cuda", kwargs)
    ms_ssim_list = []
    # All-pairs MS-SSIM: every sample in input1 vs every sample in input2 (N1 x N2).
    # For each (batch1, batch2) outer pair we expand to B1*B2 paired comparisons via
    # broadcasting, so the inner ms_ssim call always sees matching tensor shapes
    # regardless of partial-batch sizes. The total mean equals the full Cartesian
    # mean once all batch pairs are visited.
    for batch1 in tqdm(dl1):
        for batch2 in dl2:
            if cuda:
                batch1 = batch1.cuda().float()
                batch2 = batch2.cuda().float()
            B1, B2 = batch1.shape[0], batch2.shape[0]
            spatial = batch1.shape[1:]
            # tile: t1[k] = batch1[k // B2]; t2[k] = batch2[k %  B2]
            t1 = batch1.unsqueeze(1).expand(B1, B2, *spatial).reshape(B1 * B2, *spatial)
            t2 = batch2.unsqueeze(0).expand(B1, B2, *spatial).reshape(B1 * B2, *spatial)
            ms_ssim_list.append(ms_ssim(t1, t2).mean().item())
    ms_ssim_list = np.array(ms_ssim_list)
    out = {KEY_METRIC_MS_SSIM: ms_ssim_list.mean()}
    return out
