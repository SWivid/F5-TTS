from unittest.mock import patch

import torch

from f5_tts.model.utils import mask_from_frac_lengths


def test_mask_can_reach_last_frame():
    lengths = torch.tensor([4, 3, 2])
    fractions = torch.tensor([0.5, 0.75, 1.0])
    with patch("torch.rand_like", return_value=torch.tensor([0.99, 0.99, 0.99])):
        mask = mask_from_frac_lengths(lengths, fractions)

    assert mask.tolist() == [
        [False, False, True, True],
        [False, True, True, False],
        [True, True, False, False],
    ]
