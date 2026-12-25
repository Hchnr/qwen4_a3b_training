"""Run native fused GDN input operations on the caller's CUDA stream."""

from contextlib import contextmanager
from unittest.mock import patch

import torch


@contextmanager
def single_stream_gdn_input():
    from megatron.core.fusions import fused_pre_gated_delta_rule as fusion

    # Preserve the native operations and event dependencies while avoiding
    # separate allocator pools for the four optional side streams.
    def current_stream(device, slot):
        return torch.cuda.current_stream(device)

    with patch.object(fusion, "_get_side_stream", current_stream):
        yield
