#!/usr/bin/env python3
"""Launch native training with CPU tensor concatenation during checkpoint reconstruction."""

from contextlib import ExitStack
from unittest.mock import patch


def main():
    import torch
    from megatron.core.ssm import utils as ssm_utils
    from megatron.core.tensor_parallel import gtp_ckpt_util
    from megatron.core.transformer import mlp, utils as transformer_utils

    from qwen4_train.train import main as train

    @torch.no_grad()
    def concat_on_cpu(parts):
        # Use the same merge result as the pinned Megatron CUDA OOM fallback.
        return torch.cat([part.cpu() for part in parts])

    # These factories import the helper by value before constructing model tensors.
    with ExitStack() as stack:
        for module in (mlp, gtp_ckpt_util, ssm_utils, transformer_utils):
            stack.enter_context(patch.object(module, "cat_with_oom_fallback", concat_on_cpu))
        train()


if __name__ == "__main__":
    main()
