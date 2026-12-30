"""The no-save synthetic tiny probe's explicitly bucketed diagnostic AdamW."""
from functools import partial
from qwen_sft.megatron.flash_next.bucketed_cpu_adamw import BucketedCPUShardAdamW


def make_tiny_optimizer_factory():
    return partial(BucketedCPUShardAdamW, bucket_bytes=8 << 20,
                   pageable_master=False, synchronize_preflight=True)
