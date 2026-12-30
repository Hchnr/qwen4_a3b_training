"""CPU-only fingerprint of actual venv module origins and package contents."""
import argparse
import json
import os
from pathlib import Path
import tempfile

from owner_mfsdp_tiny_runtime import validate_runtime_origins


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--python', type=Path, required=True)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--megatron-root', type=Path, required=True)
    args = parser.parse_args()
    rejected = ('RANK', 'WORLD', 'LOCAL', 'GROUP', 'MASTER', 'TORCHELASTIC_', 'OWNER_',
                'CUDA_', 'NCCL_', 'TORCH_', 'PYTHON', 'LD_', 'TRITON_', 'CUDNN_', 'CUBLAS_', 'QWEN_', 'FLASH_')
    env = {key: value for key, value in os.environ.items() if not key.startswith(rejected)}
    with tempfile.TemporaryDirectory(prefix='owner-runtime-pycache-', dir='/tmp') as cache:
        env.update({'CUDA_VISIBLE_DEVICES': '', 'PYTHONDONTWRITEBYTECODE': '1',
                    'PYTHONNOUSERSITE': '1', 'PYTHONHASHSEED': '0', 'PYTHONPYCACHEPREFIX': cache,
                    'PYTHONPATH': ':'.join((str(args.root / 'src'), str(args.root), str(args.megatron_root)))})
        result = validate_runtime_origins(args.python, None, env)
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
