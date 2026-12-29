"""Two real Gloo EP owners import only their own rows through Bridge tasks."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from safetensors.torch import save_file

pytest.importorskip('megatron.bridge.models.qwen.qwen4_exp.qwen4_exp_bridge')
from qwen_sft.megatron.flash_next.ple_reader import PLE_PREFIX


@pytest.mark.parametrize('mode', ['ok', 'read_error', 'meta', 'bad_source', 'duplicate_embedding', 'reused'])
def test_two_gloo_ep_owners_import_partial_shards(tmp_path, mode):
    weight_map, total_size = {}, 0
    for shard in range(4):
        n = 1 if shard == 3 else 3
        bits = torch.arange(n * 4, dtype=torch.int16).reshape(n, 4) + shard * 100
        if shard == 0:
            bits[0, 0] = -32768
        tensor = bits.view(torch.bfloat16)
        key, filename = f'{PLE_PREFIX}{shard}.weight', f'part-{shard}.safetensors'
        save_file({key: tensor}, str(tmp_path / filename))
        weight_map[key] = filename
        total_size += tensor.numel() * tensor.element_size()
    (tmp_path / 'model.safetensors.index.json').write_text(json.dumps(
        {'metadata': {'total_size': total_size}, 'weight_map': weight_map}))
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1'}
    # The host may itself be a distributed job; do not let its rendezvous
    # settings accidentally join or alter this isolated standalone test.
    for key in ('RANK', 'WORLD_SIZE', 'LOCAL_RANK', 'LOCAL_WORLD_SIZE', 'GROUP_RANK',
                'ROLE_RANK', 'ROLE_WORLD_SIZE', 'MASTER_ADDR', 'MASTER_PORT',
                'TORCHELASTIC_RUN_ID', 'TORCHELASTIC_RESTART_COUNT', 'TORCHELASTIC_MAX_RESTARTS'):
        env.pop(key, None)
    for key in tuple(env):
        if key.startswith('PET_'):
            env.pop(key)
    subprocess.run([sys.executable, '-m', 'torch.distributed.run', '--standalone',
                    '--nproc-per-node=2', str(Path(__file__).resolve()), str(tmp_path), mode],
                   env=env, check=True, timeout=180)


def _run(root, mode):
    from types import SimpleNamespace
    import torch.distributed as dist
    import qwen_sft.megatron.flash_next.ple_reader as ple_reader
    from qwen_sft.megatron.flash_next.ple_reader import PLEShardReader
    from qwen_sft.megatron.flash_next.streamed_bridge import StreamedPLEQwen4Bridge
    from megatron.bridge.conversion.model_bridge import WeightConversionTask
    from megatron.bridge.models.qwen.qwen4_exp.modeling.ep_ngram_embedding import FrozenEPNgramEmbedding
    from megatron.bridge.models.qwen.qwen4_exp.qwen4_exp_bridge import PLENGramEmbeddingMapping

    class NoPLERead(dict):
        def __getitem__(self, key):
            raise AssertionError(f'generic HF source must not load PLE {key}')

    dist.init_process_group('gloo')
    try:
        rank = dist.get_rank()
        edp_groups = [dist.new_group([i]) for i in range(2)]
        reader = PLEShardReader(root, num_shards=4, shard_rows=3, width=4)
        cfg = SimpleNamespace(expert_tensor_parallel_size=1, use_cpu_initialization=True,
                              params_dtype=torch.bfloat16, perform_initialization=False)
        embedding = FrozenEPNgramEmbedding(cfg, 10, 4, init_method=lambda _: None,
                                           ep_group=dist.group.WORLD, expt_dp_group=edp_groups[rank])
        with torch.no_grad():
            embedding.weight.fill_(0.25)
        model = torch.nn.Module()
        model.embedding = embedding
        if mode == 'meta' and rank == 1:
            model.unmaterialized = torch.nn.Parameter(torch.empty(1, device='meta'))
        if mode == 'duplicate_embedding' and rank == 1:
            model.duplicate = embedding
        destination = torch.empty((5, 4), dtype=torch.bfloat16)
        bridge = StreamedPLEQwen4Bridge(reader, embedding, destination, expected_group_size=2, chunk_rows=2)
        if mode == 'reused' and rank == 1:
            bridge._ple_import_used = True
        mapping = PLENGramEmbeddingMapping('embedding.weight', f'{reader.prefix}{{}}.weight', num_shards=4)
        task = WeightConversionTask(param_name='embedding.weight', global_param_name='embedding.weight',
                                    mapping=mapping, megatron_module=embedding, param_weight=embedding.weight)
        bridge.build_conversion_tasks = lambda _hf, _models: [task]
        bridge.finalize_hf_import = lambda _models: None
        real_open, opened = ple_reader.safe_open, []

        def spy_open(path, *args, **kwargs):
            opened.append(Path(path).name)
            return real_open(path, *args, **kwargs)

        ple_reader.safe_open = spy_open
        if mode == 'read_error' and rank == 1:
            def failed_read(*_args, **_kwargs):
                raise OSError('injected owner read failure')
            reader.read_for_ep_embedding = failed_read
        source_path = root.parent if mode == 'bad_source' and rank == 1 else root
        source = SimpleNamespace(model_name_or_path=str(source_path), state=NoPLERead())
        if mode in ('meta', 'bad_source', 'duplicate_embedding', 'reused'):
            local_messages = {
                'meta': 'requires materialized parameters and buffers',
                'bad_source': 'source differs',
                'duplicate_embedding': 'exactly one verified PLE embedding',
                'reused': 'single-use',
            }
            expected = local_messages[mode] if rank == 1 else 'preflight failed on another rank'
            with pytest.raises((RuntimeError, ValueError), match=expected):
                bridge.load_weights_hf_to_megatron(source, [model])
            assert bridge._ple_load_count == 0
            assert torch.equal(embedding.weight, torch.full_like(embedding.weight, 0.25))
            # Even peers without a local error must discard their instance.
            with pytest.raises(RuntimeError, match='single-use'):
                bridge.load_weights_hf_to_megatron(source, [model])
            return
        if mode == 'read_error':
            with pytest.raises(RuntimeError, match='PLE owner load failed on at least one rank'):
                bridge.load_weights_hf_to_megatron(source, [model])
            assert torch.equal(embedding.weight, torch.full_like(embedding.weight, 0.25))
            with pytest.raises(RuntimeError, match='single-use'):
                bridge.load_weights_hf_to_megatron(source, [model])
            return
        bridge.load_weights_hf_to_megatron(source, [model])
        expected = []
        for shard in range(4):
            n = 1 if shard == 3 else 3
            bits = torch.arange(n * 4, dtype=torch.int16).reshape(n, 4) + shard * 100
            if shard == 0:
                bits[0, 0] = -32768
            expected.append(bits)
        expected = torch.cat(expected)[rank*5:(rank+1)*5]
        assert torch.equal(embedding.weight.view(torch.int16), expected)
        assert opened == (['part-0.safetensors', 'part-1.safetensors'] if rank == 0
                          else ['part-1.safetensors', 'part-2.safetensors', 'part-3.safetensors'])
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    _run(Path(sys.argv[1]), sys.argv[2])
