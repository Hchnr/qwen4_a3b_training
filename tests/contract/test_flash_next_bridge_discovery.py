"""Discover and import real Bridge tasks for a tiny three-parameter VL proxy.

This exercises pinned task discovery, real mappings and the conversion loop;
it does not construct the full GPU model or represent all 180B mappings.
"""

from collections.abc import Mapping
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from safetensors import safe_open
from safetensors.torch import save_file

pytest.importorskip('megatron.bridge.models.qwen.qwen4_exp.qwen4_exp_bridge')
from megatron.bridge.models.qwen.qwen4_exp.modeling.ep_ngram_embedding import FrozenEPNgramEmbedding
from megatron.core import parallel_state

from qwen_sft.megatron.flash_next.host_init import world_engram_cpu_initialization
from qwen_sft.megatron.flash_next.import_hf import import_hf_weights_checked
from qwen_sft.megatron.flash_next.ple_reader import PLE_PREFIX, PLEShardReader
from qwen_sft.megatron.flash_next.streamed_bridge import StreamedPLEQwen4Bridge


class LazyState(Mapping):
    def __init__(self, root, names):
        self.root, self.names = root, names
        self.source = self
        self.read_keys = []

    def get_all_keys(self):
        return tuple(self.names)

    def __getitem__(self, key):
        if key.startswith(PLE_PREFIX):
            raise AssertionError('generic HF state must not read the PLE shards')
        self.read_keys.append(key)
        with safe_open(str(self.root / self.names[key]), framework='pt', device='cpu') as handle:
            return handle.get_tensor(key)

    def __iter__(self):
        return iter(self.names)

    def __len__(self):
        return len(self.names)


def write_snapshot(root):
    names, tensors = {}, {}
    for i in range(4):
        key = f'{PLE_PREFIX}{i}.weight'
        tensors[key] = (torch.arange(12).reshape(3, 4) + i * 100).bfloat16()
    tensors['model.language_model.layers.1.ple.norm_key.weight'] = torch.tensor([7, 8], dtype=torch.bfloat16)
    tensors['mtp.fc_hidden.weight'] = torch.arange(8).reshape(2, 4).bfloat16()
    for i, (key, tensor) in enumerate(tensors.items()):
        filename = f'part-{i}.safetensors'
        save_file({key: tensor}, str(root / filename))
        names[key] = filename
    (root / 'model.safetensors.index.json').write_text(json.dumps({
        'metadata': {'total_size': sum(t.numel() * t.element_size() for t in tensors.values())},
        'weight_map': names,
    }))


def run_import(root, *, expect_unmapped=False):
    rank, world = dist.get_rank(), dist.get_world_size()
    singleton_groups = [dist.new_group([i]) for i in range(world)]
    singleton = singleton_groups[rank]
    names = json.loads((root / 'model.safetensors.index.json').read_text())['weight_map']
    norm_key = 'model.language_model.layers.1.ple.norm_key.weight'
    mtp_key = 'mtp.fc_hidden.weight'
    reader = PLEShardReader(root, num_shards=4, shard_rows=3, width=4)
    cfg = SimpleNamespace(expert_tensor_parallel_size=1, use_cpu_initialization=False,
                          params_dtype=torch.bfloat16, perform_initialization=False,
                          pipeline_model_parallel_size=1)
    with patch.object(parallel_state, 'get_tensor_model_parallel_group', return_value=singleton):
        with world_engram_cpu_initialization():
            # Deliberately pass the wrong incoming groups: the scoped constructor
            # must select WORLD rows and each rank's singleton owner.
            embedding = FrozenEPNgramEmbedding(cfg, 12, 4, init_method=lambda _: None,
                                               ep_group=singleton, expt_dp_group=dist.group.WORLD)
    assert cfg.use_cpu_initialization is False
    assert embedding.weight.device.type == 'cpu' and embedding.ep_group is dist.group.WORLD
    assert embedding.expt_dp_group is singleton and embedding._qwen_sft_deduplicate_requests
    model = torch.nn.Module()
    model.config = cfg
    model.language_model = torch.nn.Module()
    model.language_model.config = cfg
    model.language_model.pg_collection = SimpleNamespace(
        tp=singleton, pp=singleton, ep=dist.group.WORLD, expt_tp=singleton)
    model.language_model.decoder = torch.nn.Module()
    layers = [torch.nn.Module(), torch.nn.Module()]
    model.language_model.decoder.layers = torch.nn.ModuleList(layers)
    ple = layers[1].per_layer_embedding = torch.nn.Module()
    ple.norm_key = torch.nn.Module()
    ple.norm_key.weight = torch.nn.Parameter(torch.zeros(2, dtype=torch.bfloat16))
    ple.ple_embedding = torch.nn.Module()
    ple.ple_embedding.ngram_embedding = embedding
    model.mtp = torch.nn.Module()
    model.mtp.fusion = torch.nn.Module()
    model.mtp.fusion.fc_hidden = torch.nn.Linear(4, 2, bias=False, dtype=torch.bfloat16)
    hf = SimpleNamespace(model_name_or_path=str(root),
                         config=SimpleNamespace(text_config=SimpleNamespace(ple_layer_ids=[1]), vision_config={}),
                         state=LazyState(root, names))
    # Reading directly into the parameter avoids allocating a second full CPU
    # owner shard. Bridge's final copy_ is deliberately an in-place self-copy.
    destination = embedding.weight
    owner_pointer = destination.data_ptr()
    bridge = StreamedPLEQwen4Bridge(reader, embedding, destination, expected_group_size=world, mtp_root='mtp')
    # No build_conversion_tasks or mapping monkeypatch: this is the actual
    # pinned registry, task discovery and HF-to-Megatron conversion loop.
    if expect_unmapped:
        with torch.no_grad():
            embedding.weight.fill_(0.25)
        before_mtp = model.mtp.fusion.fc_hidden.weight.detach().clone()
        with pytest.raises(ValueError, match='not exactly covered'):
            import_hf_weights_checked(bridge, hf, [model], expected_world_size=world,
                                      expected_source_keys=names, expected_mtp_keys=1)
        assert torch.equal(embedding.weight, torch.full_like(embedding.weight, 0.25))
        assert torch.equal(model.mtp.fusion.fc_hidden.weight, before_mtp)
        assert not hf.state.read_keys and bridge._ple_load_count == 0
        return
    result = import_hf_weights_checked(bridge, hf, [model], expected_world_size=world,
                                       expected_source_keys=names, expected_mtp_keys=1)
    assert result == {'source_keys': 6, 'mtp_keys': 1, 'local_tasks': 3} and bridge._ple_load_count == 1
    assert embedding.weight.data_ptr() == owner_pointer
    expected_table = torch.cat([(torch.arange(12).reshape(3, 4) + i * 100).bfloat16() for i in range(4)])
    assert torch.equal(embedding.weight, expected_table[embedding.row_start:embedding.row_end])
    assert torch.equal(ple.norm_key.weight, torch.tensor([7, 8], dtype=torch.bfloat16))
    assert torch.equal(model.mtp.fusion.fc_hidden.weight, torch.arange(8).reshape(2, 4).bfloat16())
    assert sorted(hf.state.read_keys) == sorted([norm_key, mtp_key])


def test_real_discovery_and_streamed_import(tmp_path):
    write_snapshot(tmp_path)
    assert not dist.is_initialized()
    dist.init_process_group('gloo', init_method=f'file://{tmp_path / "rdzv"}', rank=0, world_size=1)
    try:
        run_import(tmp_path)
    finally:
        dist.destroy_process_group()


def test_two_world_owners_discover_and_import(tmp_path):
    write_snapshot(tmp_path)
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1'}
    for key in tuple(env):
        if key.startswith(('PET_', 'TORCHELASTIC_')) or key in {
            'RANK', 'WORLD_SIZE', 'LOCAL_RANK', 'LOCAL_WORLD_SIZE', 'GROUP_RANK',
            'ROLE_RANK', 'ROLE_WORLD_SIZE', 'MASTER_ADDR', 'MASTER_PORT',
        }:
            env.pop(key)
    subprocess.run([sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc-per-node=2',
                    str(Path(__file__).resolve()), str(tmp_path)], env=env, check=True, timeout=180)


def test_extra_source_key_is_rejected_before_any_copy(tmp_path):
    write_snapshot(tmp_path)
    index_path = tmp_path / 'model.safetensors.index.json'
    index = json.loads(index_path.read_text())
    save_file({'unmapped.weight': torch.ones(2, dtype=torch.bfloat16)}, str(tmp_path / 'extra.safetensors'))
    index['weight_map']['unmapped.weight'] = 'extra.safetensors'
    index['metadata']['total_size'] += 4
    index_path.write_text(json.dumps(index))
    dist.init_process_group('gloo', init_method=f'file://{tmp_path / "rdzv"}', rank=0, world_size=1)
    try:
        run_import(tmp_path, expect_unmapped=True)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    dist.init_process_group('gloo')
    try:
        run_import(Path(sys.argv[1]))
    finally:
        dist.destroy_process_group()
