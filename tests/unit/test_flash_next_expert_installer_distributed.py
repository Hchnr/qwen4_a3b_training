from datetime import timedelta
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from qwen_sft.megatron.flash_next.expert_diagnostic import install_diagnostic_placement


class Router(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(8, 2)); self.topk = 2
    def forward(self, logits):
        indices = logits.topk(2, dim=-1).indices
        mask = torch.zeros_like(logits, dtype=torch.bool).scatter_(1, indices, True)
        return torch.softmax(logits.masked_fill(~mask, float('-inf')), -1), mask


class Linear(torch.nn.Module):
    def __init__(self, ep_rank, offset):
        super().__init__()
        for i in range(4):
            self.register_parameter(f'weight{i}', torch.nn.Parameter(torch.full((2, 2),float(ep_rank*4+i+offset))))


def fake_moe(ep_rank, ep_group):
    return SimpleNamespace(config=SimpleNamespace(moe_token_dispatcher_type='alltoall', num_moe_experts=8,
                           expert_model_parallel_size=2),router=Router(),ep_group=ep_group,
                           experts=SimpleNamespace(linear_fc1=Linear(ep_rank,0),linear_fc2=Linear(ep_rank,100)))


def run(rank, rendezvous, layout_path, digest):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=f'file://{rendezvous}', rank=rank, world_size=4,
                            timeout=timedelta(seconds=60))
    try:
        groups=[dist.new_group([0,1]),dist.new_group([2,3])]
        group=groups[rank//2]; ep_rank=rank%2
        trunk,mtp=fake_moe(ep_rank,group),fake_moe(ep_rank,group)
        model=SimpleNamespace(language_model=SimpleNamespace(decoder=SimpleNamespace(layers=[SimpleNamespace(mlp=trunk)])),
                              mtp=SimpleNamespace(decoder=SimpleNamespace(layers=[SimpleNamespace(mlp=mtp)])),
                              _qwen_sft_fresh_import_replay={'synthetic-test-only':True})
        logits=torch.tensor([[5.,4.,3.,2.,1.,0.,-1.,-2.]])
        probs, mask=trunk.router(logits)
        kwargs=dict(ep=2,experts=8,trunk_layers=1,topk=2)
        with pytest.raises(ValueError, match='inventory failed'):
            install_diagnostic_placement([model],layout_path,'0'*64 if rank==1 else digest,**kwargs)
        assert model.__dict__.get('_qwen_sft_expert_placement') is None
        assert trunk.experts.linear_fc1.weight0[0,0].item()==ep_rank*4
        install_diagnostic_placement([model],layout_path,digest,**kwargs)
        assert model._qwen_sft_expert_placement['status']=='installed'
        perm=[7,0,6,1,5,2,4,3]
        for moe in (trunk,mtp):
            for slot in range(4):
                assert moe.experts.linear_fc1.get_parameter(f'weight{slot}')[0,0].item()==perm[ep_rank*4+slot]
                assert moe.experts.linear_fc2.get_parameter(f'weight{slot}')[0,0].item()==perm[ep_rank*4+slot]+100
        placed_probs,placed_mask=trunk.router(logits)
        assert torch.equal(placed_probs,probs[:,perm]) and torch.equal(placed_mask,mask[:,perm])
        assert '_qwen_expert_placement' not in trunk.router.state_dict()
    finally:
        dist.destroy_process_group()


def test_four_rank_installer_moves_real_model_interface_and_aborts_before_partial_mutation(tmp_path: Path):
    if not dist.is_gloo_available():pytest.skip('Gloo unavailable')
    perm=[7,0,6,1,5,2,4,3]
    groups=[perm[:4],perm[4:]]
    data=json.dumps({'ep':2,'num_experts':8,'expert_mapping_hypothesis':{'trunk.0':groups,'mtp.0':groups}}).encode()
    path=tmp_path/'layout.json'; path.write_bytes(data); digest=hashlib.sha256(data).hexdigest()
    mp.start_processes(run,args=(str(tmp_path/'rendezvous'),str(path),digest),nprocs=4,join=True,start_method='spawn')
