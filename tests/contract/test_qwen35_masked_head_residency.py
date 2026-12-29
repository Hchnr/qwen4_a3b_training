"""GA4 CPU contract: masked backward skip + direct AG + output-head residency."""
from contextlib import ExitStack
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import json
import math
import os
import pytest
import torch
from torch import nn


def _metric(a,b):
    if a.shape!=b.shape or a.dtype!=b.dtype:raise ValueError('tensor shape or dtype mismatch')
    x,y=a.double().flatten(),b.double().flatten()
    if not (torch.isfinite(x).all() and torch.isfinite(y).all()):raise ValueError('nonfinite')
    diff=(x-y).norm().item();ref=y.norm().item()
    return {'max_abs':(x-y).abs().max().item() if x.numel() else 0.0,
            'relative_l2':diff/max(ref,1e-30),'reference_l2':ref,
            'pass':diff<=.015*ref+1e-8*math.sqrt(x.numel())}


def test_metric_rejects_nonfinite_shape_and_dtype():
    good=torch.tensor([1.,2.])
    with pytest.raises(ValueError,match='nonfinite'):_metric(torch.tensor([float('nan'),2.]),good)
    with pytest.raises(ValueError,match='shape or dtype'):_metric(good[:1],good)
    with pytest.raises(ValueError,match='shape or dtype'):_metric(good.double(),good)


class _Language(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(11, 8)
        self.decoder = nn.Module()
        self.decoder.layers = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 8))
        self.output_layer = nn.Linear(8, 48, bias=False)
        self.config = SimpleNamespace(use_mup=False, mtp_num_layers=None)
        self.share_embeddings_and_output_weights = False

    def forward(self, hidden, *, labels=None, packed_seq_params=None,
                output_processor=None, output_processor_context=None):
        hidden = self.decoder.layers(hidden)
        if output_processor is None:
            return self.output_layer(hidden)
        return output_processor(hidden_states=hidden, output_layer=self.output_layer, labels=labels,
                                context=output_processor_context)


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.language_model = _Language()
        self._fsdp_modules = {nn.Linear, nn.Embedding}

    def forward(self, hidden, labels, mask):
        return self.language_model(hidden, labels=labels,
                                   packed_seq_params=SimpleNamespace(action58_head_loss_mask=mask))


def _rank(rank, root, param_only=False):
    import torch.distributed as dist
    from torch.distributed.device_mesh import DeviceMesh
    from megatron.core.distributed import torch_fully_sharded_data_parallel as native
    from qwen_sft.megatron.fsdp import _torch_fsdp2_dense_schedule
    from qwen_sft.megatron.linear_ce import enable_masked_head

    dist.init_process_group('gloo', init_method=(Path(root) / 'pg').as_uri(),
                            world_size=2, rank=rank, timeout=timedelta(seconds=120))
    try:
        mesh = DeviceMesh.from_group(dist.group.WORLD, 'cpu')
        def run(resident,corrupt=False):
            torch.manual_seed(425)
            model = _Model().bfloat16()
            enable_masked_head([model], chunk_rows=8)
            cfg = SimpleNamespace(transformer_impl='transformer_engine', recompute_granularity='full')
            ddp = SimpleNamespace(reshard_after_forward=True, finalize=lambda: None)
            observations=[]; initial={}
            with ExitStack() as stack:
                stack.enter_context(_torch_fsdp2_dense_schedule(
                    forward_prefetch=False, accumulate_layers=0, accumulate_vision=False,
                    accumulate_output=resident and not param_only, retain_output_parameters_sync=resident and param_only,
                    skip_masked_head_backward_unshard=True,
                    single_weight_all_gather=True, defer_output_prefetch=True))
                stack.enter_context(patch.object(native.DeviceMesh, 'from_group', return_value=mesh))
                wrapper=native.TorchFullyShardedDataParallel(cfg, ddp, model, process_group=dist.group.WORLD)
                head=model.language_model.output_layer
                optim=torch.optim.AdamW(wrapper.parameters(), lr=1e-3, foreach=False)
                if resident and param_only:
                    optim.register_step_pre_hook(model._q35_parameter_only_residency_guard.check_step)
                    optim.register_step_post_hook(model._q35_parameter_only_residency_guard.finish_step)
                initial={name:p.to_local().detach().float().clone() for name,p in wrapper.named_parameters()}
                gather=stack.enter_context(patch.object(dist, 'all_gather_into_tensor', wraps=dist.all_gather_into_tensor))
                scatter=stack.enter_context(patch.object(dist, 'reduce_scatter_tensor', wraps=dist.reduce_scatter_tensor))
                for step in range(3):
                    optim.zero_grad(set_to_none=True)
                    for slot in range(4):
                        g=torch.Generator().manual_seed(4900 + 100*step + 10*rank + slot)
                        x=torch.randn((13,1,8),generator=g,dtype=torch.bfloat16).requires_grad_()
                        labels=torch.randint(0,48,(1,13),generator=g)
                        mask=(torch.arange(13).reshape(1,13) % (2+rank) == slot % (2+rank)).float()
                        rows, loss=wrapper(x,labels,mask)
                        (loss / 40).backward()
                        observations.extend(((f'{step}/{slot}/rows',rows.detach().clone()),
                                             (f'{step}/{slot}/loss',loss.detach().clone()),
                                             (f'{step}/{slot}/input_grad',x.grad.clone())))
                        group,=head._get_fsdp_state()._fsdp_param_groups
                        assert group.is_unsharded == (resident and slot < 3), (resident,step,slot)
                        fsdp_param,=group.fsdp_params
                        assert group.reduce_grads and fsdp_param.sharded_param.grad is not None
                        if resident and param_only and slot < 3:assert fsdp_param.unsharded_param.grad is None
                        if corrupt and step==0 and slot==1:
                            fsdp_param.sharded_param.grad.to_local().zero_()
                        observations.append((f'{step}/{slot}/head_shard_grad',
                                             fsdp_param.sharded_param.grad.to_local().clone()))
                    observations.extend((f'{step}/grad/{name}',p.grad.to_local().clone())
                                        for name,p in wrapper.named_parameters() if p.grad is not None)
                    optim.step()
                    for name,p in wrapper.named_parameters():
                        local=p.to_local().detach().clone()
                        observations.append((f'{step}/weight/{name}',local))
                        observations.append((f'{step}/update/{name}',local.float()-initial[name]))
                        for key,v in optim.state[p].items():
                            if isinstance(v,torch.Tensor):observations.append((f'{step}/adam_{key}/{name}',v.detach().clone()))
                counts=(sum(c.args[0].numel()==384 for c in gather.call_args_list),
                        sum(c.kwargs['input'].numel()==384 for c in scatter.call_args_list))
            return observations,counts
        with patch('megatron.core.num_microbatches_calculator.get_num_microbatches', return_value=4):
            baseline,bc=run(False)
            repeated,rc=run(False)
            actual,ac=run(True)
            if param_only:corrupted,cc=run(True,corrupt=True)
        assert bc==(12,12) and rc==bc,(bc,rc)
        assert ac==((3,12) if param_only else (3,3)),ac
        assert len(actual)==len(baseline)
        def compare(lane,trial):
            out={};bad=[]
            for (an,a),(bn,b) in zip(trial,baseline,strict=True):
                assert an==bn
                m=_metric(a,b);out[an]=(a,b,m)
                print(json.dumps({'rank':rank,'lane':lane,'tensor':an,**m}),flush=True)
                if not m['pass']:bad.append((an,m))
            return out,bad
        repeated_by_name,baseline_bad=compare('baseline_repeat',repeated)
        by_name,candidate_bad=compare('resident',actual)
        if param_only:
            _,corruption_bad=compare('corruption_negative',corrupted)
            assert any('head_shard_grad' in name for name,_ in corruption_bad), 'corruption negative was not detected'
        head_grad=next((b for n,(a,b,m) in by_name.items() if '/grad/' in n and 'output_layer.weight' in n),None)
        head_update=next((b for n,(a,b,m) in by_name.items() if '/update/' in n and 'output_layer.weight' in n),None)
        assert head_grad is not None and not _metric(torch.zeros_like(head_grad),head_grad)['pass']
        assert head_update is not None and not _metric(torch.zeros_like(head_update),head_update)['pass']
        # Synthetic unsynchronized rank contributions: a detector-sensitivity
        # control, not a claim that native FSDP's sync was disabled and tested.
        local=torch.full_like(head_grad,float(rank+1));synchronized=local.clone()
        dist.all_reduce(synchronized);synchronized.div_(2)
        assert not _metric(local,synchronized)['pass']
        print(json.dumps({'rank':rank,'baseline_bad':baseline_bad,'candidate_bad':candidate_bad,
                          'negative_controls':'zero_grad,missing_update,synthetic_unsynchronized'}),flush=True)
        assert not baseline_bad, ('INCONCLUSIVE_BASELINE',baseline_bad)
        assert not candidate_bad, ('FAIL_CANDIDATE',candidate_bad)

    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(os.environ.get('Q35_HEAD_RESIDENCY_GA4_GATE') != '1', reason='explicit two-rank candidate gate; expected to detect current failure')
def test_masked_direct_head_residency_ga4_contract(tmp_path):
    if not torch.__version__.startswith('2.12.0a0+0291f960b6'):
        pytest.skip('requires pinned FSDP2')
    pytest.importorskip('megatron.core.distributed.torch_fully_sharded_data_parallel')
    if not torch.distributed.is_gloo_available():
        pytest.skip('requires Gloo')
    torch.multiprocessing.spawn(_rank,args=(str(tmp_path),),nprocs=2)


@pytest.mark.skipif(os.environ.get('Q35_HEAD_PARAM_ONLY_GA4_GATE') != '1', reason='explicit two-rank experimental parameter-only gate')
def test_masked_direct_head_param_only_ga4_contract(tmp_path):
    if not torch.__version__.startswith('2.12.0a0+0291f960b6'):
        pytest.skip('requires pinned FSDP2')
    pytest.importorskip('megatron.core.distributed.torch_fully_sharded_data_parallel')
    if not torch.distributed.is_gloo_available():pytest.skip('requires Gloo')
    torch.multiprocessing.spawn(_rank,args=(str(tmp_path),True),nprocs=2)
