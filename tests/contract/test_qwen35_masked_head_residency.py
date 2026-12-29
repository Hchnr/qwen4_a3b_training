"""GA4 CPU contract: masked backward skip + direct AG + output-head residency."""
from contextlib import ExitStack
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn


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


def _rank(rank, root):
    import torch.distributed as dist
    from torch.distributed.device_mesh import DeviceMesh
    from megatron.core.distributed import torch_fully_sharded_data_parallel as native
    from qwen_sft.megatron.fsdp import _torch_fsdp2_dense_schedule
    from qwen_sft.megatron.linear_ce import enable_masked_head

    dist.init_process_group('gloo', init_method=(Path(root) / 'pg').as_uri(),
                            world_size=2, rank=rank, timeout=timedelta(seconds=120))
    try:
        mesh = DeviceMesh.from_group(dist.group.WORLD, 'cpu')
        def run(resident):
            torch.manual_seed(425)
            model = _Model().bfloat16()
            enable_masked_head([model], chunk_rows=8)
            cfg = SimpleNamespace(transformer_impl='transformer_engine', recompute_granularity='full')
            ddp = SimpleNamespace(reshard_after_forward=True, finalize=lambda: None)
            observations=[]
            with ExitStack() as stack:
                stack.enter_context(_torch_fsdp2_dense_schedule(
                    forward_prefetch=False, accumulate_layers=0, accumulate_vision=False,
                    accumulate_output=resident, skip_masked_head_backward_unshard=True,
                    single_weight_all_gather=True, defer_output_prefetch=True))
                stack.enter_context(patch.object(native.DeviceMesh, 'from_group', return_value=mesh))
                wrapper=native.TorchFullyShardedDataParallel(cfg, ddp, model, process_group=dist.group.WORLD)
                head=model.language_model.output_layer
                optim=torch.optim.AdamW(wrapper.parameters(), lr=1e-3, foreach=False)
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
                        observations.extend((rows.detach().clone(),loss.detach().clone(),x.grad.clone()))
                        group,=head._get_fsdp_state()._fsdp_param_groups
                        assert group.is_unsharded == (resident and slot < 3), (resident,step,slot)
                    observations.extend(p.grad.to_local().clone() for p in wrapper.parameters() if p.grad is not None)
                    optim.step()
                    observations.extend(p.to_local().detach().clone() for p in wrapper.parameters())
                    observations.extend(v.detach().clone() for state in optim.state.values() for v in state.values() if isinstance(v,torch.Tensor))
                counts=(sum(c.args[0].numel()==384 for c in gather.call_args_list),
                        sum(c.kwargs['input'].numel()==384 for c in scatter.call_args_list))
            return observations,counts
        with patch('megatron.core.num_microbatches_calculator.get_num_microbatches', return_value=4):
            baseline,bc=run(False)
            actual,ac=run(True)
        assert bc==(12,12),bc
        assert ac==(3,3),ac
        assert len(actual)==len(baseline)
        for a,b in zip(actual,baseline,strict=True):
            torch.testing.assert_close(a,b,rtol=.025,atol=.003)
    finally:
        dist.destroy_process_group()


def test_masked_direct_head_residency_ga4_contract(tmp_path):
    if not torch.__version__.startswith('2.12.0a0+0291f960b6'):
        pytest.skip('requires pinned FSDP2')
    pytest.importorskip('megatron.core.distributed.torch_fully_sharded_data_parallel')
    if not torch.distributed.is_gloo_available():
        pytest.skip('requires Gloo')
    torch.multiprocessing.spawn(_rank,args=(str(tmp_path),),nprocs=2)
