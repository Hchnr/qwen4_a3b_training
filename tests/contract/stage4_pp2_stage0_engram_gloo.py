"""WORLD4 stage-local lookup contract using the real Megatron embedding.

Two ranks own a small real safetensors PLE table; the other two represent a
second pipeline stage and never enter table lookups. CPU/Gloo only: this is
not a PP2 model, 180B import, checkpoint recovery, or an MFU benchmark.
"""
import json
import os
from pathlib import Path
import tempfile
from datetime import timedelta
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors.torch import save_file

from qwen_sft.megatron.flash_next.ple_reader import PLE_PREFIX, PLEShardReader
from qwen_sft.megatron.flash_next.pp2_stage0_engram import (
    load_stage0_frozen_engram, stage0_engram_cpu_initialization,
)


def _write_hf(root):
    values=torch.arange(16*4,dtype=torch.float32).reshape(16,4).bfloat16()
    weight_map={}
    for shard in range(4):
        key=f'{PLE_PREFIX}{shard}.weight';filename=f'part-{shard}.safetensors'
        save_file({key:values[shard*4:(shard+1)*4].contiguous()},str(root/filename))
        weight_map[key]=filename
    (root/'model.safetensors.index.json').write_text(json.dumps(
        {'metadata':{'total_size':values.numel()*values.element_size()},'weight_map':weight_map}))
    return values


def _worker(rank, root, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group('gloo',init_method='file://'+rendezvous,rank=rank,world_size=4,
                            timeout=timedelta(seconds=90))
    try:
        stage=dist.new_group(ranks=[0,1],backend='gloo',timeout=timedelta(seconds=60))
        singleton=[dist.new_group(ranks=[i],backend='gloo',timeout=timedelta(seconds=60)) for i in range(4)]
        if rank in (0,1):
            from megatron.bridge.models.qwen.qwen4_exp.modeling.ep_ngram_embedding import FrozenEPNgramEmbedding
            cfg=SimpleNamespace(expert_tensor_parallel_size=1,params_dtype=torch.bfloat16,
                                perform_initialization=False,use_cpu_initialization=False)
            reader=PLEShardReader(root,num_shards=4,shard_rows=4,width=4)

            def make_model():
                model=torch.nn.Module()
                with stage0_engram_cpu_initialization(stage,singleton[rank],stage_members=(0,1)):
                    model.embedding=FrozenEPNgramEmbedding(cfg,16,4,init_method=lambda _:None,
                                                           ep_group=stage,expt_dp_group=singleton[rank])
                assert model.embedding.weight.device.type=='cpu'
                assert not cfg.use_cpu_initialization
                return model

            model=make_model()
            embedding=load_stage0_frozen_engram(model,reader,stage_group=stage,owner_group=singleton[rank],
                                                stage_members=(0,1),chunk_rows=3)
            values=torch.arange(16*4,dtype=torch.float32).reshape(16,4).bfloat16()
            assert torch.equal(embedding.weight,values[rank*8:(rank+1)*8])
            ids=(torch.tensor([[0,15,8,0,6]]) if rank==0 else torch.tensor([[15,7,1,7,9]]))
            result=embedding(ids)
            assert torch.equal(result,values[ids])
            weight=torch.tensor([.25,.5,.75,1.],requires_grad=True)
            (result.float()*weight).sum().backward()
            expected=values[ids].float().sum(dim=(0,1))
            assert torch.equal(weight.grad,expected)
            assert embedding.weight.requires_grad is False and not hasattr(embedding,'_host_engram_owner')

            # A single owner read error rejects both stage ranks before the
            # host lookup is installed; neither partially loaded model is usable.
            bad=make_model();bad_reader=PLEShardReader(root,num_shards=4,shard_rows=4,width=4)
            if rank==1:
                def fail(*_args,**_kwargs):raise OSError('injected read failure')
                bad_reader.read_for_ep_embedding=fail
            try:
                load_stage0_frozen_engram(bad,bad_reader,stage_group=stage,owner_group=singleton[rank],
                                           stage_members=(0,1),chunk_rows=3)
            except RuntimeError:
                pass
            else:
                raise AssertionError('all stage-zero ranks must reject a partial read')
            assert not hasattr(bad.embedding,'_frozen_host_engram_owner')
        else:
            try:
                with stage0_engram_cpu_initialization(stage,singleton[rank],stage_members=(0,1)):
                    raise AssertionError('non-stage rank entered')
            except ValueError:
                pass
            else:
                raise AssertionError('non-stage rank must be rejected')
        # Stage1 never participates in PLE collectives and can still reach the
        # shared barrier once stage0 has completed or rejected its local work.
        dist.barrier()
    finally:
        dist.destroy_process_group()


def main():
    os.environ['CUDA_VISIBLE_DEVICES']=''
    os.environ['OMP_NUM_THREADS']='1'
    with tempfile.TemporaryDirectory(prefix='pp2-stage0-engram-',dir='/tmp') as directory:
        root=Path(directory);_write_hf(root)
        mp.spawn(_worker,args=(str(root),str(root/'gloo-init')),nprocs=4,join=True)
    print('PASS real FrozenEPNgramEmbedding stage0 CPU owner/lookup WORLD4; no pipeline training or MFU')


if __name__=='__main__':main()
