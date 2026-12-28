#!/usr/bin/env python3
"""Reread real duplicate windows independently; no distributed process or CUDA."""
import argparse
import collections
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
    raise RuntimeError('Set CUDA_VISIBLE_DEVICES to an empty string before starting the CPU contract')

import torch
from qwen_sft.config import load_run_settings
from qwen_sft.data.action58 import _batch_trace
from qwen_sft.data.catalogs import build_registry, load_manifest
from qwen_sft.data.windows import Drop, WindowReader
from qwen_sft.sft.action_text import select_chunk
from qwen_sft.sft.collate import collate_microbatch, collate_one
from qwen_sft.sft.conversation import QwenSFTEncoder

BASE = Path('/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe')
TRACE = BASE/'results/master-16128-core24-headag-attn8-validate24-1229a/trace/dp_rank_00000.jsonl'
CONFIG = BASE/'src-863ee4b/configs/run/qwen35_bf16_16128_g32_flashqla_core24_lrope_visionstack_headag_attn8_validate24.toml'
OUT = Path('/share-mixed/project/eai_pwm/home/hcr/tmp/q35-vision-dedup-analysis-1229/real-pixels-cpu-contract.json')

def value_bytes(t):
    return t.detach().cpu().contiguous().numpy().tobytes()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--save-fixture', type=Path)
    a=parser.parse_args()
    begin=datetime.now(timezone.utc).isoformat()
    assert not torch.cuda.is_available()
    torch.set_num_threads(1)
    settings=load_run_settings(CONFIG)
    assert settings.data.mode=='fixed' and settings.sft.sequence_length==16128
    row=next(json.loads(line) for line in TRACE.open() if json.loads(line)['iteration']==5)
    assert row['execution_rank']==0 and row['execution_microbatch']==0
    groups=collections.OrderedDict()
    for sample in row['samples']:
        key=(sample['pixels_hash'],tuple(tuple(g) for g in sample['grid']))
        groups.setdefault(key,[]).append(sample)
    assert len(groups)==3 and len(row['samples'])==18
    data=settings.data;sft=settings.sft
    sources=load_manifest(data.manifest_toml, expected_count=data.expected_sources,
                          expected_ratio_sum=data.expected_ratio_sum, expected_toml_sha256=data.manifest_sha256,
                          expected_manifest_sha256=data.ordered_pairs_sha256)
    registry=build_registry(sources)
    def read_real(sample):
        # Fresh reader and encoder each time: never use the training fetch/collate cache.
        reader=WindowReader(sources, registry=registry, cache_dir=data.episode_cache)
        try:
            encoder=QwenSFTEncoder.from_pretrained(settings.model.hf_path, revision=settings.model.hf_revision,
                vision_token_budget=sft.vision_token_budget,reserved_answer_tokens=sft.reserved_answer_tokens,
                max_sequence_length=sft.max_sequence_length)
            window=reader.fetch(sample['source'],sample['index'],sample['epoch'],
                                media_policy=data.camera_policy,augment=False)
            if isinstance(window,Drop):raise RuntimeError(f"Real trace sample dropped: {window.reason}")
            assert window.key.digest()==sample['key']
            chunk=select_chunk(window.actions,window.loss_mask,window.time_s,seed=data.seed,
                               source_position=sample['source'],episode_index=window.key.episode_index,
                               window_index=window.key.window_index,epoch=sample['epoch'],
                               rows_per_chunk=sft.chunk_rows,numeric_scale=sft.numeric_scale)
            assert chunk.row_start//sft.chunk_rows==sample['chunk']
            batch=collate_one(encoder.encode(window,chunk))
            observed=_batch_trace(batch)
            for name in ('input_ids_hash','labels_hash','mask_hash','pixels_hash','grid','sequence_length'):
                assert observed[name]==sample[name], (sample['source'],name)
            return batch
        finally:
            reader.close()
    refs={};checks=[]
    for key,samples in groups.items():
        assert len(samples)>1
        first=read_real(samples[0]);second=read_real(samples[1])
        assert first.pixel_values.device.type == second.pixel_values.device.type == 'cpu'
        for name in ('input_ids','labels','loss_mask','pixel_values','image_grid_thw'):
            x=getattr(first,name);y=getattr(second,name)
            assert x.dtype==y.dtype and x.shape==y.shape
            assert x.data_ptr()!=y.data_ptr(), ('same storage',name)
            assert value_bytes(x)==value_bytes(y), ('byte mismatch',name)
        for item in samples:
            observed=_batch_trace(first)
            for name in ('input_ids_hash','labels_hash','mask_hash','pixels_hash','grid','sequence_length'):
                assert observed[name]==item[name],name
        refs[key]=first
        checks.append({'source':samples[0]['source'],'index':samples[0]['index'],'epoch':samples[0]['epoch'],
                       'repeats_in_original_pack':len(samples),'independent_reads':2,
                       'pixels_shape':list(first.pixel_values.shape),'pixels_dtype':str(first.pixel_values.dtype),
                       'grid':first.image_grid_thw.tolist(),'byte_identity':True})
    ordered=[refs[(x['pixels_hash'],tuple(tuple(g) for g in x['grid']))] for x in row['samples']]
    packed=collate_microbatch(ordered,padding_length=16128,max_segment_length=sft.max_sequence_length,
                              precompute_mrope=False,pack_segment_alignment=data.pack_segment_alignment,
                              compact_pack_padding=data.compact_pack_padding)
    for key in ('input_ids_hash','labels_hash','mask_hash','pixels_hash','grid','sequence_length'):
        assert _batch_trace(packed)[key]==row[key],key
    unique=list(refs.values());unique_grid=torch.cat([x.image_grid_thw for x in unique])
    unique_pixels=torch.cat([x.pixel_values for x in unique])
    merge_unit=2**2
    offsets={};patch_offsets={};u=p=0
    for key,batch in refs.items():
        patch_count=sum(math.prod(g) for g in batch.image_grid_thw.tolist())
        assert patch_count % merge_unit == 0 and patch_count==len(batch.pixel_values)
        offsets[key]=(u,patch_count//merge_unit);patch_offsets[key]=(p,patch_count)
        u+=patch_count//merge_unit;p+=patch_count
    idx=[];patch_idx=[]
    for x in row['samples']:
        key=(x['pixels_hash'],tuple(tuple(g) for g in x['grid']))
        start,size=offsets[key];idx.extend(range(start,start+size))
        start,size=patch_offsets[key];patch_idx.extend(range(start,start+size))
    idx=torch.tensor(idx,dtype=torch.long);patch_idx=torch.tensor(patch_idx,dtype=torch.long)
    # Full-byte equivalence of original pack pixel tensor and expanded independent unique tensors.
    expanded=unique_pixels.index_select(0,patch_idx)
    assert value_bytes(expanded)==value_bytes(packed.pixel_values)
    assert [g for x in row['samples'] for g in x['grid']]==packed.image_grid_thw.tolist()
    # This verifies the index-select Jacobian only, not the visual network backward.
    torch.manual_seed(517)
    features=torch.randn((u,32),dtype=torch.float32,requires_grad=True)
    upstream=torch.randn((len(idx),32),dtype=torch.float32)
    grad=torch.autograd.grad((features.index_select(0,idx)*upstream).sum(),features)[0]
    expected=torch.zeros_like(features).index_add_(0,idx,upstream)
    torch.testing.assert_close(grad,expected,rtol=0,atol=0)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    if a.save_fixture:
        a.save_fixture.parent.mkdir(parents=True,exist_ok=True)
        torch.save({'pixels_full':packed.pixel_values,'grid_full':packed.image_grid_thw,
                    'pixels_unique':unique_pixels,'grid_unique':unique_grid,
                    'expansion_index':idx,'patch_index':patch_idx},a.save_fixture)
    result={'status':'PASS','began_utc':begin,'ended_utc':datetime.now(timezone.utc).isoformat(),
            'trace':str(TRACE),'iteration':5,'execution_rank':0,'microbatch':0,'sample_count':len(ordered),
            'source_groups':checks,'full_pixel_bytes_match_expanded_unique':True,
            'full_input_label_mask_pixel_hash_match_trace':True,'unique_merged_tokens':u,
            'original_merged_tokens':len(idx),'cpu_fp32_index_select_jacobian_exact':True,
            'limitations':'6 independent window rereads, one original pack. CPU-only; does not check mRoPE, real vision model forward/backward, full-model gradients or MFU.'}
    a.out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

if __name__=='__main__':main()
