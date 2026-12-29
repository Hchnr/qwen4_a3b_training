#!/usr/bin/env python3
"""Rebuild eight original Action58 text/label/mask packs from verified training traces."""
import argparse
import hashlib
import json
import os
from pathlib import Path

if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
    raise RuntimeError('This fixture builder is CPU-only; set CUDA_VISIBLE_DEVICES empty')
import torch
from qwen_sft.config import load_run_settings
from qwen_sft.data.action58 import _batch_trace
from qwen_sft.data.catalogs import build_registry, load_manifest
from qwen_sft.data.windows import Drop, WindowReader
from qwen_sft.sft.action_text import select_chunk
from qwen_sft.sft.collate import collate_microbatch, collate_one
from qwen_sft.sft.conversation import QwenSFTEncoder
from trace_select import select_training_rows


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--trace-dir',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--iteration',type=int,default=5)
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    torch.set_num_threads(1)
    settings=load_run_settings(args.config)
    data,sft=settings.data,settings.sft
    if data.mode!='fixed' or sft.sequence_length!=16128 or not sft.fixed_length_padding:
        raise ValueError('requires original fixed 16128-padded recipe')
    sources=load_manifest(data.manifest_toml,expected_count=data.expected_sources,
                          expected_ratio_sum=data.expected_ratio_sum,expected_toml_sha256=data.manifest_sha256,
                          expected_manifest_sha256=data.ordered_pairs_sha256)
    registry=build_registry(sources)
    reader=WindowReader(sources,registry=registry,cache_dir=data.episode_cache)
    encoder=QwenSFTEncoder.from_pretrained(settings.model.hf_path,revision=settings.model.hf_revision,
                 vision_token_budget=sft.vision_token_budget,reserved_answer_tokens=sft.reserved_answer_tokens,
                 max_sequence_length=sft.max_sequence_length)
    cached={};packs=[]
    rows=select_training_rows(args.trace_dir,args.iteration)
    trace_shas={}
    for owner in range(8):
        trace_path=args.trace_dir/f'dp_rank_{owner:05d}.jsonl'
        hasher=hashlib.sha256()
        with trace_path.open('rb') as f:
            while block:=f.read(1024*1024):hasher.update(block)
        trace_shas[str(trace_path)]=hasher.hexdigest()
    try:
        for rank in range(2):
            for slot in range(4):
                trace,row=rows[(rank,slot)]
                if row['execution_rank']!=rank:raise ValueError('unexpected execution rank')
                encoded=[]
                for sample in row['samples']:
                    key=(sample['key'],sample['source'],sample['index'],sample['epoch'],sample['chunk'],
                         sample['input_ids_hash'],sample['labels_hash'],sample['mask_hash'],sample['pixels_hash'],
                         tuple(tuple(x) for x in sample['grid']))
                    if key not in cached:
                        window=reader.fetch(sample['source'],sample['index'],sample['epoch'],
                                            media_policy=data.camera_policy,augment=False)
                        if isinstance(window,Drop) or window.key.digest()!=sample['key']:
                            raise ValueError('failed to reproduce original sample identity')
                        chunk=select_chunk(window.actions,window.loss_mask,window.time_s,seed=data.seed,
                                           source_position=sample['source'],episode_index=window.key.episode_index,
                                           window_index=window.key.window_index,epoch=sample['epoch'],
                                           rows_per_chunk=sft.chunk_rows,numeric_scale=sft.numeric_scale)
                        if chunk.row_start//sft.chunk_rows!=sample['chunk']:raise ValueError('chunk mismatch')
                        batch=collate_one(encoder.encode(window,chunk));seen=_batch_trace(batch)
                        for field in ('input_ids_hash','labels_hash','mask_hash','pixels_hash','grid','sequence_length'):
                            if seen[field]!=sample[field]:raise ValueError(f'sample {field} mismatch')
                        cached[key]=batch
                    seen=_batch_trace(cached[key])
                    for field in ('input_ids_hash','labels_hash','mask_hash','pixels_hash','grid','sequence_length'):
                        if seen[field]!=sample[field]:raise ValueError(f'cached sample {field} mismatch')
                    encoded.append(cached[key])
                packed=collate_microbatch(encoded,padding_length=16128,max_segment_length=sft.max_sequence_length,
                                          precompute_mrope=False,pack_segment_alignment=data.pack_segment_alignment,
                                          compact_pack_padding=data.compact_pack_padding)
                seen=_batch_trace(packed)
                for field in ('input_ids_hash','labels_hash','mask_hash','pixels_hash','grid','sequence_length'):
                    if seen[field]!=row[field]:raise ValueError(f'pack {rank} {field} mismatch')
                labels=packed.labels.detach().cpu().contiguous()
                mask=packed.loss_mask.detach().cpu().contiguous()
                if labels.shape!=(1,16128) or mask.shape!=labels.shape:
                    raise ValueError(f'unexpected label/mask shape {labels.shape}, {mask.shape}')
                packs.append({'rank':rank,'slot':row['execution_microbatch'],'labels':labels,'mask':mask,
                              'labels_hash':row['labels_hash'],'mask_hash':row['mask_hash'],
                              'trace_path':str(trace),'input_ids_hash':row['input_ids_hash'],
                              'pixels_hash':row['pixels_hash'],'grid':row['grid'],
                              'sample_keys':[{'key':x['key'],'source':x['source'],'index':x['index'],
                                              'epoch':x['epoch'],'chunk':x['chunk']} for x in row['samples']],
                              'num_supervised':int(mask.sum().item())})
    finally:
        reader.close()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('xb') as f:torch.save({'iteration':args.iteration,'trace_shas':trace_shas,'packs':packs},f)
    h=hashlib.sha256()
    with args.output.open('rb') as f:
        while data:=f.read(1024*1024):h.update(data)
    print(json.dumps({'fixture':str(args.output),'sha256':h.hexdigest(),'packs':len(packs),
                      'unique_samples':len(cached),'counts':[x['num_supervised'] for x in packs],
                      'limitation':'labels and masks are from original traces; hidden activations must be supplied separately'},indent=2))

if __name__=='__main__':main()
