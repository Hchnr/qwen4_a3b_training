#!/usr/bin/env python3
"""Copy the exact Qwen3.5 BF16 output head from validated DCP extents to node-local disk."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import torch
from torch.distributed.checkpoint import FileSystemReader
from torch.distributed.checkpoint.metadata import MetadataIndex, TensorStorageMetadata


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    metadata=FileSystemReader(args.checkpoint).read_metadata()
    key='language_model.output_layer.weight'
    m=metadata.state_dict_metadata[key]
    if not isinstance(m,TensorStorageMetadata) or m.size!=torch.Size([248320,4096]) or m.properties.dtype!=torch.bfloat16:
        raise ValueError('unexpected head checkpoint metadata')
    weight=torch.empty(m.size,dtype=torch.bfloat16)
    spans=[]
    for chunk in sorted(m.chunks,key=lambda x:x.offsets[0]):
        start,col=chunk.offsets; rows,cols=chunk.sizes
        if col!=0 or cols!=4096 or start!=(spans[-1][1] if spans else 0):raise ValueError('gap/overlap in head chunks')
        storage=metadata.storage_data[MetadataIndex(key,chunk.offsets)]
        with (args.checkpoint/storage.relative_path).open('rb') as f:
            f.seek(storage.offset)
            part=torch.load(io.BytesIO(f.read(storage.length)),map_location='cpu',weights_only=True)
        if part.shape!=chunk.sizes or part.dtype!=torch.bfloat16 or not torch.isfinite(part).all():
            raise ValueError('invalid head chunk')
        weight[start:start+rows].copy_(part)
        if not torch.equal(weight[start:start+rows].contiguous().view(torch.uint8),part.contiguous().view(torch.uint8)):
            raise RuntimeError('head DCP chunk copy differs at byte level')
        spans.append([start,start+rows]);del part
    if not spans or spans[-1][1]!=248320:raise ValueError('incomplete head chunks')
    with args.output.open('xb') as f:torch.save(weight,f)
    h=hashlib.sha256()
    with args.output.open('rb') as f:
        while data:=f.read(1024*1024):h.update(data)
    print(json.dumps({'name':key,'shape':list(weight.shape),'dtype':str(weight.dtype),
                      'chunks':spans,'sha256':h.hexdigest(),'output':str(args.output)}),flush=True)

if __name__=='__main__':main()
