"""Bounded, one-tensor-at-a-time raw little-endian diagnostic archive."""
import hashlib,json,os
from pathlib import Path
import torch
from torch.distributed.tensor import DTensor

MAX_TENSOR_BYTES=64<<20
MAX_ARCHIVE_BYTES=2<<30


def local(t):return t.to_local() if isinstance(t,DTensor) else t


def descriptor(t):
    v=local(t.detach())
    n=v.numel()*v.element_size()
    if n>MAX_TENSOR_BYTES:raise ValueError('one local tensor exceeds predeclared 64 MiB bound')
    cpu=v.contiguous().cpu();raw=cpu.reshape(-1).view(torch.uint8).numpy().tobytes()
    if len(raw)!=n:raise ValueError('tensor byte size mismatch')
    info={'global_shape':list(t.shape),'local_shape':list(v.shape),'local_stride':list(v.stride()),
          'dtype':str(v.dtype),'requires_grad':bool(t.requires_grad),'sha256':hashlib.sha256(raw).hexdigest()}
    if isinstance(t,DTensor):
        info['placements']=[str(x) for x in t.placements]
        info['mesh_shape']=list(t.device_mesh.mesh.shape)
        info['mesh_ranks']=t.device_mesh.mesh.detach().cpu().tolist()
    return info,raw


class TensorArchive:
    def __init__(self,root,rank):
        self.root=Path(root);self.rank=rank;self.path=self.root/f'tensors-rank-{rank}.bin'
        self.file=self.path.open('xb');self.offset=0;self.records={};self.closed=False
    def add(self,category,name,tensor):
        if self.closed or not category or not isinstance(name,str):raise ValueError('invalid record')
        key=category+'/'+name
        if key in self.records:raise ValueError('duplicate record')
        if tensor is None:self.records[key]={'none':True};return
        info,raw=descriptor(tensor)
        if self.offset+len(raw)>MAX_ARCHIVE_BYTES:raise ValueError('rank archive exceeds 2 GiB')
        self.file.write(raw);info.update(offset=self.offset,nbytes=len(raw),none=False)
        self.offset+=len(raw);self.records[key]=info
    def finish(self):
        if self.closed:raise ValueError('archive already closed')
        self.file.flush();os.fsync(self.file.fileno());self.file.close();self.closed=True
        manifest={'rank':self.rank,'bytes':self.offset,'records':self.records}
        path=self.root/f'tensors-rank-{self.rank}.json';tmp=path.with_suffix('.json.tmp')
        with tmp.open('x') as stream:json.dump(manifest,stream,sort_keys=True);stream.write('\n');stream.flush();os.fsync(stream.fileno())
        tmp.replace(path)
    def abort(self):
        if not self.closed:self.file.close();self.closed=True
