"""Runtime identity inputs for private 3K research; not authorization alone.

Requires the verified-import pre-wrap hook to have run immediately before the
adapter, plus the normal fresh proof replay and source-provider verification.
Digests are sensitive correlators and must stay out of output/log files.
"""
from dataclasses import asdict
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import socket
import sys
import torch
import torch.distributed as dist
from qwen_sft.assets import MEGATRON_REVISION
from tools.flash_next_stage4_three_k_launch_binding import manifest_from_runtime,plan_identity

_PACKAGES=('torch','transformer-engine','transformers','numpy','pyarrow','av','tiktoken','xgrammar',
           'triton','flash-linear-attention','fla-core','tilelang','apache-tvm-ffi')


def _hash_file(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def _code_digest(root):
    root=Path(root).resolve(strict=True);digest=hashlib.sha256();count=0
    for prefix in ('src/qwen_sft','tools'):
        directory=root/prefix
        for path in sorted(directory.rglob('*.py')):
            if path.is_symlink() or not path.is_file():raise ValueError('code snapshot rejected')
            relative=path.relative_to(root).as_posix().encode()
            digest.update(len(relative).to_bytes(4,'big'));digest.update(relative)
            with path.open('rb') as stream:
                while True:
                    chunk=stream.read(1<<20)
                    if not chunk:break
                    digest.update(chunk)
            count+=1
    if not 1<=count<=5000:raise ValueError('code snapshot rejected')
    return digest.hexdigest()


def _runtime_facts(source_settings):
    expected_threads=os.environ.get('QWEN_THREE_K_OMP_THREADS')
    if (expected_threads not in ('2','8') or os.environ.get('OMP_NUM_THREADS') != expected_threads
            or torch.get_num_threads() != int(expected_threads)):
        raise ValueError('research thread identity rejected')
    packages={}
    for name in _PACKAGES:
        try:packages[name]=metadata.version(name)
        except metadata.PackageNotFoundError:packages[name]=None
    if dist.get_backend()=='nccl':
        if not torch.cuda.is_available():raise ValueError('GPU runtime unavailable')
        device=torch.cuda.get_device_properties(torch.cuda.current_device())
        gpu={'name':device.name,'total_memory':device.total_memory,'major':device.major,'minor':device.minor}
    elif dist.get_backend()=='gloo':gpu=None
    else:raise ValueError('unsupported runtime')
    env={key:value for key,value in os.environ.items()
         if key.startswith('QWEN_') and not key.startswith('QWEN_THREE_K_')}
    phase=os.environ.get('QWEN_THREE_K_PHASE_TRACE','0')
    prewarm=os.environ.get('QWEN_THREE_K_TOKEN_DP_PREWARM','0')
    if prewarm not in ('0','1'):raise ValueError('token DP prewarm identity rejected')
    owner_path=os.environ.get('QWEN_THREE_K_EXPERT_PLACEMENT')
    owner_expected=os.environ.get('QWEN_THREE_K_EXPERT_PLACEMENT_SHA256')
    owner_sha=None
    if owner_path is not None:
        path=Path(owner_path)
        if (not path.is_absolute() or path.is_symlink() or path.resolve(strict=True)!=path
                or not path.is_file() or path.stat().st_size>4*1024*1024):
            raise ValueError('expert placement identity rejected')
        owner_sha=_hash_file(path)
        if owner_expected!=owner_sha:raise ValueError('expert placement digest rejected')
    elif owner_expected is not None:
        raise ValueError('expert placement digest without path')
    timeout=os.environ.get('QWEN_THREE_K_NCCL_TIMEOUT_SECONDS')
    if phase not in ('0','1') or (phase=='1' and timeout!='900') or (phase=='0' and timeout is not None):
        raise ValueError('research phase identity rejected')
    if phase=='1':
        nccl={'TORCH_NCCL_TRACE_BUFFER_SIZE':'4096','TORCH_NCCL_DUMP_ON_TIMEOUT':'1',
              'TORCH_NCCL_ENABLE_MONITORING':'1','TORCH_NCCL_DESYNC_DEBUG':'1',
              'TORCH_NCCL_ASYNC_ERROR_HANDLING':'1','TORCH_NCCL_ENABLE_TIMING':'0'}
        if any(os.environ.get(k)!=v for k,v in nccl.items()):raise ValueError('NCCL flight recorder identity rejected')
    return {'source_settings':asdict(source_settings),'packages':packages,'python':sys.version,
            'platform':platform.machine(),'cuda':torch.version.cuda,'gpu':gpu,'backend':dist.get_backend(),
            'megatron_revision':MEGATRON_REVISION,'qwen_env':env,
            'omp_threads':int(expected_threads),'torch_threads':torch.get_num_threads(),
            'phase_trace':phase,'phase_timeout_seconds':timeout,'token_dp_prewarm':prewarm,
            'expert_placement_sha256':owner_sha}


def _digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


class ThreeKRuntimeEvidence:
    """Recompute live declarations at admission; never serialize evidence."""
    def __init__(self,*,runtime,train_settings,source_settings,diagnostic,variant,steps,run_nonce,root,
                 comparison_scope='paired'):
        if (type(run_nonce) is not str or len(run_nonce)!=64 or any(c not in '0123456789abcdef' for c in run_nonce)
                or variant not in ('A_prime','B') or type(steps) is not int or not 1<=steps<=60
                or comparison_scope not in ('paired','single_arm') or (comparison_scope=='single_arm' and variant!='B')):
            raise ValueError('runtime evidence rejected')
        self.runtime,self.train_settings,self.source_settings=runtime,train_settings,source_settings
        self.diagnostic,self.variant,self.steps,self.run_nonce,self.root=diagnostic,variant,steps,run_nonce,Path(root)
        self.comparison_scope=comparison_scope
    def _manifest(self,node_plan_ids):
        loader=self.runtime.loader
        if loader.variant!=self.variant or loader._source_settings!=self.source_settings:
            raise ValueError('runtime evidence rejected')
        return manifest_from_runtime(self.train_settings,loader,node_plan_ids,steps=self.steps,
            model_identity=_hash_file(self.diagnostic.proof),code_identity=_code_digest(self.root),
            runtime_identity=_digest(_runtime_facts(self.source_settings)),
            run_identity=_digest({'nonce':self.run_nonce,'variant':self.variant}),comparison_scope=self.comparison_scope)
    def manifest_factory(self,node_plan_ids):
        manifest=self._manifest(node_plan_ids)
        observed=self._manifest(node_plan_ids)
        node_identity=hashlib.sha256(socket.gethostname().encode()).hexdigest()
        return manifest,observed,node_identity
    def verify_private_evidence(self,manifest,binding):
        try:
            node=dist.get_rank()//8
            if plan_identity(binding,node)!=manifest['node_plan_ids'][node]:return False
            return self._manifest(manifest['node_plan_ids'])==manifest
        except Exception:return False
    def __repr__(self):return '<private runtime evidence>'
    def __reduce__(self):raise RuntimeError('runtime evidence cannot be serialized')
    __getstate__=__reduce__
