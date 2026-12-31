"""Private all-rank identity contract for A'/3K-B repeated-update research.

Only binds independently verified declarations; this is not a security
boundary, a launcher, or permission to train. All fingerprints remain in RAM.
"""
from dataclasses import dataclass
import hashlib
import json
import os
import re
import select
import stat
import struct
import time
import torch
import torch.distributed as dist
from tools.flash_next_stage4_three_k_loader import audit_binding

_SCHEME='three-k-same-first-update-v1'
_CLOCK='per-rank-monotonic-entry-to-entry-world-max-incomplete-v1'
_KEYS=frozenset({'scheme','variant','physical_seqlen','micro_batch_size','grad_accumulation','global_batch_size',
    'precision','fp8','expert_topk','expert_parallel','world_size','data_parallel','tensor_parallel',
    'pipeline_parallel','context_parallel','expert_tensor_parallel','fsdp_version','no_save','resume',
    'data_kind','router_sample_interval','mfu_sample_interval','timing_definition','source_identity',
    'model_identity','code_identity','runtime_identity','run_identity','node_plan_ids','steps','repeat_first_update',
    'qsa_mode','qsa_force_sparse','qsa_dense_implicit','qsa_compress_ratio','qsa_budget_tokens','qsa_layers',
    'comparison_scope'})
_IDS=('source_identity','model_identity','code_identity','runtime_identity','run_identity')
_ARM=frozenset({'variant','physical_seqlen','grad_accumulation','global_batch_size','run_identity'})
_HEX=re.compile('[0-9a-f]{64}')


@dataclass(frozen=True,repr=False)
class ThreeKResearchBinding:
    rank: int
    arm_fingerprint: str
    comparison_fingerprint: str
    variant: str
    physical: int
    steps: int
    node_plan_id: str
    qsa_mode: str='native_unmodified'
    qsa_dense_implicit: bool=False
    comparison_scope: str='paired'
    def __repr__(self):return '<private research binding; launch incomplete>'
    def __reduce__(self):raise RuntimeError('research binding cannot be serialized')
    __getstate__=__reduce__


class SameDataLedger:
    """Process-local, nonserializable A-prime then B comparison anchor.

    A separate orchestrator must hold and deliver pipe receipts if arms run in
    different processes. This object is not an admission proof.
    """
    def __init__(self,*,single_arm=False):
        if type(single_arm) is not bool:raise ValueError('comparison scope rejected')
        self.single_arm=single_arm;self._reference=None;self._complete_b=False;self._poisoned=False
    def accepts(self,binding):
        if type(binding) is not ThreeKResearchBinding or self._complete_b or self._poisoned:return False
        if self.single_arm:
            return binding.variant=='B' and binding.comparison_scope=='single_arm' and self._reference is None
        if binding.comparison_scope!='paired':return False
        if binding.variant=='A_prime':return self._reference is None
        return binding.variant=='B' and self._reference==(binding.rank,binding.comparison_fingerprint,binding.steps)
    def _complete(self,binding):
        if not self.accepts(binding):raise ValueError('comparison identity rejected')
        if binding.variant=='A_prime':self._reference=(binding.rank,binding.comparison_fingerprint,binding.steps)
        else:self._complete_b=True
    def _poison(self):self._reference=None;self._poisoned=True
    def write_reference(self,fd):
        """One fixed private receipt to an inherited anonymous pipe, never a file."""
        if (self._reference is None or self._complete_b or self._poisoned or type(fd) is not int
                or not stat.S_ISFIFO(os.fstat(fd).st_mode)):
            raise ValueError('comparison receipt rejected')
        rank,digest,steps=self._reference
        payload=struct.pack('!4sHI32s',b'3KR1',rank,steps,bytes.fromhex(digest))
        if os.write(fd,payload)!=len(payload):raise RuntimeError('comparison receipt incomplete')
    @classmethod
    def read_reference(cls,fd,*,timeout=10):
        """Read a bounded inherited pipe receipt; caller must authenticate producer lifecycle."""
        if (type(fd) is not int or not stat.S_ISFIFO(os.fstat(fd).st_mode)
                or type(timeout) not in (int,float) or not 0<timeout<=60):
            raise ValueError('comparison receipt rejected')
        length=struct.calcsize('!4sHI32s');data=bytearray();deadline=time.monotonic()+timeout
        while len(data)<length:
            remaining=deadline-time.monotonic()
            if remaining<=0 or not select.select([fd],[],[],remaining)[0]:raise RuntimeError('comparison receipt timeout')
            chunk=os.read(fd,length-len(data))
            if not chunk:raise ValueError('comparison receipt incomplete')
            data.extend(chunk)
        magic,rank,steps,digest=struct.unpack('!4sHI32s',data)
        if magic!=b'3KR1' or rank>=16 or not 1<=steps<=60:raise ValueError('comparison receipt rejected')
        result=cls();result._reference=(rank,digest.hex(),steps)
        return result
    def __repr__(self):return '<private comparison ledger>'
    def __reduce__(self):raise RuntimeError('comparison ledger cannot be serialized')
    __getstate__=__reduce__


def _canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode('ascii')


def plan_identity(binding,node):
    """Hash complete local source+both variants, after independent validation."""
    audit_binding(binding,node)
    payload={'node':node,'source':[p.to_record() for p in binding.source_packs],
             'aprime':binding.aprime,'b':binding.b}
    return hashlib.sha256(_canonical(payload)).hexdigest()


def _local(manifest,observed,verify_private_evidence,binding,rank,local_rank,node_identity,world_size,local_world_size):
    if type(manifest) is not dict or set(manifest)!=_KEYS or type(observed) is not dict or _canonical(manifest)!=_canonical(observed):
        raise ValueError('identity rejected')
    variant=manifest['variant']
    if variant not in ('A_prime','B'):raise ValueError('identity rejected')
    physical,ga=(2048,4) if variant=='A_prime' else (3072,2)
    fixed={'scheme':_SCHEME,'physical_seqlen':physical,'micro_batch_size':1,'grad_accumulation':ga,
        'global_batch_size':16*ga,'precision':'bf16','fp8':False,'expert_topk':10,'expert_parallel':8,
        'world_size':16,'data_parallel':16,'tensor_parallel':1,'pipeline_parallel':1,'context_parallel':1,
        'expert_tensor_parallel':1,'fsdp_version':2,'no_save':True,'resume':False,
        'data_kind':'private_fixed_whole_samples','router_sample_interval':1,'mfu_sample_interval':1,
        'timing_definition':_CLOCK,'repeat_first_update':True,
        'qsa_force_sparse':False,'qsa_compress_ratio':4,'qsa_budget_tokens':2048,'qsa_layers':13}
    if any(type(manifest[k]) is not type(v) or manifest[k]!=v for k,v in fixed.items()):raise ValueError('identity rejected')
    implicit=os.environ.get('QWEN_FLASH_QSA_DENSE_IMPLICIT','0')
    packed=os.environ.get('QWEN_FLASH_QSA_PACKED_SHORTCUT','0')
    if (implicit not in ('0','1') or type(manifest['qsa_dense_implicit']) is not bool
            or manifest['qsa_dense_implicit']!=(implicit=='1')
            or packed not in ('0','1') or (packed=='1' and (implicit!='1' or variant!='B'))
            or manifest['qsa_mode']!=('packed_shortcut' if packed=='1' else 'native_unmodified')
            or manifest['comparison_scope'] not in ('paired','single_arm')
            or (manifest['comparison_scope']=='single_arm' and variant!='B')
            or type(manifest['steps']) is not int or not 1<=manifest['steps']<=60
            or any(type(manifest[k]) is not str or _HEX.fullmatch(manifest[k]) is None for k in _IDS)
            or type(manifest['node_plan_ids']) is not list or len(manifest['node_plan_ids'])!=2
            or any(type(x) is not str or _HEX.fullmatch(x) is None for x in manifest['node_plan_ids'])
            or type(rank) is not int or not 0<=rank<world_size or local_rank!=rank%local_world_size
            or type(node_identity) is not str or _HEX.fullmatch(node_identity) is None):
        raise ValueError('identity rejected')
    node=rank//local_world_size
    if plan_identity(binding,node)!=manifest['node_plan_ids'][node]:raise ValueError('identity rejected')
    if not callable(verify_private_evidence) or verify_private_evidence(manifest,binding) is not True:
        raise ValueError('identity rejected')
    arm=hashlib.sha256(_canonical(manifest)).digest()
    comparison=hashlib.sha256(_canonical({k:v for k,v in manifest.items() if k not in _ARM})).digest()
    return arm,comparison,bytes.fromhex(node_identity)


def _coordinate(manifest,observed,verify_private_evidence,binding,*,local_rank,node_identity,world_size,local_world_size):
    if not dist.is_initialized() or dist.get_world_size()!=world_size:raise RuntimeError('research WORLD unavailable')
    rank=dist.get_rank();failed=False
    try: arm,comparison,node=_local(manifest,observed,verify_private_evidence,binding,rank,local_rank,node_identity,world_size,local_world_size)
    except Exception:failed=True;arm=comparison=node=bytes(32)
    backend=dist.get_backend()
    if backend=='gloo':device=torch.device('cpu')
    elif backend=='nccl':device=torch.device('cuda',torch.cuda.current_device())
    else:raise RuntimeError('research backend rejected')
    payload=torch.tensor([int(failed),rank,local_rank if type(local_rank) is int and 0<=local_rank<256 else 255,*arm,*comparison,*node],dtype=torch.int64,device=device)
    rows=[torch.empty_like(payload) for _ in range(world_size)]
    try:
        dist.all_gather(rows,payload);rows=[r.cpu().tolist() for r in rows]
        if any(row[0] or row[1]!=i or row[2]!=i%local_world_size for i,row in enumerate(rows)):
            raise ValueError('rank rejected')
        if any(row[3:67]!=rows[0][3:67] for row in rows):raise ValueError('identity differs')
        nodes=[tuple(rows[i][67:99]) for i in range(0,world_size,local_world_size)]
        if len(set(nodes))!=len(nodes) or any(tuple(row[67:99])!=nodes[i//local_world_size] for i,row in enumerate(rows)):
            raise ValueError('node differs')
    except Exception:
        raise RuntimeError('research WORLD identity rejected') from None
    return ThreeKResearchBinding(rank,arm.hex(),comparison.hex(),manifest['variant'],manifest['physical_seqlen'],
                                 manifest['steps'],manifest['node_plan_ids'][rank//local_world_size],
                                 manifest['qsa_mode'],manifest['qsa_dense_implicit'],manifest['comparison_scope'])


def validate_three_k_launcher_binding(manifest,observed,verify_private_evidence,binding,*,local_rank,node_identity):
    return _coordinate(manifest,observed,verify_private_evidence,binding,local_rank=local_rank,
                       node_identity=node_identity,world_size=16,local_world_size=8)


def _coordinate_plan_ids(binding,*,world_size,local_world_size):
    """Derive both node plan identities from local audited bindings in WORLD."""
    if not dist.is_initialized() or dist.get_world_size()!=world_size:
        raise RuntimeError('research WORLD unavailable')
    rank=dist.get_rank();failed=False
    try:
        if world_size!=2*local_world_size or not 0<=rank<world_size:raise ValueError('invalid topology')
        digest=bytes.fromhex(plan_identity(binding,rank//local_world_size))
    except Exception:
        failed=True;digest=bytes(32)
    backend=dist.get_backend()
    if backend=='gloo':device=torch.device('cpu')
    elif backend=='nccl':device=torch.device('cuda',torch.cuda.current_device())
    else:raise RuntimeError('research backend rejected')
    send=torch.tensor([int(failed),rank,*digest],dtype=torch.int64,device=device)
    received=[torch.empty_like(send) for _ in range(world_size)]
    try:
        dist.all_gather(received,send);rows=[row.cpu().tolist() for row in received]
        if any(row[0] or row[1]!=i for i,row in enumerate(rows)):raise ValueError('rank rejected')
        plans=[tuple(rows[i][2:]) for i in range(0,world_size,local_world_size)]
        if any(tuple(row[2:])!=plans[i//local_world_size] for i,row in enumerate(rows)):
            raise ValueError('node plans differ')
        return tuple(bytes(plan).hex() for plan in plans)
    except Exception:
        raise RuntimeError('research plan identities rejected on WORLD') from None


def coordinate_three_k_plan_ids(binding):
    return _coordinate_plan_ids(binding,world_size=16,local_world_size=8)


def manifest_from_runtime(settings,loader,node_plan_ids,*,steps,model_identity,code_identity,runtime_identity,run_identity,
                          comparison_scope='paired'):
    """Derive declarations from actual loader/config, with external evidence IDs.

    External IDs still require independent provenance verification; hashing
    local fields does not authenticate code, models, data, or anonymize them.
    """
    from tools.flash_next_stage4_three_k_loader import ThreeKNoSaveLoader,source_settings_for_3k_variant
    if (type(loader) is not ThreeKNoSaveLoader or loader._closed or type(node_plan_ids) not in (tuple,list)
            or len(node_plan_ids)!=2 or type(steps) is not int or steps!=loader._max_updates
            or any(type(x) is not str or _HEX.fullmatch(x) is None for x in
                   (model_identity,code_identity,runtime_identity,run_identity,*node_plan_ids))
            or comparison_scope not in ('paired','single_arm') or (comparison_scope=='single_arm' and loader.variant!='B')
            or source_settings_for_3k_variant(settings,loader.variant)!=loader._source_settings):
        raise ValueError('runtime identity rejected')
    p,t=settings.parallel,settings.train
    implicit=os.environ.get('QWEN_FLASH_QSA_DENSE_IMPLICIT','0')
    packed=os.environ.get('QWEN_FLASH_QSA_PACKED_SHORTCUT','0')
    if implicit not in ('0','1') or packed not in ('0','1') or (packed=='1' and (implicit!='1' or loader.variant!='B')):
        raise ValueError('runtime identity rejected')
    source_identity=hashlib.sha256(_canonical(loader._base._fingerprints)).hexdigest()
    return {'scheme':_SCHEME,'variant':loader.variant,'physical_seqlen':loader.physical,
        'micro_batch_size':t.micro_batch_size,'grad_accumulation':loader.grad_accumulation,
        'global_batch_size':t.global_batch_size,'precision':t.precision,'fp8':t.fp8 is not None or t.fp8_param,
        'expert_topk':10,'expert_parallel':p.ep,'world_size':dist.get_world_size(),
        'data_parallel':loader.dp_size,'tensor_parallel':p.tp,'pipeline_parallel':p.pp,'context_parallel':p.cp,
        'expert_tensor_parallel':p.etp,'fsdp_version':p.megatron_fsdp_version,'no_save':True,'resume':False,
        'data_kind':'private_fixed_whole_samples','router_sample_interval':1,'mfu_sample_interval':1,
        'timing_definition':_CLOCK,'source_identity':source_identity,'model_identity':model_identity,
        'code_identity':code_identity,'runtime_identity':runtime_identity,'run_identity':run_identity,
        'node_plan_ids':list(node_plan_ids),'steps':steps,'repeat_first_update':True,
        'qsa_mode':'packed_shortcut' if packed=='1' else 'native_unmodified',
        'qsa_force_sparse':False,'qsa_dense_implicit':implicit=='1',
        'qsa_compress_ratio':4,'qsa_budget_tokens':2048,'qsa_layers':13,'comparison_scope':comparison_scope}
