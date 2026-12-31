"""In-memory 3K/2K repeated-update research loader; not launch admission."""
from collections import Counter
from dataclasses import replace
import inspect
from pathlib import Path
import time
import torch
from tools.flash_next_stage4_fresh_plan import _dims,_validated_source,validate_project_action58_binding
from tools.flash_next_stage4_no_save_replay import _Pending
from tools.flash_next_stage4_three_k_binding import PrivateBinding


def _read_process_bytes():
    rows=dict(line.split(':',1) for line in Path('/proc/self/io').read_text().splitlines() if ':' in line)
    value=int(rows['read_bytes'].strip())
    if value<0:raise ValueError('invalid process I/O counter')
    return value


def _cache_observer(base_loader):
    """Observe fixed provider's cache membership immediately before fetch.

    This is not a direct hit counter: the provider API exposes no hit events.
    Return None when the specific implementation cannot be inspected.
    """
    try:
        closure=inspect.getclosurevars(base_loader.fetch).nonlocals
        cache,lock,data=closure['cache'],closure['cache_lock'],closure['data']
        if type(cache) is not dict or not data.fetch_cache or data.mode!='fixed':return lambda _:None
        def observe(sample):
            key=(sample.candidate.source,sample.candidate.index,sample.candidate.epoch)
            with lock:return key in cache
        return observe
    except Exception:return lambda _:None


def source_settings_for_3k_variant(settings,variant):
    from qwen_sft.config import RunSettings
    if type(settings) is not RunSettings or variant not in ('A_prime','B'):
        raise ValueError('invalid research settings')
    settings.validate()
    physical=2048 if variant=='A_prime' else 3072
    ga=4 if variant=='A_prime' else settings.train.global_batch_size//16
    if (settings.sft.sequence_length!=physical or settings.sft.max_sequence_length!=2048
            or not settings.sft.packing or not settings.sft.fixed_length_padding
            or settings.train.micro_batch_size!=1 or ga not in ((4,) if variant=='A_prime' else (2,4))
            or settings.train.global_batch_size!=16*ga):
        raise ValueError('invalid research geometry')
    source=replace(settings,sft=replace(settings.sft,pack_token_budget=2048),
                   train=replace(settings.train,global_batch_size=64))
    source.validate()
    return source


def audit_binding(binding,node):
    if type(binding) is not PrivateBinding or type(node) is not int or node not in (0,1):
        raise ValueError('private binding rejected')
    _,samples=_validated_source(binding.source_packs,node,1)
    if (type(binding.aprime) is not tuple or type(binding.b) is not tuple
            or len(binding.aprime)!=8 or len(binding.b)!=8):
        raise ValueError('private binding rejected')
    expected=Counter({ident:1 for ident in samples})
    for rank in range(8):
        a,b=binding.aprime[rank],binding.b[rank]
        if (type(a) is not tuple or len(a)!=4 or type(b) is not tuple or len(b)!=2
                or any(type(p) is not tuple or not p for p in a+b)
                or b[0]!=a[0]+a[1] or b[1]!=a[2]+a[3]):
            raise ValueError('private binding rejected')
        for pack in a+b:
            if any(ident not in samples for ident in pack):raise ValueError('private binding rejected')
        for pack in a:
            dims=[_dims(samples[ident]) for ident in pack]
            if sum(x[0] for x in dims)>2048 or sum(x[1] for x in dims)>730:
                raise ValueError('private binding rejected')
        for pack in b:
            dims=[_dims(samples[ident]) for ident in pack]
            if len(pack)>6 or sum(x[0] for x in dims)>3072 or sum(x[1] for x in dims)>1024:
                raise ValueError('private binding rejected')
    for groups in (binding.aprime,binding.b):
        if Counter(x for rank in groups for pack in rank for x in pack)!=expected:
            raise ValueError('private binding rejected')
    return samples


class ThreeKNoSaveLoader:
    """Replay one freshly captured node update, with 1–60 explicit repeats."""
    def __init__(self,binding,*,variant,base_loader,runtime,source_settings,precompute_mrope,max_updates,accumulation=None):
        from qwen_sft.data.schedule import EpisodeSharder
        validate_project_action58_binding(base_loader,runtime,source_settings)
        rank=base_loader.dp_rank
        if (type(rank) is not int or not 0<=rank<16 or variant not in ('A_prime','B')
                or type(precompute_mrope) is not bool or precompute_mrope is not source_settings.data.precompute_mrope
                or type(max_updates) is not int or not 1<=max_updates<=60
                or base_loader._started or base_loader._closed or base_loader.pending):
            raise ValueError('private replay configuration rejected')
        ga = (4 if variant=='A_prime' else 2) if accumulation is None else accumulation
        if type(ga) is not int or ga not in ((4,) if variant=='A_prime' else (2,4)):
            raise ValueError('private replay accumulation rejected')
        samples=audit_binding(binding,rank//8)
        self.dp_rank,self.dp_size,self.variant=rank,16,variant
        self.physical,self.grad_accumulation=(2048 if variant=='A_prime' else 3072),ga
        self._repetitions=10;self._max_updates=max_updates
        self._binding,self._samples,self._base=binding,samples,base_loader
        self._source_settings=source_settings
        self._cache_observe=_cache_observer(base_loader)
        self._precompute_mrope=precompute_mrope
        self._sharders={key:EpisodeSharder(sharder.blocks,seed=base_loader.schedule.seed,
            total_streams=16*base_loader._workers[key]) for key,sharder in base_loader._sharders.items()}
        self._iteration,self._pending,self._closed=0,[],False
        self._staging=None;self._staging_done=None
        # GA4 B repeats the exact two original 3K packs within each update.
        # This is a throughput experiment with duplicated observations, not an
        # update over twice as many independent examples.
        self._expected_fetches=sum(len(p) for p in binding.aprime[rank%8]) * (ga//2 if variant=='B' else 1)

    @property
    def pending(self):return tuple(self._pending)
    @property
    def iteration(self):return self._iteration
    def start_iteration(self):
        if self._closed or self._iteration or self._pending:raise RuntimeError('private replay already started')
        return 0
    def __iter__(self):return self
    def __next__(self):
        from qwen_sft.data.action58 import _batch_trace
        from tools.flash_next_stage4_real_data_audit import check_occurrence,check_pack
        if self._closed:raise RuntimeError('private replay closed')
        if self._iteration>=self._max_updates:raise StopIteration
        if len(self._pending)>=self.grad_accumulation:raise RuntimeError('private replay awaits commit')
        try:
            if not self._pending:
                staging_started=time.monotonic_ns()
                self._staging={'iteration':self._iteration+1,'fetch_calls':0,'cache_present_before_fetch':0,
                    'cache_absent_before_fetch':0,'cache_unknown_before_fetch':0,'fetch_verify_ns':0,
                    'tensor_hash_ns':0,'collate_verify_ns':0,'read_start':_read_process_bytes(),
                    'staging_started_ns':staging_started}
                self._staging_done=None
            packs=(self._binding.aprime if self.variant=='A_prime' else self._binding.b)[self.dp_rank%8]
            ids=packs[len(self._pending)%len(packs)]
            batches=[]
            for key in ids:
                sample=self._samples[key]
                membership=self._cache_observe(sample)
                field=('cache_present_before_fetch' if membership is True else
                       'cache_absent_before_fetch' if membership is False else 'cache_unknown_before_fetch')
                self._staging[field]+=1
                started=time.monotonic_ns()
                item=check_occurrence({'origin_rank':key[0],'sample':sample.to_record()},self._base,self._sharders)
                self._staging['fetch_verify_ns']+=time.monotonic_ns()-started
                started=time.monotonic_ns()
                actual=_batch_trace(item.batch)
                if any(actual[k]!=sample.trace.get(k) for k in actual):raise ValueError('source tensor differs')
                self._staging['tensor_hash_ns']+=time.monotonic_ns()-started
                self._staging['fetch_calls']+=1
                batches.append(item.batch)
            started=time.monotonic_ns()
            batch=check_pack(batches,self.physical,precompute_mrope=self._precompute_mrope)
            self._staging['collate_verify_ns']+=time.monotonic_ns()-started
            if not isinstance(batch.input_ids,torch.Tensor) or batch.input_ids.shape!=(1,self.physical):
                raise ValueError('invalid physical shape')
            slot=self._iteration*self.grad_accumulation+len(self._pending)
            # Geometry only: no occurrence IDs, token values, labels, pixels or
            # hashes. This node-local private trace is needed by mfu_trace to
            # reconstruct actual packing, vision and useful QSA work.
            samples=[{'sequence_length':int(part.lengths.physical),
                      'vision_tokens':int(part.lengths.image),
                      'grid':part.image_grid_thw.tolist()} for part in batches]
            self._pending.append(_Pending(self.dp_rank,slot,{'sequence_length':batch.lengths.physical,
                'physical_sequence_length':self.physical,'supervised_tokens':int(batch.loss_mask.sum().item()),
                'samples':samples,'segment_lengths':list(batch.segment_lengths),
                'grid':batch.image_grid_thw.tolist(),'vision_tokens':int(batch.lengths.image)}))
            if len(self._pending)==self.grad_accumulation:
                end=_read_process_bytes();start=self._staging.pop('read_start')
                if end<start or self._staging['fetch_calls']!=self._expected_fetches:
                    raise ValueError('staging telemetry differs')
                self._staging['process_read_bytes_delta']=end-start
                self._staging['staging_total_ns']=time.monotonic_ns()-self._staging.pop('staging_started_ns')
                self._staging['physical_sequence_length']=self.physical
                self._staging['microbatches']=self.grad_accumulation
                self._staging_done=dict(self._staging)
            return batch
        except Exception:
            self.abort()
            raise RuntimeError('private replay fetch or collation failed') from None
    def staging_metrics(self):
        if (self._staging_done is None or self._staging_done['iteration']!=self._iteration+1
                or len(self._pending)!=self.grad_accumulation):
            raise ValueError('staging telemetry incomplete')
        return dict(self._staging_done)
    def _commit_local(self):
        if self._closed or len(self._pending)!=self.grad_accumulation:raise RuntimeError('private replay incomplete')
        self._pending.clear();self._staging=self._staging_done=None;self._iteration+=1
    def abort(self):
        if not self._closed:
            self._closed=True;self._binding=self._samples=None;self._staging=self._staging_done=None
            self._pending.clear();self._base.abort()
    close=abort
    def _reject(self,*args,**kwargs):raise RuntimeError('private replay cannot be saved or serialized')
    commit_update=save_state=restore_state=state_dict=load_state_dict=_reject
    __getstate__=__reduce__=_reject
