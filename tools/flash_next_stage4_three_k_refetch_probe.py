"""Bounded real-data CPU research audit; emits only fixed safe status events."""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import hashlib
import json
import os
from pathlib import Path
import stat
import time
from unittest.mock import patch

_CERT_VALID=False
PROOF=Path('/tmp/flash-ga3-three-k-proof-uifml0e9/certificate.json')
PROOF_SHA='5e41d932d0371b22cd8b33f45c3ace4beab6b9d6f3cb04fb6104aa28ba7d424d'
CHECKS=('source_identity','binding','tokens_labels_mask','pixel_grid','mrope','loss_counts','no_truncation','rank_order')


def _send(fd,event):
    os.write(fd,(json.dumps({**event,'stamp_ns':time.monotonic_ns()},sort_keys=True)+'\n').encode())


def load_proof(certificate):
    from tools.flash_next_stage4_three_k_certificate_verify import verify
    directory=PROOF.parent
    if (directory.parent!=Path('/tmp') or directory.is_symlink() or PROOF.is_symlink()
            or directory.stat().st_uid!=os.geteuid() or PROOF.stat().st_uid!=os.geteuid()
            or stat.S_IMODE(directory.stat().st_mode)!=0o700 or stat.S_IMODE(PROOF.stat().st_mode)!=0o600
            or not stat.S_ISREG(PROOF.stat().st_mode) or PROOF.stat().st_size>1<<20):
        raise ValueError('proof rejected')
    raw=PROOF.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=PROOF_SHA: raise ValueError('proof rejected')
    proof=json.loads(raw)
    if not verify(proof,certificate.types)['verified']: raise ValueError('proof rejected')
    return proof


def run_audit(base,runtime,settings,certificate,proof,progress):
    from tools.flash_next_stage4_certificate_match import capture_node_for_match
    from tools.flash_next_stage4_three_k_binding import bind_occurrences
    captures,_=capture_node_for_match(base,runtime=runtime,settings=settings,on_progress=progress,
        max_prepare_seconds=1200,max_capture_seconds=180,max_rss_bytes=8<<30)
    progress('match_started',None,None,None)
    bound=bind_occurrences(captures,certificate,proof)
    progress('match_done',None,None,None)
    progress('audit_started',None,None,None)
    audit_bound(base,bound,node=0)
    _send(progress.fd,{'event':'audit_done','checks':{name:True for name in CHECKS}})


def audit_bound(base,bound,*,node):
    from qwen_sft.data.schedule import EpisodeSharder
    from tools.flash_next_stage4_fresh_plan import _validated_source
    from tools.flash_next_stage4_real_data_audit import check_occurrence,check_pack,check_source_pack
    from tools.flash_next_stage4_three_k_count_contract import _vector,audit_count_vectors

    source,samples=_validated_source(bound.source_packs,node,1)
    sharders={source_id:EpisodeSharder(sharder.blocks,seed=base.schedule.seed,
                    total_streams=16*base._workers[source_id]) for source_id,sharder in base._sharders.items()}
    fetched={}
    for ident,sample in sorted(samples.items()):
        fetched[ident]=check_occurrence({'origin_rank':ident[0],'sample':sample.to_record()},base,sharders)
    source_totals=[];a_totals=[];b_totals=[]
    def collate_rank(groups,physical):
        vectors=[]
        for group in groups:
            batches=[fetched[key].batch for key in group]
            vectors.append(_vector((check_pack(batches,physical,precompute_mrope=True),)))
        return tuple(map(sum,zip(*vectors,strict=True)))
    for target_rank,rank in enumerate(range(8*node,8*node+8)):
        source_groups=[]
        for slot in range(4):
            pack=source[(rank,slot)]
            ids=tuple((rank,slot,i) for i in range(len(pack.samples)))
            check_source_pack(pack.to_record(),[fetched[ident] for ident in ids],base)
            source_groups.append(ids)
        source_totals.append(collate_rank(source_groups,2048))
        a_totals.append(collate_rank(bound.aprime[target_rank],2048))
        b_totals.append(collate_rank(bound.b[target_rank],3072))
    audit_count_vectors(source_totals,a_totals,b_totals)


def _run(fd):
    global _CERT_VALID
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='': raise ValueError('CPU only')
    import torch
    from qwen_sft.config import load_run_settings
    from qwen_sft.data import action58,windows
    from qwen_sft.data.action58 import LoaderRuntime,build_action58_loader
    from tools.flash_next_stage4_real_data_audit import _readonly_metadata
    from tools.flash_next_stage4_certificate_match import load_private_certificate
    certificate=load_private_certificate();proof=load_proof(certificate);_CERT_VALID=True
    torch.set_num_threads(1)
    settings=load_run_settings('configs/run/flash_next_16gpu_2k_frozen_engram_bucketed_ga4_diagnostic.toml')
    runtime=LoaderRuntime()
    try:
        with ExitStack() as stack:
            stack.enter_context(patch.object(action58.dist,'is_initialized',return_value=True))
            stack.enter_context(patch.object(action58.dist,'get_rank',return_value=0))
            stack.enter_context(patch.object(action58.dist,'get_world_size',return_value=16))
            stack.enter_context(patch.object(action58.dist,'all_gather_object',
                side_effect=lambda out,value,group=None:out.__setitem__(slice(None),[value]*16)))
            stack.enter_context(patch.object(windows,'load_episode_metadata',side_effect=_readonly_metadata))
            base=build_action58_loader(settings,runtime)
            def progress(event,rank,elapsed_ns,peak_rss):
                payload={'event':event}
                if rank is not None:payload['source_rank']=rank
                if elapsed_ns is not None:payload['elapsed_ns']=elapsed_ns
                if peak_rss is not None:payload['peak_process_rss_bytes']=peak_rss
                _send(fd,payload)
            progress.fd=fd
            run_audit(base,runtime,settings,certificate,proof,progress)
            return {'match':'matched','independent_certificate_valid':True}
    finally:
        runtime.close()


def main():
    fd=int(os.environ['FRESH_MATCH_RESULT_FD']);_send(fd,{'event':'startup'})
    try:
        with open(os.devnull,'w') as quiet,redirect_stdout(quiet),redirect_stderr(quiet): result=_run(fd)
    except BaseException:
        result={'match':'unknown','independent_certificate_valid':_CERT_VALID}
    _send(fd,{'event':'result','result':result});os.close(fd)
    return 0 if result['match']=='matched' else 1

if __name__=='__main__':raise SystemExit(main())
