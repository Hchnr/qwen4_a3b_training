import copy
from dataclasses import replace
from datetime import timedelta
import os
import pickle
import tempfile
import unittest
import torch.distributed as dist
import torch.multiprocessing as mp
from test_stage4_three_k_binding import fixture
from tools.flash_next_stage4_three_k_binding import bind_occurrences,bind_fresh_occurrences
from tools.flash_next_stage4_three_k_launch_binding import _CLOCK,_SCHEME,_local,_coordinate,_coordinate_plan_ids,plan_identity,SameDataLedger,ThreeKResearchBinding


def bindings():
    captures,cert,proof=fixture();first=bind_occurrences(captures,cert,proof);other=[]
    for capture in captures:
        rank=capture.rank+8
        packs=tuple(replace(pack,rank=rank,samples=tuple(replace(s,rank=rank) for s in pack.samples)) for pack in capture.records)
        other.append(replace(capture,rank=rank,records=packs))
    second=bind_fresh_occurrences(tuple(other),node=1,proof=proof,expected_types=cert.types)
    return first,second


def manifest(variant,plans):
    physical,ga=(2048,4) if variant=='A_prime' else (3072,2)
    return {'scheme':_SCHEME,'variant':variant,'physical_seqlen':physical,'micro_batch_size':1,
        'grad_accumulation':ga,'global_batch_size':16*ga,'precision':'bf16','fp8':False,'expert_topk':10,
        'expert_parallel':8,'world_size':16,'data_parallel':16,'tensor_parallel':1,'pipeline_parallel':1,
        'context_parallel':1,'expert_tensor_parallel':1,'fsdp_version':2,'no_save':True,'resume':False,
        'data_kind':'private_fixed_whole_samples','router_sample_interval':1,'mfu_sample_interval':1,
        'timing_definition':_CLOCK,'source_identity':'1'*64,'model_identity':'2'*64,'code_identity':'3'*64,
        'runtime_identity':'4'*64,'run_identity':('5' if variant=='A_prime' else '6')*64,
        'node_plan_ids':plans,'steps':60,'repeat_first_update':True,
        'qsa_mode':'native_unmodified','qsa_force_sparse':False,'qsa_dense_implicit':False,
        'qsa_compress_ratio':4,'qsa_budget_tokens':2048,'qsa_layers':13,'comparison_scope':'paired'}


def gloo_worker(rank,path):
    dist.init_process_group('gloo',init_method='file://'+path,rank=rank,world_size=2,timeout=timedelta(seconds=20))
    try:
        bs=bindings();ids=[plan_identity(bs[i],i) for i in range(2)]
        assert _coordinate_plan_ids(bs[rank],world_size=2,local_world_size=1)==tuple(ids)
        malformed=replace(bs[rank],b=(tuple(reversed(bs[rank].b[0])),*bs[rank].b[1:])) if rank==1 else bs[rank]
        try:_coordinate_plan_ids(malformed,world_size=2,local_world_size=1)
        except RuntimeError:pass
        else:raise AssertionError('invalid node plan must reject all ranks')
        results=[]
        for variant in ('A_prime','B'):
            m=manifest(variant,ids)
            r=_coordinate(m,copy.deepcopy(m),lambda *_:True,bs[rank],local_rank=0,
                          node_identity=('a' if rank==0 else 'b')*64,world_size=2,local_world_size=1)
            results.append(r)
        assert results[0].comparison_fingerprint==results[1].comparison_fingerprint
        assert results[0].arm_fingerprint!=results[1].arm_fingerprint
        m=manifest('B',ids);observed=copy.deepcopy(m)
        if rank==1:observed['no_save']=False
        try:_coordinate(m,observed,lambda *_:True,bs[rank],local_rank=0,
                        node_identity=('a' if rank==0 else 'b')*64,world_size=2,local_world_size=1)
        except RuntimeError:pass
        else:raise AssertionError('rank error must reject on both ranks')
    finally:dist.destroy_process_group()


class LaunchTest(unittest.TestCase):
    def test_ga4_identity_is_bound_and_cannot_claim_paired(self):
        first,second=bindings();ids=[plan_identity(first,0),plan_identity(second,1)]
        m=manifest('B',ids);m.update(grad_accumulation=4,global_batch_size=64,comparison_scope='single_arm')
        a,*_=_local(m,copy.deepcopy(m),lambda *_:True,first,0,0,'a'*64,16,8)
        baseline=manifest('B',ids);baseline['comparison_scope']='single_arm'
        b,*_=_local(baseline,copy.deepcopy(baseline),lambda *_:True,first,0,0,'a'*64,16,8)
        self.assertNotEqual(a,b)
        m['comparison_scope']='paired'
        with self.assertRaises(ValueError):_local(m,copy.deepcopy(m),lambda *_:True,first,0,0,'a'*64,16,8)
        m.update(comparison_scope='single_arm',global_batch_size=32)
        with self.assertRaises(ValueError):_local(m,copy.deepcopy(m),lambda *_:True,first,0,0,'a'*64,16,8)
    def test_single_arm_does_not_forge_paired_reference(self):
        ledger=SameDataLedger(single_arm=True)
        b=ThreeKResearchBinding(0,'a'*64,'b'*64,'B',3072,60,'c'*64,comparison_scope='single_arm')
        self.assertTrue(ledger.accepts(b))
        self.assertFalse(ledger.accepts(replace(b,comparison_scope='paired')))
        ledger._complete(b)
        self.assertFalse(ledger.accepts(b))
    def test_ledger_requires_completed_matching_reference(self):
        ledger=SameDataLedger()
        a=ThreeKResearchBinding(0,'a'*64,'b'*64,'A_prime',2048,60,'c'*64)
        b=ThreeKResearchBinding(0,'d'*64,'b'*64,'B',3072,60,'c'*64)
        self.assertFalse(ledger.accepts(b))
        ledger._complete(a)
        self.assertTrue(ledger.accepts(b))
        self.assertFalse(ledger.accepts(replace(b,comparison_fingerprint='f'*64)))
        self.assertFalse(ledger.accepts(replace(b,steps=59)))
        ledger._complete(b)
        self.assertFalse(ledger.accepts(b))
        with self.assertRaises(RuntimeError):pickle.dumps(ledger)
    def test_pipe_receipt_stays_private_and_requires_completed_reference(self):
        a=ThreeKResearchBinding(0,'a'*64,'b'*64,'A_prime',2048,60,'c'*64)
        b=ThreeKResearchBinding(0,'d'*64,'b'*64,'B',3072,60,'c'*64)
        read_fd,write_fd=os.pipe()
        try:
            ledger=SameDataLedger()
            with self.assertRaises(ValueError):ledger.write_reference(write_fd)
            ledger._complete(a);ledger.write_reference(write_fd)
            resumed=SameDataLedger.read_reference(read_fd,timeout=1)
            self.assertTrue(resumed.accepts(b))
            self.assertFalse(resumed.accepts(replace(b,rank=1)))
        finally:os.close(read_fd);os.close(write_fd)
        with tempfile.TemporaryFile() as f:
            with self.assertRaises(ValueError):ledger.write_reference(f.fileno())
        read_fd,write_fd=os.pipe()
        try:
            os.close(write_fd)
            with self.assertRaises(ValueError):SameDataLedger.read_reference(read_fd,timeout=1)
        finally:os.close(read_fd)
    def test_local_recipe_and_plan_identity(self):
        bs=bindings();ids=[plan_identity(bs[i],i) for i in range(2)]
        a=manifest('A_prime',ids);b=manifest('B',ids)
        a_result=_local(a,copy.deepcopy(a),lambda *_:True,bs[0],0,0,'a'*64,16,8)
        b_result=_local(b,copy.deepcopy(b),lambda *_:True,bs[0],0,0,'a'*64,16,8)
        self.assertEqual(a_result[1],b_result[1])
        for key,value in [('physical_seqlen',2048),('grad_accumulation',3),('repeat_first_update',False),('steps',61),('fp8',True),('qsa_mode','shortcut'),('qsa_force_sparse',True),('qsa_dense_implicit',True),('comparison_scope','unknown')]:
            bad=copy.deepcopy(b);bad[key]=value
            with self.assertRaises(ValueError):_local(bad,copy.deepcopy(bad),lambda *_:True,bs[0],0,0,'a'*64,16,8)
        wrong=copy.deepcopy(b);wrong['node_plan_ids'][0]='0'*64
        with self.assertRaises(ValueError):_local(wrong,copy.deepcopy(wrong),lambda *_:True,bs[0],0,0,'a'*64,16,8)
        with self.assertRaises(ValueError):_local(b,copy.deepcopy(b),lambda *_:False,bs[0],0,0,'a'*64,16,8)
    def test_two_rank_gloo_rejects_one_peer_and_matches_arms(self):
        with tempfile.TemporaryDirectory() as d:
            mp.start_processes(gloo_worker,args=(os.path.join(d,'init'),),nprocs=2,join=True,start_method='spawn')

if __name__=='__main__':unittest.main()
