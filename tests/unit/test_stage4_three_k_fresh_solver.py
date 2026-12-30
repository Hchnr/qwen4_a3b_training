from dataclasses import replace
import unittest
import subprocess
import scipy
from unittest.mock import patch
from test_stage4_three_k_binding import fixture
from tools.flash_next_stage4_three_k_fresh_solver import source_types,solve_private_geometry,make_fresh_binding
from tools.flash_next_stage4_certificate_match import capture_node_for_match
from qwen_sft.data.loader import TransactionalLoader
from qwen_sft.data.schedule import SourceSchedule


def node1_data():
    captures,_,_=fixture();out=[]
    for capture in captures:
        rank=capture.rank+8
        packs=tuple(replace(pack,rank=rank,samples=tuple(replace(sample,rank=rank) for sample in pack.samples))
                    for pack in capture.records)
        out.append(replace(capture,rank=rank,records=packs))
    return tuple(out)

class FreshSolverTest(unittest.TestCase):
    @unittest.skipUnless(scipy.__version__=='1.16.3','requires pinned worker SciPy 1.16.3')
    def test_real_child_synthetic_geometry_and_binding(self):
        captures=node1_data();types=source_types(captures,1)
        self.assertEqual(types,((400,100,64),))
        proof=solve_private_geometry(types)
        self.assertEqual(proof['vision_cap'],1024)
        binding=make_fresh_binding(captures,node=1)
        self.assertEqual(len({x for rank in binding.b for pack in rank for x in pack}),64)
    def test_wrong_ranks_missing_and_untrusted_output_rejected(self):
        captures=node1_data()
        with self.assertRaises(ValueError):source_types(captures,0)
        with self.assertRaises(ValueError):source_types(captures[:-1],1)
        with patch('tools.flash_next_stage4_three_k_fresh_solver.verify',side_effect=ValueError('private')):
            with self.assertRaisesRegex(RuntimeError,'solver unknown'):
                solve_private_geometry(((400,100,64),))
        with self.assertRaises(ValueError):solve_private_geometry(((400,100,64),),timeout=0)
    def test_child_timeout_is_killed_and_unknown(self):
        class FakeChild:
            returncode=None
            killed=False
            def communicate(self,*args,**kwargs):
                if not self.killed:raise subprocess.TimeoutExpired('private',1)
                return b'',b''
            def kill(self):self.killed=True
            def poll(self):return 1 if self.killed else None
        child=FakeChild()
        with patch('tools.flash_next_stage4_three_k_fresh_solver.subprocess.Popen',return_value=child):
            with self.assertRaisesRegex(RuntimeError,'solver unknown'):
                solve_private_geometry(((400,100,64),),timeout=1)
        self.assertTrue(child.killed)
    def test_capture_offset_visits_only_node1_ranks(self):
        captures=node1_data()
        schedule=SourceSchedule([1],seed=0,mode='fixed',fixed_sources=[0])
        fingerprints={key:'synthetic' for key in ('run','manifest','source_specs','episode_metadata','megatron','hf')}
        base=TransactionalLoader(schedule,{0:[(i,1) for i in range(32)]},lambda _:None,
            dp_rank=0,dp_size=16,grad_accumulation=4,fingerprints=fingerprints,
            logical_workers=[1],pack_token_budget=2048,collate=lambda _:None)
        seen=[]
        def fake_capture(peer,*,precompute_mrope):
            seen.append(peer.dp_rank)
            return captures[peer.dp_rank-8]
        with patch('tools.flash_next_stage4_certificate_match.validate_project_action58_binding'), \
             patch('tools.flash_next_stage4_certificate_match.capture_fresh_action58_update',side_effect=fake_capture):
            from types import SimpleNamespace
            result,_=capture_node_for_match(base,runtime=None,settings=SimpleNamespace(data=SimpleNamespace(precompute_mrope=False)),
                on_progress=lambda *args:None,rank_offset=8)
        self.assertEqual(seen,list(range(8,16)))
        self.assertEqual(tuple(c.rank for c in result),tuple(range(8,16)))
        base.abort()

    def test_incremental_capture_ignores_old_high_water_but_checks_growth(self):
        captures=node1_data()
        schedule=SourceSchedule([1],seed=0,mode='fixed',fixed_sources=[0])
        fingerprints={key:'synthetic' for key in ('run','manifest','source_specs','episode_metadata','megatron','hf')}
        base=TransactionalLoader(schedule,{0:[(i,1) for i in range(32)]},lambda _:None,
            dp_rank=0,dp_size=16,grad_accumulation=4,fingerprints=fingerprints,
            logical_workers=[1],pack_token_budget=2048,collate=lambda _:None)
        from types import SimpleNamespace
        settings=SimpleNamespace(data=SimpleNamespace(precompute_mrope=False))
        module='tools.flash_next_stage4_certificate_match.'
        with patch(module+'validate_project_action58_binding'), \
             patch(module+'capture_fresh_action58_update',side_effect=lambda peer,**_:captures[peer.dp_rank-8]), \
             patch(module+'_process_peak_rss_bytes',return_value=12<<30), \
             patch(module+'_IncrementalRssGuard') as guard:
            guard.return_value.value.return_value=2<<30
            result,metrics=capture_node_for_match(base,runtime=None,settings=settings,on_progress=lambda *x:None,
                rank_offset=8,rss_mode='incremental')
            self.assertEqual(len(result),8)
            self.assertTrue(all(n==2<<30 for n in metrics.peak_process_rss_bytes))
            guard.return_value.close.assert_called_once()
            with self.assertRaises(RuntimeError):
                capture_node_for_match(base,runtime=None,settings=settings,on_progress=lambda *x:None,rank_offset=8)
            guard.return_value.value.return_value=9<<30
            with self.assertRaises(RuntimeError):
                capture_node_for_match(base,runtime=None,settings=settings,on_progress=lambda *x:None,
                    rank_offset=8,rss_mode='incremental')
        base.abort()

if __name__=='__main__':unittest.main()
