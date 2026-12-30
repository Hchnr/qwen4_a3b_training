"""Node1 entry orchestration using synthetic captures and no real provider."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from test_stage4_three_k_fresh_solver import node1_data
from tools import flash_next_stage4_three_k_node1_probe as probe


class Node1EntryTest(unittest.TestCase):
    def test_source_offset_and_fail_closed_solver(self):
        captures=node1_data();base=object()
        for fail in (False,True):
            sent=[]; called=[]; runtime=SimpleNamespace(close=lambda:called.append('close'))
            def capture(*args,**kwargs):
                self.assertEqual(kwargs['rank_offset'],8)
                for rank in range(8,16):
                    kwargs['on_progress']('source_started',rank,None,None)
                    kwargs['on_progress']('source_done',rank,1,1)
                return captures,None
            def bind(*args,**kwargs):
                self.assertEqual(kwargs['node'],1)
                if fail:raise RuntimeError('private failure')
                return 'synthetic binding'
            with patch.dict('os.environ',{'CUDA_VISIBLE_DEVICES':''}), \
                 patch.object(probe,'_send',side_effect=lambda fd,event:sent.append(event)), \
                 patch.object(probe,'audit_bound',side_effect=lambda b,binding,node:called.append(('audit',node))), \
                 patch('qwen_sft.config.load_run_settings',return_value=object()), \
                 patch('qwen_sft.data.action58.LoaderRuntime',return_value=runtime), \
                 patch('qwen_sft.data.action58.build_action58_loader',return_value=base), \
                 patch('tools.flash_next_stage4_certificate_match.capture_node_for_match',side_effect=capture), \
                 patch('tools.flash_next_stage4_three_k_fresh_solver.make_fresh_binding',side_effect=bind):
                probe._CERT_VALID=False
                if fail:
                    with self.assertRaises(RuntimeError):probe._run(1)
                    self.assertFalse(probe._CERT_VALID)
                    self.assertNotIn(('audit',1),called)
                    self.assertNotIn('audit_done',[x['event'] for x in sent])
                else:
                    self.assertEqual(probe._run(1)['match'],'matched')
                    self.assertTrue(probe._CERT_VALID)
                    self.assertIn(('audit',1),called)
                    self.assertEqual([x['source_rank'] for x in sent if x['event']=='source_started'],list(range(8)))
                    self.assertIn('audit_done',[x['event'] for x in sent])
                self.assertIn('close',called)
                probe._CERT_VALID=False

if __name__=='__main__':unittest.main()
