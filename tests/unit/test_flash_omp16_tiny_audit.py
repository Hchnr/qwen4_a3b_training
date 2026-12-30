import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('omp16_audit',ROOT/'tools/flash_omp16_tiny_guard/audit_result.py')
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)


class AuditTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir='/tmp');self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        source={'manifest_sha256':audit.EXPECTED_MANIFEST,'entries':285}
        runtime={'model_config_sha256':'889658f2508e8c61d409b02e70e0d78d8d4452ec65aaafbe129805d213d2e74b',
                 'megatron_revision':'5c5da125f91bad5503894347972bfd876f38e60d'}
        self.write('source-preflight.json',{'source':source,'runtime':runtime})
        self.write('source-postflight.json',{'source':source,'runtime':runtime})
        self.guard={'rank_exit_codes':[0,0],'incidents':[],
                    'rescue':{'tree_empty_echild':True,'observer_alive_before_stop':True,
                              'errors':[],'rescued':[],'timed_out':False}}
        self.write('guard-result.json',self.guard)
        self.report={'world':2,'omp_threads_compared':[8,16],
                     'actual_thread_events':[[8,8],[16,16]]*3,
                     'candidate_bucket_bytes':8*1024*1024,'adamw_group_modes':[{'fused':True}],
                     'steps':[{'step':n,'all_gradients_weights_master_m_v_step_match':True,
                               'gradient_shards':2,'compared_shards':2,'loss':1.0,'grad_norm':2.0,
                               'frozen_sha256':'a'*64} for n in range(1,4)]}
        self.write_report(0,self.report);self.write_report(1,self.report)

    def write(self,name,value):
        (self.root/name).write_text(json.dumps(value))

    def write_report(self,rank,report):
        self.write(f'omp-mfsdp2-rank-{rank}.json',{'rank':rank,**report})

    def test_valid(self):
        self.assertEqual(audit.audit(self.root)['status'],'PASS')

    def test_actual_threads_must_match(self):
        report=copy.deepcopy(self.report);report['actual_thread_events'][2]=[8,2]
        self.write_report(1,report)
        self.assertEqual(audit.audit(self.root)['status'],'INCOMPLETE_OR_FAILED')

    def test_mismatch_and_missing_rank_fail(self):
        report=copy.deepcopy(self.report);report['steps'][1]['all_gradients_weights_master_m_v_step_match']=False
        self.write_report(0,report)
        self.assertEqual(audit.audit(self.root)['status'],'INCOMPLETE_OR_FAILED')
        (self.root/'omp-mfsdp2-rank-1.json').unlink()
        self.assertEqual(audit.audit(self.root)['status'],'INCOMPLETE_OR_FAILED')

    def test_incomplete_cleanup_rejected(self):
        self.guard['rescue']['timed_out']=True;self.write('guard-result.json',self.guard)
        self.assertEqual(audit.audit(self.root)['status'],'INCOMPLETE_OR_FAILED')

    def test_fused_mode_and_finite_values_required(self):
        report=copy.deepcopy(self.report);report['adamw_group_modes']=[{'fused':None}]
        self.write_report(0,report)
        self.assertEqual(audit.audit(self.root)['status'],'INCOMPLETE_OR_FAILED')
        report=copy.deepcopy(self.report);report['steps'][1]['loss']=float('nan')
        self.write_report(0,report)
        self.assertEqual(audit.audit(self.root)['status'],'INCOMPLETE_OR_FAILED')


if __name__=='__main__':unittest.main()
