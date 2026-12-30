import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('ga8_audit',ROOT/'tools/flash_ga8_tiny_guard/audit_result.py')
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)


class AuditTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir='/tmp');self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        source={'manifest_sha256':audit.EXPECTED_MANIFEST,'entries':266}
        runtime={'model_config_sha256':'889658f2508e8c61d409b02e70e0d78d8d4452ec65aaafbe129805d213d2e74b',
                 'megatron_revision':'5c5da125f91bad5503894347972bfd876f38e60d'}
        self.write('source-preflight.json',{'source':source,'runtime':runtime})
        self.write('source-postflight.json',{'source':source,'runtime':runtime})
        self.guard={'rank_exit_codes':[0,0],'incidents':[],
                    'rescue':{'tree_empty_echild':True,'observer_alive_before_stop':True,
                              'errors':[],'rescued':[],'timed_out':False}}
        self.write('guard-result.json',self.guard)
        gradient={'relative_l2':0.0,'max_abs':0.0,'ref_max':1.0,'diff_sq':0.0,'ref_sq':1.0}
        self.report={'world':2,'ga':8,'finite':True,'candidate_optimizer_success':True,
                     'reference_optimizer_success':True,'frozen_before':'a'*64,'frozen_after':'a'*64,
                     'limits':{'gradient_relative_l2':0.05,
                               'gradient_max_absolute':'max(1e-7, 0.05*ref_max)',
                               'master_max_absolute':0.0021},
                     'global_counts':[1264]+[1]*14,'coverage_groups':list(audit.REQUIRED),
                     'coverage':[[1,1] for _ in audit.REQUIRED],
                     'qsa_indexer_nonzero_across_ranks':[1]*13,
                     'gradients':{k:copy.deepcopy(gradient) for k in audit.REQUIRED},
                     'updates':{k:{'master_max_abs':0.0} for k in audit.REQUIRED}}
        self.write_report(0,self.report);self.write_report(1,self.report)

    def write(self,name,value):
        (self.root/name).write_text(json.dumps(value))

    def write_report(self,rank,report):
        self.write(f'ga8-rank{rank}.json',{'rank':rank,**report})

    def test_valid_complete_run(self):
        self.assertEqual(audit.audit(self.root)['status'],'PASS')

    def test_gradient_failure_is_not_accepted(self):
        report=copy.deepcopy(self.report)
        report['gradients']['experts'].update(relative_l2=.051,diff_sq=.051**2)
        self.write_report(0,report)
        self.assertEqual(audit.audit(self.root)['status'],'INCOMPLETE_OR_FAILED')

    def test_incomplete_cleanup_is_not_accepted(self):
        self.guard['rescue']['timed_out']=True;self.write('guard-result.json',self.guard)
        self.assertEqual(audit.audit(self.root)['status'],'INCOMPLETE_OR_FAILED')

    def test_missing_rank_report_is_not_accepted(self):
        (self.root/'ga8-rank1.json').unlink()
        self.assertEqual(audit.audit(self.root)['status'],'INCOMPLETE_OR_FAILED')

    def test_missing_group_and_invalid_counts_are_not_accepted(self):
        report=copy.deepcopy(self.report);del report['gradients']['experts']
        self.write_report(0,report);self.write_report(1,report)
        self.assertEqual(audit.audit(self.root)['status'],'INCOMPLETE_OR_FAILED')
        report=copy.deepcopy(self.report);report['global_counts'][0]=1263
        self.write_report(0,report);self.write_report(1,report)
        self.assertEqual(audit.audit(self.root)['status'],'INCOMPLETE_OR_FAILED')


if __name__=='__main__':unittest.main()
