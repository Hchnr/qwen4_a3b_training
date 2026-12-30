"""Forensic GPU snapshots persist even when the observer must abort."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tools/flash_omp16_tiny_guard'))
spec=importlib.util.spec_from_file_location('forensic_omp16_guard',ROOT/'tools/flash_omp16_tiny_guard/dual_guard.py')
guard=importlib.util.module_from_spec(spec);spec.loader.exec_module(guard)

GPU_ROWS='0, GPU-zero, 0, 0\n1, GPU-one, 0, 0\n2, GPU-two, 99, 25\n'


class SnapshotTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir='/tmp');self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/'gpu.jsonl'

    def sample(self,apps,**kwargs):
        with patch.object(guard,'bounded_query',side_effect=[GPU_ROWS,apps]):
            return guard.gpu_snapshot((0,1),record_path=self.path,rank_pids=(os.getpid(),),**kwargs)

    def last(self):
        return json.loads(self.path.read_text().splitlines()[-1])

    def test_idle_targets_record_every_gpu_and_other_app(self):
        event=self.sample('987654, GPU-two, 99\n',require_idle=True,phase='preflight')
        self.assertEqual(len(event['gpu_inventory']),3)
        self.assertEqual(event['compute_apps'][0]['nvml_pid'],987654)
        self.assertEqual(event['pid_mapping'],'UNPROVEN')
        self.assertEqual(event['local_ranks'][0]['pid'],os.getpid())
        self.assertTrue(event['local_ranks'][0]['visible'])
        self.assertGreater(event['local_ranks'][0]['starttime'],0)
        self.assertEqual(event,self.last())

    def test_overlapping_processes_recorded_before_abort(self):
        with self.assertRaisesRegex(RuntimeError,'concurrent compute'):
            self.sample('101, GPU-zero, 128\n202, GPU-zero, 64\n',require_idle=False,phase='runtime')
        event=self.last()
        self.assertEqual([x['nvml_pid'] for x in event['compute_apps']],[101,202])
        self.assertEqual(event['raw_compute_app_rows'],['101, GPU-zero, 128','202, GPU-zero, 64'])
        self.assertIn('concurrent compute',event['error'])

    def test_new_pid_without_simultaneous_count_increase_still_aborts(self):
        tracker=guard.DeviceOwnerTracker()
        self.sample('101, GPU-zero, 128\n',require_idle=False,phase='runtime',tracker=tracker)
        with self.assertRaisesRegex(RuntimeError,'PID changed'):
            self.sample('202, GPU-zero, 64\n',require_idle=False,phase='runtime',tracker=tracker)
        event=self.last()
        self.assertEqual(event['first_observed_pid_by_uuid'],{'GPU-zero':101})
        self.assertIn('PID changed',event['error'])

    def test_busy_preflight_records_apps_before_abort(self):
        with self.assertRaisesRegex(RuntimeError,'compute app'):
            self.sample('101, GPU-zero, 128\n',require_idle=True,phase='preflight')
        self.assertEqual(self.last()['compute_apps'][0]['nvml_pid'],101)

    def test_query_failure_is_persisted_before_abort(self):
        with patch.object(guard,'bounded_query',side_effect=[GPU_ROWS,TimeoutError('query timed out')]):
            with self.assertRaises(TimeoutError):
                guard.gpu_snapshot((0,1),require_idle=False,record_path=self.path,phase='runtime')
        event=self.last()
        self.assertEqual(len(event['gpu_inventory']),3)
        self.assertIn('TimeoutError',event['error'])

    def test_no_false_positive_pid_namespace_attestation(self):
        self.assertFalse(guard.ownership_capability()['verified'])
        event=self.sample(f'{os.getpid()}, GPU-zero, 1\n',require_idle=False)
        self.assertEqual(event['pid_mapping'],'UNPROVEN')
        self.assertTrue(event['compute_apps'][0]['same_numeric_pid_unverified']['visible'])


if __name__=='__main__':unittest.main()
