from pathlib import Path
from types import SimpleNamespace
import json
import multiprocessing
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

from qwen_sft.megatron.flash_next import diagnostic_affinity as a


def reports():
    out = []
    for rank in range(16):
        local = rank % 8
        node = local // 4
        cpus = list(range(node * 96, node * 96 + 96))
        groups = [[cpus[i], cpus[i + 48]] for i in range(48)]
        out.append({'rank': rank, 'host': f'host{rank // 8}', 'node': node,
                    'pci': f'0000:{local:02x}:00.0', 'groups': groups})
    return out


def real_affinity_child(queue, tmp):
    """Exercise real sched_setaffinity only in an isolated disposable process."""
    allowed = sorted(os.sched_getaffinity(0))
    selected = set(allowed[:2])
    class Dist:
        @staticmethod
        def get_rank(): return 0
        @staticmethod
        def get_world_size(): return 16
        @staticmethod
        def all_gather_object(out, item):
            out[:] = reports() if isinstance(item, dict) else [None] * 16
    env = {'QWEN_FLASH_DIAGNOSTIC_CPU_AFFINITY': 'rank12',
           'QWEN_FLASH_DIAGNOSTIC_OMP_THREADS': '8', 'OMP_NUM_THREADS': '8'}
    with patch.dict(a.os.environ, env, clear=True), \
            patch.dict(sys.modules, {'torch': SimpleNamespace(distributed=Dist), 'torch.distributed': Dist}), \
            patch.object(a, '_BOUND', None), patch.object(a, 'local_topology', return_value=reports()[0]), \
            patch.object(a, 'make_plan', return_value={0: sorted(selected)}):
        a.bind_diagnostic_affinity([], output=tmp)
        queue.put((os.sched_getaffinity(0) == selected,
                   all(cpus <= selected for cpus in a._thread_masks().values())))


class TestDiagnosticAffinity(unittest.TestCase):
    def test_explicit_opt_in_and_omp8(self):
        self.assertIsNone(a.requested_affinity({}))
        env = {'QWEN_FLASH_DIAGNOSTIC_CPU_AFFINITY': 'rank12',
               'QWEN_FLASH_DIAGNOSTIC_OMP_THREADS': '8', 'OMP_NUM_THREADS': '8'}
        self.assertEqual(a.requested_affinity(env), 'rank12')
        for key in env:
            bad = dict(env)
            bad[key] = '2'
            with self.assertRaises(ValueError):
                a.requested_affinity(bad)

    def test_mask_disjoint_by_physical_core_and_host(self):
        rs = reports()
        plan = a.make_plan(rs)
        for host in ('host0', 'host1'):
            masks = [set(plan[r['rank']]) for r in rs if r['host'] == host]
            self.assertTrue(all(len(m) == 24 for m in masks))
            self.assertEqual(len(set().union(*masks)), 192)
        for rank, mask in plan.items():
            cores = rs[rank]['groups']
            self.assertTrue(all(len(set(pair) & set(mask)) in (0, 2) for pair in cores))

    def test_invalid_or_inconsistent_topology_rejected(self):
        for mutation in ('rank', 'host', 'pci', 'groups', 'duplicate_cpu'):
            rs = reports()
            if mutation == 'rank': rs[1]['rank'] = 0
            if mutation == 'host': rs[1]['host'] = 'unknown'
            if mutation == 'pci': rs[1]['pci'] = rs[0]['pci']
            if mutation == 'groups': rs[1]['groups'] = rs[1]['groups'][:-1]
            if mutation == 'duplicate_cpu':
                for i in range(4): rs[i]['groups'][1][1] = rs[i]['groups'][0][0]
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                a.make_plan(rs)

    def test_discovery_uses_actual_pci_and_does_not_assume_sibling_offsets(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            def put(p, s):
                target = root / p
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(str(s))
            put('bus/pci/devices/0000:42:00.0/numa_node', 1)
            put('devices/system/node/node1/cpulist', '0-95')
            # Reversed sibling order deliberately differs from a +48 pairing.
            for cpu in range(96):
                put(f'devices/system/cpu/cpu{cpu}/topology/physical_package_id', 1)
                put(f'devices/system/cpu/cpu{cpu}/topology/core_id', min(cpu, 95-cpu))
            cuda = SimpleNamespace(current_device=lambda: 3,
                get_device_properties=lambda index: SimpleNamespace(pci_domain_id=0,
                    pci_bus_id=0x42, pci_device_id=0))
            with patch.object(a.os, 'sched_getaffinity', return_value=set(range(96))):
                got = a.local_topology(SimpleNamespace(cuda=cuda), 3, 'host', root)
            self.assertEqual(got['node'], 1)
            self.assertEqual(got['pci'], '0000:42:00.0')
            self.assertEqual(got['groups'][0], [0, 95])
            with patch.object(a.os, 'sched_getaffinity', return_value=set(range(95))):
                with self.assertRaisesRegex(ValueError, 'SMT siblings'):
                    a.local_topology(SimpleNamespace(cuda=cuda), 3, 'host', root)

    def test_main_mask_is_required_only_when_enabled(self):
        with patch.dict(a.os.environ, {}, clear=True), patch.object(a, '_BOUND', None):
            a.verify_main_affinity()
        env = {'QWEN_FLASH_DIAGNOSTIC_CPU_AFFINITY': 'rank12',
               'QWEN_FLASH_DIAGNOSTIC_OMP_THREADS': '8', 'OMP_NUM_THREADS': '8'}
        with patch.dict(a.os.environ, env, clear=True), patch.object(a, '_BOUND', frozenset({1, 2})):
            with patch.object(a.os, 'sched_getaffinity', return_value={1, 2}):
                a.verify_main_affinity()
            with patch.object(a.os, 'sched_getaffinity', return_value={1}):
                with self.assertRaises(RuntimeError): a.verify_main_affinity()

    def test_bind_hook_collective_preflight_apply_and_record(self):
        rs = reports()
        expected = set(a.make_plan(rs)[0])
        calls = []
        class Dist:
            @staticmethod
            def get_rank(): return 0
            @staticmethod
            def get_world_size(): return 16
            @staticmethod
            def all_gather_object(out, item):
                out[:] = rs if isinstance(item, dict) else [None] * 16
        fake_torch = SimpleNamespace(distributed=Dist)
        env = {'QWEN_FLASH_DIAGNOSTIC_CPU_AFFINITY': 'rank12',
               'QWEN_FLASH_DIAGNOSTIC_OMP_THREADS': '8', 'OMP_NUM_THREADS': '8'}
        with tempfile.TemporaryDirectory() as tmp, patch.dict(a.os.environ, env, clear=True), \
                patch.dict(sys.modules, {'torch': fake_torch, 'torch.distributed': Dist}), \
                patch.object(a, '_BOUND', None), patch.object(a, 'local_topology', return_value=rs[0]), \
                patch.object(a, '_thread_masks', side_effect=[{123: set(range(96))}, {123: expected}]), \
                patch.object(a.os, 'sched_getaffinity', return_value=expected), \
                patch.object(a.os, 'sched_setaffinity', side_effect=lambda tid, mask: calls.append((tid, mask))):
            self.assertEqual(a.bind_diagnostic_affinity(['model'], output=tmp), ['model'])
            self.assertEqual(calls, [(123, expected)])
            written = json.loads((Path(tmp) / 'cpu_affinity/rank_00000.json').read_text())
            self.assertEqual(written['cpus'], sorted(expected))
            self.assertEqual(a._BOUND, expected)

    def test_no_thread_is_bound_when_any_rank_rejects_preflight(self):
        rs = reports()
        class Dist:
            @staticmethod
            def get_rank(): return 0
            @staticmethod
            def get_world_size(): return 16
            @staticmethod
            def all_gather_object(out, item):
                out[:] = rs if isinstance(item, dict) else [None] * 15 + ['remote failure']
        fake_torch = SimpleNamespace(distributed=Dist)
        env = {'QWEN_FLASH_DIAGNOSTIC_CPU_AFFINITY': 'rank12',
               'QWEN_FLASH_DIAGNOSTIC_OMP_THREADS': '8', 'OMP_NUM_THREADS': '8'}
        with tempfile.TemporaryDirectory() as tmp, patch.dict(a.os.environ, env, clear=True), \
                patch.dict(sys.modules, {'torch': fake_torch, 'torch.distributed': Dist}), \
                patch.object(a, '_BOUND', None), patch.object(a, 'local_topology', return_value=rs[0]), \
                patch.object(a, '_thread_masks', return_value={123: set(range(96))}), \
                patch.object(a.os, 'sched_setaffinity') as bind:
            with self.assertRaisesRegex(RuntimeError, 'remote failure'):
                a.bind_diagnostic_affinity(['model'], output=tmp)
            bind.assert_not_called()

    def test_real_binding_only_in_isolated_child(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx = multiprocessing.get_context('spawn')
            queue = ctx.Queue()
            process = ctx.Process(target=real_affinity_child, args=(queue, tmp))
            process.start()
            process.join(timeout=30)
            try:
                self.assertEqual(process.exitcode, 0)
                self.assertEqual(queue.get(timeout=3), (True, True))
            finally:
                if process.is_alive(): process.terminate()
                process.join(timeout=3)

if __name__ == '__main__':
    unittest.main()
