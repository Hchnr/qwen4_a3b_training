import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from exit_grace import ExitGraceSupervisor, registered_rank_verifier, validate_marker
from local_supervisor import Identity, Supervisor, Watch

S = 10**9
RUN = '1234567890abcdef1234567890abcdef'


def marker():
    return {'version': 1, 'phase': 'ALL_RANKS_END_CALLBACK', 'run_id': RUN, 'stop_step': 60,
            'world_size': 16, 'reports': [
                {'rank': r, 'local_rank': r % 8, 'host': 'master' if r < 8 else 'worker',
                 'local_world_size': 8, 'pid': 100 + r, 'starttime': 10000 + r, 'iteration': 60,
                 'run_id': RUN, 'error': None, 'committed': True, 'skipped': False} for r in range(16)]}


class ExitGraceTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name)
        self.dead = set()
        self.watches = []
        for name in ('gpu', 'progress', 'memory'): # intentionally wrong order to test priority
            watch = Watch(Identity(name, 1000 + len(self.watches), 123), self.path / (name + '.jsonl'))
            watch.path.write_text('one\n')
            self.watches.append(watch)
        self.guard = Supervisor(self.watches, [], self.path / 'memory.abort', 30, 0,
                                alive=lambda ident: ident.name not in self.dead)
        self.verify = Mock(side_effect=lambda row: row['pid'] == 100 + row['rank']
                           and row['starttime'] == 10000 + row['rank'])
        self.file = self.path / 'exit_phase_world16.json'
        self.file.write_text(json.dumps(marker()))
        self.gate = ExitGraceSupervisor(self.guard, marker=self.file, run_id=RUN, stop_step=60,
                                        hostname='master', grace_seconds=60,
                                        rank_identity_verified=self.verify)
        self.assertIsNone(self.gate.check(0))

    def tearDown(self):
        self.tmp.cleanup()

    def healthy(self, name):
        with (self.path / (name + '.jsonl')).open('a') as stream:
            stream.write('x\n')

    def fail_gpu(self):
        self.dead.add('gpu')

    def test_valid_death_grace_one_shot_deadline(self):
        self.fail_gpu()
        self.assertIsNone(self.gate.check(1*S))
        self.assertEqual(self.gate.deadline, 61*S)
        self.assertEqual(self.verify.call_count, 8)
        self.healthy('memory'); self.healthy('progress')
        self.assertIsNone(self.gate.check(60*S))
        self.healthy('memory'); self.healthy('progress')
        self.assertEqual(self.gate.check(61*S), 'end-stage grace deadline exceeded')

    def test_valid_stale_grace_then_timeout(self):
        self.healthy('memory'); self.healthy('progress')
        self.assertIsNone(self.gate.check(30*S))
        self.assertEqual(self.gate.deadline, 90*S)
        self.healthy('memory'); self.healthy('progress')
        self.assertEqual(self.gate.check(90*S), 'end-stage grace deadline exceeded')

    def test_missing_marker_immediate_failure(self):
        self.file.unlink(); self.fail_gpu()
        self.assertEqual(self.gate.check(S), 'gpu exited or identity changed')
        self.assertIsNone(self.gate.deadline)

    def test_header_and_rank_mismatch_refused(self):
        variants = []
        for key, bad in [('version', True), ('run_id', '0'*32), ('stop_step', 59),
                         ('world_size', 1), ('phase', 'TRAINING')]:
            x = marker(); x[key] = bad; variants.append(x)
        x = marker(); x['reports'] = [x['reports'][0]]; variants.append(x)
        x = marker(); x['reports'][15]['rank'] = 0; variants.append(x)
        x = marker(); x['reports'][15]['iteration'] = 59; variants.append(x)
        x = marker(); x['reports'][15]['local_rank'] = 0; variants.append(x)
        x = marker(); x['reports'][15]['host'] = 'master'; variants.append(x)
        x = marker(); x['reports'][1]['pid'] = x['reports'][0]['pid']; variants.append(x)
        x = marker(); x['reports'][0]['run_id'] = '0'*32; variants.append(x)
        x = marker(); x['reports'][0], x['reports'][1] = x['reports'][1], x['reports'][0]; variants.append(x)
        for field, bad in (('error', 'failed'), ('committed', False), ('committed', 1),
                           ('skipped', True), ('skipped', 0), ('local_world_size', True),
                           ('local_world_size', 4)):
            x = marker(); x['reports'][0][field] = bad; variants.append(x)
        for field in ('error', 'committed', 'skipped', 'local_world_size', 'run_id'):
            x = marker(); del x['reports'][0][field]; variants.append(x)
        for x in variants:
            with self.subTest(x=x):
                with self.assertRaises(ValueError):
                    validate_marker(x, run_id=RUN, stop_step=60, hostname='master',
                                    rank_identity_verified=self.verify)

    def test_unverified_pid_or_missing_verifier_refused(self):
        self.verify.side_effect = lambda row: row['rank'] != 7
        self.fail_gpu()
        self.assertEqual(self.gate.check(S), 'gpu exited or identity changed')
        with self.assertRaises(ValueError):
            validate_marker(marker(), run_id=RUN, stop_step=60, hostname='master', rank_identity_verified=None)

    def test_marker_changed_or_removed_during_grace(self):
        self.fail_gpu(); self.assertIsNone(self.gate.check(S))
        self.file.write_text(json.dumps(marker()) + ' ')
        self.assertEqual(self.gate.check(2*S), 'end-stage marker changed during grace')
        self.file.unlink()
        self.assertEqual(self.gate.check(3*S), 'gpu exited or identity changed')

    def test_identical_replacement_during_grace_is_rejected(self):
        self.fail_gpu(); self.assertIsNone(self.gate.check(S))
        replacement = self.path / 'replacement'
        replacement.write_bytes(self.file.read_bytes())
        replacement.replace(self.file)
        self.assertEqual(self.gate.check(2*S), 'end-stage marker changed during grace')

    def test_marker_symlink_and_oversize_refused(self):
        self.file.unlink(); (self.path / 'target').write_text(json.dumps(marker()))
        self.file.symlink_to(self.path / 'target'); self.fail_gpu()
        self.assertEqual(self.gate.check(S), 'gpu exited or identity changed')
        self.file.unlink(); self.file.write_bytes(b'x' * 65537)
        self.assertEqual(self.gate.check(2*S), 'gpu exited or identity changed')

    def test_duplicate_json_key_rejected(self):
        text = json.dumps(marker()).replace('"version": 1', '"version": 1, "version": 1', 1)
        self.file.write_text(text); self.fail_gpu()
        self.assertEqual(self.gate.check(S), 'gpu exited or identity changed')

    def test_preverified_registry_is_snapshotted_and_missing_rank_rejected(self):
        root = (1000, 999)
        registry = {r: (100 + r, 10000 + r, r, 'master', root) for r in range(8)}
        verify = registered_rank_verifier(registry, root_identity=root)
        registry.clear()
        self.assertTrue(validate_marker(marker(), run_id=RUN, stop_step=60, hostname='master',
                                        rank_identity_verified=verify))
        incomplete = {r: (100 + r, 10000 + r, r, 'master', root) for r in range(7)}
        verify_incomplete = registered_rank_verifier(incomplete, root_identity=root)
        with self.assertRaises(ValueError):
            validate_marker(marker(), run_id=RUN, stop_step=60, hostname='master',
                            rank_identity_verified=verify_incomplete)

    def test_memory_abort_outranks_gpu_grace(self):
        self.fail_gpu(); self.assertIsNone(self.gate.check(S))
        self.guard.abort_file.write_text('abort')
        self.assertEqual(self.gate.check(2*S), 'memory guard reported local abort')

    def test_memory_dead_or_stale_outranks_gpu(self):
        self.fail_gpu(); self.assertIsNone(self.gate.check(S))
        self.dead.add('memory')
        self.assertEqual(self.gate.check(2*S), 'memory exited or identity changed')
        self.dead.remove('memory'); self.healthy('progress')
        self.assertEqual(self.gate.check(30*S), 'memory samples stale')

    def test_file_shrink_other_observer_not_masked(self):
        self.fail_gpu(); self.assertIsNone(self.gate.check(S))
        (self.path / 'progress.jsonl').write_text('')
        self.assertEqual(self.gate.check(2*S), 'progress sample file shrank')

    def test_multiple_eligible_and_recovery_does_not_extend(self):
        self.fail_gpu(); self.dead.add('progress')
        self.assertIsNone(self.gate.check(S))
        self.dead.remove('gpu'); self.dead.remove('progress')
        self.healthy('gpu'); self.healthy('progress'); self.healthy('memory')
        self.assertIsNone(self.gate.check(2*S))
        self.dead.add('progress'); self.healthy('memory'); self.healthy('gpu')
        self.assertEqual(self.gate.check(61*S), 'end-stage grace deadline exceeded')

    def test_recovered_all_watchers_cannot_bypass_fixed_deadline(self):
        self.fail_gpu(); self.assertIsNone(self.gate.check(S))
        self.dead.remove('gpu')
        for name in ('gpu', 'memory', 'progress'): self.healthy(name)
        self.assertIsNone(self.gate.check(2*S))
        for name in ('gpu', 'memory', 'progress'): self.healthy(name)
        self.assertIsNone(self.gate.check(60*S))
        for name in ('gpu', 'memory', 'progress'): self.healthy(name)
        self.assertEqual(self.gate.check(61*S), 'end-stage grace deadline exceeded')

    def test_marker_disappearing_after_observer_recovery_is_not_ignored(self):
        self.fail_gpu(); self.assertIsNone(self.gate.check(S))
        self.dead.remove('gpu'); self.healthy('gpu'); self.file.unlink()
        self.assertEqual(self.gate.check(2*S), 'end-stage marker unavailable during grace')

    def test_no_current_fault_no_marker_needed(self):
        self.file.unlink(); self.healthy('gpu'); self.healthy('progress'); self.healthy('memory')
        self.assertIsNone(self.gate.check(S))

    def test_bad_clock_fail_closed(self):
        self.assertEqual(self.gate.check(-1), 'supervisor monotonic clock invalid')
        self.assertEqual(self.gate.check(True), 'supervisor monotonic clock invalid')

    def test_bad_configuration_refused(self):
        for change in ({'run_id': 'bad'}, {'stop_step': True}, {'grace_seconds': float('nan')},
                       {'grace_seconds': 301}, {'rank_identity_verified': None}):
            args = dict(marker=self.file, run_id=RUN, stop_step=60, hostname='master', grace_seconds=60,
                        rank_identity_verified=self.verify)
            args.update(change)
            with self.assertRaises(ValueError): ExitGraceSupervisor(self.guard, **args)

if __name__ == '__main__': unittest.main(verbosity=2)
