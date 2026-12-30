"""Research identity contract tests; all values are synthetic."""
import copy
import unittest

from tools.flash_next_stage4_launch_binding import _CLOCK, _SCHEME, _local_validate


def manifest(variant='A'):
    ga = 3 if variant == 'B' else 4
    return {'scheme': _SCHEME, 'variant': variant, 'physical_seqlen': 2048, 'micro_batch_size': 1,
            'grad_accumulation': ga, 'global_batch_size': 16 * ga, 'precision': 'bf16', 'fp8': False,
            'expert_topk': 10, 'expert_parallel': 8, 'world_size': 16, 'data_parallel': 16,
            'tensor_parallel': 1, 'pipeline_parallel': 1, 'context_parallel': 1,
            'expert_tensor_parallel': 1, 'fsdp_version': 2, 'no_save': True, 'resume': False,
            'data_kind': 'private_fixed_whole_samples', 'router_sample_interval': 1,
            'mfu_sample_interval': 1, 'timing_definition': _CLOCK,
            'source_identity': '1'*64, 'source_permission_proof': '2'*64, 'plan_identity': '3'*64,
            'plan_source_proof': '4'*64, 'model_identity': '5'*64, 'code_identity': '6'*64,
            'runtime_identity': '7'*64, 'run_identity': '8'*64, 'steps': 6, 'repetitions': 1}


def check(m, observed=None, verifier=lambda _: True, rank=0, local_rank=0, node='a'*64):
    return _local_validate(m, copy.deepcopy(m) if observed is None else observed, verifier,
                           rank, local_rank, node, world_size=16, local_world_size=8)


class LaunchBindingContract(unittest.TestCase):
    def test_three_arms_share_comparison_only_when_common_settings_match(self):
        a, ap, b = manifest('A'), manifest('A_prime'), manifest('B')
        ap['plan_identity'], b['plan_identity'] = '9'*64, 'a'*64
        ap['run_identity'], b['run_identity'] = 'b'*64, 'c'*64
        results = [check(x) for x in (a, ap, b)]
        self.assertEqual(len({v[0] for v in results}), 3)
        self.assertEqual(len({v[1] for v in results}), 1)
        b['runtime_identity'] = 'f'*64
        self.assertNotEqual(check(a)[1], check(b)[1])

    def test_bad_runtime_recipe_is_rejected(self):
        for key, value in [('global_batch_size', 64), ('grad_accumulation', 4), ('no_save', False),
                           ('resume', True), ('fp8', True), ('timing_definition', 'short_audit'),
                           ('physical_seqlen', 4096), ('expert_topk', 9), ('steps', 7),
                           ('steps', True), ('source_identity', 'private-file-path')]:
            with self.subTest(key=key):
                m = manifest('B')
                m[key] = value
                with self.assertRaises(ValueError):
                    check(m)

    def test_verify_observed_and_exact_schema_are_required(self):
        m = manifest()
        for verifier in (None, lambda _: False, lambda _: 1):
            with self.assertRaises(ValueError):
                check(m, verifier=verifier)
        altered = copy.deepcopy(m)
        altered['no_save'] = False
        with self.assertRaises(ValueError):
            check(m, observed=altered)
        with self.assertRaises(ValueError):
            check({**m, 'unknown': 1})
        with self.assertRaises(ValueError):
            check(m, rank=9, local_rank=0)


if __name__ == '__main__':
    unittest.main()
