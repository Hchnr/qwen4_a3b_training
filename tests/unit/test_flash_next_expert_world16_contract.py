import ast
import math
from pathlib import Path
import unittest


source = Path(__file__).resolve().parents[2] / 'tests/experimental/compare_flash_next_placement_world16.py'
tree = ast.parse(source.read_text())
definitions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
               and node.name in ('validate_layout', 'validate_report')]
namespace = {'math': math}
exec(compile(ast.Module(body=definitions, type_ignores=[]), str(source), 'exec'), namespace)
validate_layout, validate_report = namespace['validate_layout'], namespace['validate_report']


class World16ComparatorContractTest(unittest.TestCase):
    def setUp(self):
        groups = [[i, i + 1] for i in range(0, 16, 2)]
        self.layout = {'ep': 8, 'num_experts': 16, 'expert_mapping_hypothesis':
                       {**{f'trunk.{i}': groups for i in range(48)}, 'mtp.0': groups}}
        self.report = {'rank': 9, 'world': 16, 'mode': 'placed', 'ga': 2,
                       'optimizer_step': True, 'placement_sha256': 'b' * 64,
                       'reported_grad_norm': 1., 'losses': [1., 2.], 'route_calls': [2] * 48 + [4],
                       'frozen_before_sha256':'c' * 64,'frozen_after_sha256':'c' * 64,
                       'components':[{'ce_sum':1.,'ce_tokens':4,'mtp_sum':.5,'mtp_tokens':3,
                                      'qsa_sums':[.1]*13,'qsa_queries':[3]*13} for _ in range(2)]}

    def test_valid_layout_and_report(self):
        validate_layout(self.layout)
        validate_report(self.report, 9, 'placed', 'b' * 64)

    def test_missing_layer_and_duplicate_expert_rejected(self):
        del self.layout['expert_mapping_hypothesis']['trunk.17']
        with self.assertRaises(ValueError):
            validate_layout(self.layout)
        self.setUp()
        self.layout['expert_mapping_hypothesis']['mtp.0'] = [[0, 1]] * 8
        with self.assertRaises(ValueError):
            validate_layout(self.layout)

    def test_bad_hash_nan_and_missing_router_rejected(self):
        for key, value in [('placement_sha256', 'a' * 64), ('reported_grad_norm', float('nan')),
                           ('losses', [1., float('nan')]), ('route_calls', [2, 4]),
                           ('frozen_after_sha256','d'*64)]:
            with self.subTest(key=key):
                self.setUp()
                self.report[key] = value
                with self.assertRaises(ValueError):
                    validate_report(self.report, 9, 'placed', 'b' * 64)


if __name__ == '__main__':
    unittest.main()
