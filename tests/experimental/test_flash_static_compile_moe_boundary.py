import importlib.util
from pathlib import Path
from types import SimpleNamespace
import os
import unittest


path = Path(__file__).with_name('flash_static_compile_moe_boundary.py')
spec = importlib.util.spec_from_file_location('flash_static_compile_moe_boundary', path)
boundary = importlib.util.module_from_spec(spec)
spec.loader.exec_module(boundary)


class MetadataBoundaryTest(unittest.TestCase):
    def test_original_arguments_result_and_exception_are_preserved(self):
        events = []
        token, result = object(), object()

        def helper(value, as_numpy=False, record_stream=False):
            events.append((value, as_numpy, record_stream))
            if value is None:
                raise RuntimeError('original failure')
            return result

        dispatcher = SimpleNamespace(maybe_move_tensor_to_cpu=helper)
        with boundary.eager_moe_metadata_transfer(dispatcher):
            self.assertIs(dispatcher.maybe_move_tensor_to_cpu, helper)
        with boundary.eager_moe_metadata_transfer(dispatcher, enabled=True):
            self.assertIsNot(dispatcher.maybe_move_tensor_to_cpu, helper)
            self.assertIs(dispatcher.maybe_move_tensor_to_cpu(token, as_numpy=True, record_stream=True), result)
            with self.assertRaisesRegex(RuntimeError, 'original failure'):
                dispatcher.maybe_move_tensor_to_cpu(None, record_stream=True)
        self.assertIs(dispatcher.maybe_move_tensor_to_cpu, helper)
        self.assertEqual(events, [(token, True, True), (None, False, True)])
        with self.assertRaises(ValueError):
            with boundary.eager_moe_metadata_transfer(dispatcher, enabled=1):
                pass

    def test_compiled_caller_invokes_helper_eagerly(self):
        import torch
        calls = []

        def helper(value, as_numpy=False, record_stream=False):
            calls.append((torch.compiler.is_compiling(), as_numpy, record_stream))
            return value * 2

        dispatcher = SimpleNamespace(maybe_move_tensor_to_cpu=helper)

        def model(value):
            value = value + 1
            value = dispatcher.maybe_move_tensor_to_cpu(value, record_stream=True)
            return value - 1

        torch._dynamo.reset()
        compiled = torch.compile(model, backend='eager', dynamic=False, fullgraph=False)
        with boundary.eager_moe_metadata_transfer(dispatcher, enabled=True):
            actual = compiled(torch.tensor([1.0, 2.0]))
        self.assertTrue(torch.equal(actual, torch.tensor([3.0, 5.0])))
        self.assertEqual(calls, [(False, False, True)])
        self.assertIs(dispatcher.maybe_move_tensor_to_cpu, helper)

    @unittest.skipUnless(os.environ.get('FLASH_MCORE_PINNED') == '1', 'requires pinned Megatron')
    def test_real_dispatcher_alias_and_cpu_helper(self):
        import torch
        from megatron.core.transformer.moe import token_dispatcher, moe_utils
        original = token_dispatcher.maybe_move_tensor_to_cpu
        self.assertIs(original, moe_utils.maybe_move_tensor_to_cpu)
        tensor = torch.arange(8)
        with boundary.eager_moe_metadata_transfer(token_dispatcher, enabled=True):
            self.assertIsNot(token_dispatcher.maybe_move_tensor_to_cpu, original)
            self.assertIs(moe_utils.maybe_move_tensor_to_cpu, original)
            self.assertIs(token_dispatcher.maybe_move_tensor_to_cpu(tensor, record_stream=True), tensor)
            self.assertIsNone(token_dispatcher.maybe_move_tensor_to_cpu(None, as_numpy=True))
        self.assertIs(token_dispatcher.maybe_move_tensor_to_cpu, original)


if __name__ == '__main__':
    unittest.main()
