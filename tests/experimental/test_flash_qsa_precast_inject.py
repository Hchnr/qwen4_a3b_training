"""CPU-only contract for the isolated precast injection."""
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).parent))
from flash_qsa_precast_inject import inject_qsa_loss

class PrecastInjectTest(unittest.TestCase):
    def test_modes_validation_and_restoration(self):
        calls=[]
        native=SimpleNamespace(qsa_kl_loss=lambda **kw: 'original')
        original=native.qsa_kl_loss
        def candidate(**kw):
            calls.append(kw)
            return 'candidate'
        for mode,enabled in [('A',False),('B',True)]:
            with inject_qsa_loss(native,candidate,mode=mode):
                self.assertEqual(native.qsa_kl_loss(dense_implicit=True), 'candidate')
                self.assertIs(calls[-1]['precast_teacher'],enabled)
                with self.assertRaises(RuntimeError): native.qsa_kl_loss(dense_implicit=False)
                with self.assertRaises(RuntimeError): native.qsa_kl_loss(dense_implicit=True,selected_block_ids=[1])
                with self.assertRaises(RuntimeError): native.qsa_kl_loss(dense_implicit=True,precast_teacher=True)
            self.assertIs(native.qsa_kl_loss, original)
        with self.assertRaises(ValueError):
            with inject_qsa_loss(native,candidate,mode='bad'): pass
        with self.assertRaises(ZeroDivisionError):
            with inject_qsa_loss(native,candidate,mode='A'): 1/0
        self.assertIs(native.qsa_kl_loss,original)

if __name__ == '__main__': unittest.main()
