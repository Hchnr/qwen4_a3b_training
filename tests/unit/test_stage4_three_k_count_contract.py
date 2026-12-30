import unittest
from types import SimpleNamespace
import torch
from tools.flash_next_stage4_three_k_count_contract import audit_denominators


def pack(lengths):
    physical=sum(lengths)
    return SimpleNamespace(input_ids=torch.zeros((1,physical),dtype=torch.long),
                           loss_mask=torch.ones((1,physical),dtype=torch.long),
                           lengths=SimpleNamespace(physical=physical),segment_lengths=tuple(lengths))


class CountContractTest(unittest.TestCase):
    def data(self):
        source=[[pack([5]),pack([5]),pack([5]),pack([5])] for _ in range(8)]
        aprime=[[pack([5]),pack([5]),pack([5]),pack([5])] for _ in range(8)]
        b=[[pack([5,5]),pack([5,5])] for _ in range(8)]
        return source,aprime,b

    def test_denominators_equal_for_repacked_documents(self):
        self.assertTrue(audit_denominators(*self.data())['ce_mtp_qsa13_equal'])

    def test_rejects_same_ce_and_mtp_but_changed_qsa_boundaries(self):
        source,aprime,b=self.data()
        b[0][0]=pack([8,2])
        with self.assertRaisesRegex(ValueError,'rank denominator mismatch'):
            audit_denominators(source,aprime,b)

    def test_rejects_global_source_change_and_incomplete_packs(self):
        source,aprime,b=self.data()
        source[0][0]=pack([6])
        with self.assertRaisesRegex(ValueError,'node denominator mismatch'):
            audit_denominators(source,aprime,b)
        source,aprime,b=self.data()
        b[0].pop()
        with self.assertRaisesRegex(ValueError,'invalid pack count'):
            audit_denominators(source,aprime,b)

if __name__=='__main__': unittest.main()
