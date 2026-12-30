"""Synthetic actual collator and CPU mRoPE contract; no private samples."""
import importlib.util
import unittest
import torch
from qwen_sft.sft.action_text import CHAT_END_ID
from qwen_sft.sft.collate import collate_one
from qwen_sft.sft.conversation import EncodedSFT,IGNORE_INDEX,IMAGE_TOKEN_ID,SequenceLengths
from tools.flash_next_stage4_real_data_audit import check_pack
from tools.flash_next_stage4_three_k_count_contract import audit_denominators


def document(answer):
    prefix=(10,248053,IMAGE_TOKEN_ID,248054,20)
    ids=(*prefix,answer,CHAT_END_ID,30)
    return collate_one(EncodedSFT(ids,(IGNORE_INDEX,)*len(prefix)+(answer,CHAT_END_ID,IGNORE_INDEX),
        torch.full((4,2),float(answer)),torch.tensor([[1,2,2]]),
        (32,32),SequenceLengths(len(prefix),2,1,len(ids)-1)))


class CollateContractTest(unittest.TestCase):
    def test_real_collator_tokens_images_and_denominators(self):
        self._compare(False)

    @unittest.skipUnless(importlib.util.find_spec('megatron') is not None,'requires pinned Megatron')
    def test_real_cpu_mrope_matches_standalone_documents(self):
        self._compare(True)

    def _compare(self,mrope):
        source=[]; aprime=[]; b=[]
        for rank in range(8):
            docs=[document(40+rank*4+i) for i in range(4)]
            small=[check_pack([d],2048,precompute_mrope=mrope) for d in docs]
            big=[check_pack(docs[:2],3072,precompute_mrope=mrope),check_pack(docs[2:],3072,precompute_mrope=mrope)]
            for field in ('pixel_values','image_grid_thw'):
                self.assertTrue(torch.equal(torch.cat([getattr(x,field) for x in small]),
                                            torch.cat([getattr(x,field) for x in big])))
            source.append(small);aprime.append(small);b.append(big)
        self.assertTrue(audit_denominators(source,aprime,b)['ce_mtp_qsa13_equal'])

if __name__=='__main__': unittest.main()
