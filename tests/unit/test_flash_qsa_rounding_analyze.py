from pathlib import Path
import sys
from unittest import TestCase,main

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experimental'))
from flash_qsa_rounding_analyze import bitwise,captures_equal,reproduce,trace_teacher


def fixture():
    torch.manual_seed(601)
    lengths=(20,12,8);valid=(20,9,0)
    return {'index_q':torch.randn(40,2,8,dtype=torch.bfloat16),
            'index_keys':[torch.randn(n//4,8,dtype=torch.bfloat16) for n in valid],
            'teacher_q':torch.randn(40,4,8,dtype=torch.bfloat16),
            'teacher_k':torch.randn(40,2,8,dtype=torch.bfloat16),
            'segment_lengths':lengths,'valid_lengths':valid,'block_size':4,'budget_blocks':512,
            'query_chunk':7,'mtp':True,'attention_scale':None,'dense_implicit':True}


class TestRounding(TestCase):
    def test_capture_mismatch_detects_dtype_value_and_geometry(self):
        a=fixture();b=fixture()
        self.assertTrue(all(captures_equal(a,b).values()))
        b['teacher_k']=b['teacher_k'].float()
        self.assertFalse(captures_equal(a,b)['teacher_k'])
        b=fixture();b['index_keys'][0][0,0]+=1
        self.assertFalse(captures_equal(a,b)['index_keys'])
        b=fixture();b['valid_lengths']=(19,9,0)
        self.assertFalse(captures_equal(a,b)['valid_lengths'])

    def test_precast_gate_and_trace_are_cpu_diagnostic(self):
        data=fixture()
        baseline=reproduce(data,'cpu','baseline');precast=reproduce(data,'cpu','precast')
        self.assertTrue(bitwise(baseline[0],precast[0]))
        self.assertTrue(all(bitwise(x,y) for x,y in zip(baseline[1],precast[1],strict=True)))
        trace=trace_teacher(data,'cpu')
        self.assertGreater(trace['summary']['chunks'],0)
        self.assertLessEqual(trace['summary']['valid_logits_diff_elements'],trace['summary']['raw_logits_diff_elements'])


if __name__=='__main__':main()
