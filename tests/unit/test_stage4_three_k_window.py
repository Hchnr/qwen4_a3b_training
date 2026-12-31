import unittest
from unittest.mock import patch

from tools.flash_next_stage4_three_k_window import _clock, analyze


def clocks(it):
    return [{'rank':r,'world_size':16,'gpu_completion':{'cuda_synchronize_required':True},
             'record':{'iteration':it,'start_monotonic_ns':100,'end_monotonic_ns':100+(r+1)*1000,
                       'local_elapsed_ns':(r+1)*1000,'world_max_local_elapsed_ns':16000}}
            for r in range(16)]


class ThreeKWindowTest(unittest.TestCase):
    def test_clock_requires_all_synchronized_ranks_and_exact_max(self):
        self.assertEqual(_clock(clocks(1),1),.000016)
        with self.assertRaises(ValueError):_clock(clocks(1)[:-1],1)
        rows=clocks(1);rows[15]['record']['world_max_local_elapsed_ns']=15000
        with self.assertRaises(ValueError):_clock(rows,1)
        rows=clocks(1);rows[15]['gpu_completion']['cuda_synchronize_required']=False
        with self.assertRaises(ValueError):_clock(rows,1)

    def test_weighted_result_and_incomplete_work_rejection(self):
        steps=[{'iteration':it,'clocks':clocks(it),'runtime':[],'routers':[],'traces':[]} for it in (10,11)]
        complete={'status':'COMPLETE','work':{},'summary':{'nonpadding_tokens':100}}
        with patch('tools.flash_next_stage4_three_k_window.runtime_to_trace_audits',return_value=[]), \
             patch('tools.flash_next_stage4_three_k_window.workload_from_step',return_value=complete), \
             patch('tools.flash_next_stage4_three_k_window.estimate',return_value={'dominant_flops':1000000}):
            result=analyze({}, {}, steps, first=10,last=11,peak=989.)
            self.assertEqual(result['effective_tokens'],200)
            self.assertAlmostEqual(result['seconds'],.000032)
            self.assertFalse(result['acceptance_ready'])
            with patch('tools.flash_next_stage4_three_k_window.workload_from_step',return_value=complete) as work:
                ga4=analyze({}, {}, steps, first=10,last=11,peak=989.,ga=4)
                self.assertEqual(ga4['gradient_accumulation'],4)
                self.assertEqual(work.call_args.kwargs['gradient_accumulation'],4)
                with self.assertRaises(ValueError):analyze({}, {}, steps, first=10,last=11,peak=989.,ga=8)
            complete['status']='INCOMPLETE'
            with self.assertRaises(ValueError):analyze({}, {}, steps, first=10,last=11,peak=989.)


if __name__=='__main__':unittest.main()
