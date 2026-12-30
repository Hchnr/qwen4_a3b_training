import copy
import unittest
from tools.flash_next_stage4_three_k_staging_summary import compare_staging


def rows(physical,ga):
    return [{'iteration':step,'rank':rank,'fetch_calls':8,'cache_present_before_fetch':7,
      'cache_absent_before_fetch':1,'cache_unknown_before_fetch':0,'fetch_verify_ns':10,
      'tensor_hash_ns':20,'collate_verify_ns':30,'staging_total_ns':70,'process_read_bytes_delta':5,
      'physical_sequence_length':physical,'microbatches':ga,
      'cache_semantics':'membership immediately before fetch; not a provider hit counter',
      'io_semantics':'process-wide /proc/self/io read_bytes delta during staging'} for rank in range(2) for step in (1,2)]

class CostTest(unittest.TestCase):
    def test_summary_and_verification_count(self):
        a,b=rows(2048,4),rows(3072,2)
        result=compare_staging(a,b,world_size=2,steps=2)
        self.assertEqual(result['a_prime']['fetch_calls'],32)
        self.assertEqual(result['b']['physical_read_bytes_sum'],20)
        self.assertNotIn('mfu',result)
        b[0]['fetch_calls']=9;b[0]['cache_present_before_fetch']=8
        with self.assertRaisesRegex(ValueError,'verification counts'):compare_staging(a,b,world_size=2,steps=2)
    def test_missing_duplicate_timing_and_cache_rejected(self):
        a,b=rows(2048,4),rows(3072,2)
        with self.assertRaises(ValueError):compare_staging(a[:-1],b,world_size=2,steps=2)
        with self.assertRaises(ValueError):compare_staging(a+[a[0]],b,world_size=2,steps=2)
        c=copy.deepcopy(b);c[0]['staging_total_ns']=1
        with self.assertRaises(ValueError):compare_staging(a,c,world_size=2,steps=2)
        c=copy.deepcopy(b);c[0]['cache_present_before_fetch']=100
        with self.assertRaises(ValueError):compare_staging(a,c,world_size=2,steps=2)

if __name__=='__main__':unittest.main()
