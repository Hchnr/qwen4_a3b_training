import unittest
from tools.flash_next_stage4_cap_certificate_verify import verify_cap_certificate

class CapCertificateTest(unittest.TestCase):
    def test_strict_bound_and_tampering(self):
        result=verify_cap_certificate(((2048,0,25),),[1],1,768)
        self.assertTrue(result['dual_valid'] and result['bound_gt_24'] and result['covers_all_token_valid_patterns'])
        with self.assertRaises(ValueError): verify_cap_certificate(((2048,0,25),),[2],1,768)
        result=verify_cap_certificate(((1024,0,25),),[1],1,768)
        self.assertFalse(result['dual_valid'])
    def test_missing_patterns_do_not_prove_unlimited(self):
        result=verify_cap_certificate(((10,400,25),),[0],1,768)
        self.assertFalse(result['covers_all_token_valid_patterns'])
        self.assertFalse(result['bound_gt_24'])

if __name__=='__main__': unittest.main()
