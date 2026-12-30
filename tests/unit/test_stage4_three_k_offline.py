import unittest
from tools.flash_next_stage4_three_k_offline import generate_patterns,independently_verify,solve

class ThreeKTest(unittest.TestCase):
    def test_synthetic_split_coverage_and_capacity(self):
        t=((1024,100,32),)
        patterns=generate_patterns(t,1024)
        counts=[16 if a==(0,) and b==(0,) else 0 for a,b in patterns]
        result=independently_verify(t,1024,patterns,counts)
        self.assertEqual((result['peak_b_tokens'],result['peak_b_vision'],result['peak_aprime_vision']),(2048,200,100))
        with self.assertRaises(ValueError): independently_verify(t,1024,patterns,[0]*len(counts))
        with self.assertRaises(ValueError): independently_verify(t,1024,[((0,0,0),(0,))],[16])
        self.assertEqual(solve(t,1024)['peak_b_vision'],200)
    def test_singleton_b_pack_rejected(self):
        self.assertFalse(generate_patterns(((2048,100,1),),1024))
        with self.assertRaises(ValueError): independently_verify(((2048,100,16),),1024,[((),(0,))],[16])

if __name__=='__main__': unittest.main()

class CertificateTest(unittest.TestCase):
    def test_independent_certificate_and_missing_occurrence(self):
        import json
        from tools.flash_next_stage4_three_k_certificate_verify import verify
        types=((1024,100,32),)
        patterns=generate_patterns(types,1024)
        proof=[]
        independently_verify(types,1024,patterns,[16 if a==(0,) and b==(0,) else 0 for a,b in patterns],proof_out=proof)
        data=json.loads(json.dumps(proof[0]))
        self.assertTrue(verify(data,types)['verified'])
        data['ranks'][0][0][0][0]=data['ranks'][0][0][1][0]
        with self.assertRaises(ValueError): verify(data,types)
