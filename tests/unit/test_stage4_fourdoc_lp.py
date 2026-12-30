import unittest
from tools.flash_next_stage4_fourdoc_lp import solve,validate_dual

class FourDocLpTest(unittest.TestCase):
    def test_known_bound_and_unknown(self):
        status,proof=solve(((2048,0,25),))
        self.assertEqual(status,0)
        self.assertGreater(proof['numerator'],24*proof['scale'])
        self.assertEqual(solve(((1024,0,48),)),(0,None))
    def test_detect_forged_dual(self):
        self.assertEqual(validate_dual(((2048,0,25),),[1],1)[0],25)
        with self.assertRaises(ValueError): validate_dual(((1024,0,25),),[1],1)
        with self.assertRaises(ValueError): validate_dual(((2048,0,25),),[2],1)

if __name__=='__main__': unittest.main()
