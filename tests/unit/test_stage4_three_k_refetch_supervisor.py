import unittest
from tools.flash_next_stage4_three_k_refetch_supervisor import ThreeKProgress
from tools.flash_next_stage4_three_k_refetch_probe import CHECKS


def event(p,t,name,**extra): p.feed({'event':name,'stamp_ns':int(t*1e9),**extra},t)

def captured(p):
    event(p,1,'startup')
    for rank in range(8):
        event(p,2+rank*2,'source_started',source_rank=rank)
        event(p,3+rank*2,'source_done',source_rank=rank,elapsed_ns=1,peak_process_rss_bytes=1)
    event(p,18,'match_started');event(p,19,'match_done')

class RefetchGuardTest(unittest.TestCase):
    def test_requires_all_checks_before_pass(self):
        p=ThreeKProgress(0);captured(p)
        with self.assertRaises(ValueError):event(p,20,'result',result={'match':'matched','independent_certificate_valid':True})
        event(p,20,'audit_started')
        with self.assertRaises(ValueError):event(p,21,'audit_done',checks={k:True for k in CHECKS[:-1]})
        with self.assertRaises(ValueError):event(p,21,'audit_done',checks={**{k:True for k in CHECKS},'private':'secret'})
        with self.assertRaises(ValueError):event(p,21,'audit_done',checks={**{k:True for k in CHECKS},CHECKS[0]:False})
        event(p,21,'audit_done',checks={k:True for k in CHECKS})
        event(p,22,'result',result={'match':'matched','independent_certificate_valid':True})
        self.assertEqual(p.result['match'],'matched')
    def test_audit_timeout_and_unknown(self):
        p=ThreeKProgress(0);captured(p);event(p,20,'audit_started')
        self.assertTrue(p.expired(321))
        p=ThreeKProgress(0);event(p,1,'startup')
        event(p,2,'result',result={'match':'unknown','independent_certificate_valid':False})
        self.assertEqual(p.result['match'],'unknown')

if __name__=='__main__': unittest.main()
