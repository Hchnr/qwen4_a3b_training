from dataclasses import replace
import json
import pickle
import unittest
from test_stage4_fresh_plan import sources
from tools.flash_next_stage4_certificate_match import PrivateCertificate
from tools.flash_next_stage4_fresh_plan import FreshSourceCapture
from tools.flash_next_stage4_three_k_binding import bind_occurrences,bind_fresh_occurrences
from tools.flash_next_stage4_three_k_offline import generate_patterns,independently_verify


def fixture():
    rows=sources()
    captures=tuple(FreshSourceCapture(rank,rows[rank*4:rank*4+4],(('source','same'),)) for rank in range(8))
    types=((400,100,64),)
    patterns=generate_patterns(types,1024)
    counts=[16 if len(a)+len(b)==4 else 0 for a,b in patterns]
    proof=[]
    independently_verify(types,1024,patterns,counts,proof_out=proof)
    return captures,PrivateCertificate(types),json.loads(json.dumps(proof[0]))

class BindingTest(unittest.TestCase):
    def test_complete_mapping_and_nonserializable(self):
        captures,cert,proof=fixture()
        bound=bind_occurrences(captures,cert,proof)
        self.assertEqual((len(bound.source_packs),len(bound.aprime),len(bound.b)),(32,8,8))
        self.assertEqual(len({x for rank in bound.b for pack in rank for x in pack}),64)
        self.assertTrue(all([x for p in a for x in p]==[x for p in b for x in p]
                            for a,b in zip(bound.aprime,bound.b,strict=True)))
        self.assertNotIn('synthetic',repr(bound))
        with self.assertRaises(RuntimeError): pickle.dumps(bound)
    def test_changed_geometry_missing_duplicate_and_fingerprint_rejected(self):
        captures,cert,proof=fixture()
        bad=list(captures);bad[0]=replace(bad[0],source_fingerprints=(('source','other'),))
        with self.assertRaises(ValueError): bind_occurrences(tuple(bad),cert,proof)
        with self.assertRaises(ValueError): bind_occurrences(captures[:-1],cert,proof)
        with self.assertRaises(ValueError): bind_occurrences(captures,PrivateCertificate(((401,100,64),)),proof)
        proof['ranks'][0][0][0][0]=proof['ranks'][0][0][1][0]
        with self.assertRaises(ValueError): bind_occurrences(captures,cert,proof)
    def test_node1_requires_own_correct_ranks_and_exact_geometry(self):
        captures,cert,proof=fixture()
        node1=[]
        for capture in captures:
            rank=capture.rank+8
            packs=tuple(replace(pack,rank=rank,samples=tuple(replace(sample,rank=rank) for sample in pack.samples))
                        for pack in capture.records)
            node1.append(replace(capture,rank=rank,records=packs))
        bound=bind_fresh_occurrences(tuple(node1),node=1,proof=proof,expected_types=cert.types)
        self.assertTrue(all(8<=ident[0]<16 for rank in bound.b for pack in rank for ident in pack))
        with self.assertRaises(ValueError):bind_fresh_occurrences(captures,node=1,proof=proof,expected_types=cert.types)
        with self.assertRaises(ValueError):bind_fresh_occurrences(tuple(node1),node=1,proof=proof,expected_types=((400,100,63),))

if __name__=='__main__': unittest.main()
