"""Private certificate matching, synthetic data and tamper cases only."""
from collections import Counter
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from test_stage4_fresh_plan import sources
from tools import flash_next_stage4_certificate_match as match
from tools.flash_next_stage4_fresh_plan import FreshSourceCapture


def captures():
    rows = sources()
    return tuple(FreshSourceCapture(rank, rows[rank*4:rank*4+4], (('source','same'),)) for rank in range(8))


class CertificateMatchTest(unittest.TestCase):
    def test_exact_occurrence_match_mismatch_and_missing_fail_closed(self):
        data = captures()
        dims = Counter((sample.trace['sequence_length'], sample.trace['vision_tokens'])
                       for capture in data for pack in capture.records for sample in pack.samples)
        cert = match.PrivateCertificate(tuple((length, vision, count) for (length,vision),count in sorted(dims.items())))
        self.assertEqual(match.compare_captures(data, cert), 'matched')
        altered = match.PrivateCertificate(tuple((length + 1, vision, count) for length,vision,count in cert.types))
        self.assertEqual(match.compare_captures(data, altered), 'not_matched')
        with self.assertRaises(ValueError):
            match.compare_captures(data[:-1], cert)
        duplicated = data[:-1] + (data[0],)
        with self.assertRaises(ValueError):
            match.compare_captures(duplicated, cert)
        self.assertNotIn('400', repr(cert))

    def test_missing_tampered_certificate_and_patterns_are_rejected(self):
        with TemporaryDirectory(dir='/tmp') as temp:
            root = Path(temp)
            verify_path = Path(match.__file__).with_name('flash_next_stage4_lp_certificate_verify.py')
            contents = {'certificate.json': b'{"test":1}\n', 'patterns.json': b'[]\n',
                        'verify.py': verify_path.read_bytes()}
            hashes = {name: hashlib.sha256(value).hexdigest() for name,value in contents.items()}
            for name,value in contents.items():
                (root/name).write_bytes(value); os.chmod(root/name, 0o600)
            verdict = {'status':'PASS','occurrence_count':63,'geometry_type_count':23,'pattern_count':953,
                       'bound_numerator':2499999975,'bound_denominator':100000000,'proved_at_least_bins':25}
            with patch.object(match, '_EXPECTED', hashes), \
                 patch.object(match, 'verify_certificate', return_value=verdict), \
                 patch('json.loads', side_effect=[{'types':[[400,100,64]]}, []]):
                result = match.load_private_certificate(root)
                self.assertEqual(result.types, ((400,100,64),))
            (root/'certificate.json').write_bytes(b'{"test":2}\n')
            with patch.object(match, '_EXPECTED', hashes), self.assertRaisesRegex(ValueError,'private certificate rejected'):
                match.load_private_certificate(root)
            (root/'certificate.json').write_bytes(contents['certificate.json'])
            (root/'patterns.json').unlink()
            with patch.object(match, '_EXPECTED', hashes), self.assertRaisesRegex(ValueError,'private certificate rejected'):
                match.load_private_certificate(root)

    def test_independent_certificate_validation_rejects_tampered_dual_even_if_hashes_change(self):
        with TemporaryDirectory(dir='/tmp') as temp:
            root=Path(temp); verify_path=Path(match.__file__).with_name('flash_next_stage4_lp_certificate_verify.py')
            cert={'schema':'redacted-lp-bound-v1','scope':'historical redacted geometry only',
                  'matches_current_capture':False,'types':[[1024,0,48]],'scale':1,'weights':[1],'numerator':48}
            files={'certificate.json':json.dumps(cert).encode(), 'patterns.json':b'[[0],[0,0]]',
                   'verify.py':verify_path.read_bytes()}
            for name,value in files.items():
                (root/name).write_bytes(value);os.chmod(root/name,0o600)
            hashes={name:hashlib.sha256(value).hexdigest() for name,value in files.items()}
            with patch.object(match,'_EXPECTED',hashes), self.assertRaisesRegex(ValueError,'private certificate rejected'):
                match.load_private_certificate(root)


if __name__ == '__main__':
    unittest.main()
