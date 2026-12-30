import hashlib
import io
import json
import os
from pathlib import Path
import pickle
import shutil
import tarfile
import unittest
from unittest.mock import patch

import tests.unit.test_flash_next_stage4_private_plan as fixtures
from tools import flash_next_stage4_private_plan as plan
from tools import flash_next_stage4_private_replay as replay
from tools.flash_next_stage4_private_replay import PrivateReplayReader


class PrivateReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.Stage4PrivatePlanTest.setUpClass()
        cls.source = fixtures.Stage4PrivatePlanTest
        cls.archive_hash = hashlib.sha256(cls.source.archive.read_bytes()).hexdigest()
        grouped, templates, matched = plan.read_inputs(cls.source.root, cls.source.archive)
        cls.documents, cls.summary = plan.build(grouped, templates, matched)

    @classmethod
    def tearDownClass(cls):
        fixtures.Stage4PrivatePlanTest.tearDownClass()

    def setUp(self):
        self.output = plan.write_private(self.documents, self.summary)

    def tearDown(self):
        shutil.rmtree(self.output)

    def reader(self, variant='B', rank=0, archive_sha256=None):
        return PrivateReplayReader(self.output, trace_root=self.source.root,
                                   redacted_archive=self.source.archive,
                                   archive_sha256=self.archive_hash if archive_sha256 is None else archive_sha256,
                                   rank=rank, variant=variant)

    def test_all_variants_and_offline_protocol(self):
        for variant, ga in [('A',4),('A_prime',4),('B',3),('C',2)]:
            reader=self.reader(variant,rank=8)
            for step in range(10,16):
                value=reader.read_step(step)
                self.assertEqual((value['step'],value['target_rank'],value['training_authorized']), (step,8,False))
                self.assertEqual(len(value['packs']),ga)
                if variant=='A':
                    self.assertTrue(all(x['origin_rank']==8 for pack in value['packs'] for x in pack))
                    self.assertEqual([pack[0]['pack_slot'] for pack in value['packs']],list(range((step-1)*4,step*4)))
            with self.assertRaises(ValueError):reader.read_step(16)
            for operation in (lambda:iter(reader),lambda:next(reader),lambda:reader.save_state(),
                              lambda:reader.restore_state({}),lambda:reader.state_dict(),
                              lambda:reader.load_state_dict({}),lambda:reader.commit_update(1),
                              lambda:pickle.dumps(reader)):
                with self.assertRaises(RuntimeError):operation()
            reader.close()
            with self.assertRaises(RuntimeError):reader.read_step(10)

    def test_coverage_and_deep_copy(self):
        reader=self.reader()
        with self.assertRaises(ValueError):reader.read_step(11)
        batch=reader.read_step(10)
        batch['packs'][0][0]['sample']['fixture_id']='local mutation'
        with self.assertRaises(ValueError):reader.read_step(10)
        again=self.reader().read_step(10)
        self.assertNotEqual(again['packs'][0][0]['sample']['fixture_id'],'local mutation')
        with self.assertRaises(ValueError):self.reader(rank=16)
        with self.assertRaises(ValueError):self.reader(variant='training')

    def test_consistent_plan_tampering_fails_authoritative_binding(self):
        path=self.output/'node0.json';document=json.loads(path.read_text());group=document['steps'][0]
        source=group['source_packs'][0];ident=(source['origin_rank'],source['pack_slot'],0)
        source['fingerprint_fields']['samples'][0]['fixture_id']='tampered'
        for ranks in group['variants'].values():
            for rank in ranks:
                for batch in rank['packs']:
                    for occ in batch:
                        if (occ['origin_rank'],occ['pack_slot'],occ['sample_slot'])==ident:
                            occ['sample']['fixture_id']='tampered'
        with path.open('w') as stream:json.dump(document,stream)
        # Existing internal audit accepts this coordinated change; independent
        # source rebuild must reject it before any occurrence is returned.
        docs={n:json.loads((self.output/f'node{n}.json').read_text()) for n in (0,1)}
        self.assertTrue(plan.audit_plans(docs,json.loads((self.output/'summary.json').read_text())))
        with self.assertRaisesRegex(ValueError,'source or plan validation failed'):self.reader()

    def test_source_change_permissions_and_symlink_fail_closed(self):
        raw=self.source.root/'node0/training/trace/dp_rank_00000.jsonl'
        before=raw.read_text();rows=before.splitlines();row=json.loads(rows[0]);row['samples'][0]['fixture_id']='changed'
        rows[0]=json.dumps(row)
        try:
            raw.write_text('\n'.join(rows)+'\n')
            with self.assertRaisesRegex(ValueError,'source or plan validation failed'):self.reader()
        finally:raw.write_text(before)
        os.chmod(self.output,0o755)
        try:
            with self.assertRaisesRegex(ValueError,'source or plan validation failed'):self.reader()
        finally:os.chmod(self.output,0o700)
        path=self.output/'node0.json';os.chmod(path,0o644)
        try:
            with self.assertRaisesRegex(ValueError,'source or plan validation failed'):self.reader()
        finally:os.chmod(path,0o600)
        backup=self.output.parent/(self.output.name+'.backup');path.rename(backup)
        path.symlink_to(backup)
        try:
            with self.assertRaisesRegex(ValueError,'source or plan validation failed'):self.reader()
        finally:path.unlink();backup.rename(path)

    def test_archive_digest_and_path_identity(self):
        with self.assertRaisesRegex(ValueError,'source or plan validation failed'):
            self.reader(archive_sha256='0'*64)
        archive=self.source.archive;backup=archive.with_suffix('.identity-backup')
        original=replay.read_inputs
        def swap_after_parse(*args,**kwargs):
            result=original(*args,**kwargs)
            archive.rename(backup);shutil.copyfile(backup,archive)
            return result
        try:
            with patch.object(replay,'read_inputs',side_effect=swap_after_parse):
                with self.assertRaisesRegex(ValueError,'source or plan validation failed'):self.reader()
        finally:
            if backup.exists():archive.unlink(missing_ok=True);backup.rename(archive)

    def test_in_place_archive_change_then_restore_is_detected(self):
        archive=self.source.archive;original=replay.read_inputs
        def change_then_restore(*args,**kwargs):
            result=original(*args,**kwargs)
            with archive.open('r+b') as stream:
                stream.seek(-1,os.SEEK_END);old=stream.read(1)
                stream.seek(-1,os.SEEK_END);stream.write(bytes([old[0]^1]));stream.flush()
                stream.seek(-1,os.SEEK_END);stream.write(old);stream.flush()
            return result
        with patch.object(replay,'read_inputs',side_effect=change_then_restore):
            with self.assertRaisesRegex(ValueError,'source or plan validation failed'):self.reader()
        self.assertEqual(hashlib.sha256(archive.read_bytes()).hexdigest(),self.archive_hash)

    def test_consistently_replaced_both_sources_rejected_by_expected_archive_digest(self):
        raw=self.source.root/'node0/training/trace/dp_rank_00000.jsonl'
        before=raw.read_text();rows=before.splitlines();record=json.loads(rows[0])
        record['samples'][0]['fixture_id']='consistent fixture change';rows[0]=json.dumps(record)
        modified_archive=self.source.archive.with_name('modified-pair.tar.gz');forged=None
        try:
            raw.write_text('\n'.join(rows)+'\n')
            with tarfile.open(self.source.archive,'r:gz') as original, tarfile.open(modified_archive,'w:gz') as out:
                for node in (0,1):
                    name=f'flash-omp8-final-redacted/node{node}.tar.gz'
                    data=original.extractfile(name).read()
                    if node==0:
                        buf=io.BytesIO()
                        with tarfile.open(fileobj=io.BytesIO(data),mode='r:gz') as inner, tarfile.open(fileobj=buf,mode='w:gz') as target:
                            for member in inner:
                                content=inner.extractfile(member).read()
                                if member.name=='trace/dp_rank_00000.jsonl':
                                    lines=content.decode().splitlines();first=json.loads(lines[0])
                                    first['input_fingerprint_sha256']=plan._fingerprint(record)
                                    lines[0]=json.dumps(first);content=('\n'.join(lines)+'\n').encode()
                                fixtures._tar_add(target,member.name,content)
                        data=buf.getvalue()
                    fixtures._tar_add(out,name,data)
            grouped,templates,matched=plan.read_inputs(self.source.root,modified_archive)
            forged_docs,forged_summary=plan.build(grouped,templates,matched)
            forged=plan.write_private(forged_docs,forged_summary)
            with self.assertRaisesRegex(ValueError,'source or plan validation failed'):
                PrivateReplayReader(forged,trace_root=self.source.root,redacted_archive=modified_archive,
                                    archive_sha256=self.archive_hash,rank=0,variant='B')
        finally:
            raw.write_text(before);modified_archive.unlink(missing_ok=True)
            if forged is not None:shutil.rmtree(forged)


if __name__=='__main__':unittest.main()
