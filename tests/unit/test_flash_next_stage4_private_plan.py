import copy
import io
import json
import os
from pathlib import Path
import stat
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from tools import flash_next_stage4_private_plan as plan


def _pack(rank, slot):
    step=slot//4+1
    kind=(step-10)%6
    length=kind+1
    ordinal=(rank%8)*4+slot%4
    count=2 if ordinal < (26 if kind<3 else 20) else 1
    samples=[{'sequence_length':length,'vision_tokens':0,'supervised_tokens':1,
              'fixture_id':f'{rank}-{slot}-{i}'} for i in range(count)]
    row={field:None for field in plan.FIELDS}
    row.update(rank=rank,global_id=slot,iteration=slot+1,optimizer_step=slot+1,
               samples=samples,sequence_length=count*length,physical_sequence_length=2048,
               padding_tokens=2048-count*length,supervised_tokens=count,vision_tokens=0)
    return row


def _tar_add(archive, name, data):
    entry=tarfile.TarInfo(name);entry.size=len(data)
    archive.addfile(entry,io.BytesIO(data))


class Stage4PrivatePlanTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory(prefix='stage4-fixture-',dir='/tmp')
        cls.root=Path(cls.tmp.name)/'raw';cls.archive=Path(cls.tmp.name)/'redacted.tar.gz'
        with tarfile.open(cls.archive,'w:gz') as outer:
            for node in (0,1):
                nested=io.BytesIO()
                with tarfile.open(fileobj=nested,mode='w:gz') as inner:
                    for rank in range(node*8,node*8+8):
                        raw=[];clean=[]
                        for slot in range(240):
                            row=_pack(rank,slot)
                            red=copy.deepcopy(row)
                            red['iteration']=red['optimizer_step']=slot//4+1
                            red['input_fingerprint_sha256']=plan._fingerprint(row)
                            red['samples']=[{'sequence_length':x['sequence_length'],'vision_tokens':x['vision_tokens']} for x in row['samples']]
                            clean.append(red)
                            if slot<60:raw.append(row)
                        path=cls.root/f'node{node}/training/trace/dp_rank_{rank:05d}.jsonl'
                        path.parent.mkdir(parents=True,exist_ok=True)
                        path.write_text(''.join(json.dumps(r)+'\n' for r in raw))
                        _tar_add(inner,f'trace/dp_rank_{rank:05d}.jsonl',
                                 ''.join(json.dumps(r)+'\n' for r in clean).encode())
                _tar_add(outer,f'flash-omp8-final-redacted/node{node}.tar.gz',nested.getvalue())

    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()

    def test_fingerprint_and_geometry_negative(self):
        row=_pack(0,0);fp=plan._fingerprint(row)
        row['samples'][0]['fixture_id']='changed'
        self.assertNotEqual(fp,plan._fingerprint(row))
        with self.assertRaises(ValueError):plan._check_pack(row,1,0,1)
        row['vision_tokens']=200
        with self.assertRaises(ValueError):plan._check_pack(row,0,0,1)
        with self.assertRaises(ValueError):plan.geometry({'sequence_length':1,'vision_tokens':2})

    def test_template_boundaries_and_multiset_negative(self):
        occurrences=[{'sample':{'sequence_length':1,'vision_tokens':0}} for _ in range(58)]
        ranks=plan.assign(occurrences,plan.PLANS[0]);plan._validate_assignment(occurrences,ranks)
        wrong=copy.deepcopy(ranks);wrong[0]['B'][0][0]=wrong[0]['B'][0][1]
        with self.assertRaises(ValueError):plan._validate_assignment(occurrences,wrong)
        wrong=copy.deepcopy(ranks);wrong[0]['C'][0].reverse()
        with self.assertRaises(ValueError):plan._validate_assignment(occurrences,wrong)
        with self.assertRaises(ValueError):plan.assign(occurrences,plan.PLANS[0]+' a:123')
        too_large=copy.deepcopy(occurrences);too_large[0]['sample']['sequence_length']=4000
        with self.assertRaises(ValueError):plan.assign(too_large,plan.PLANS[0])
        with self.assertRaises(ValueError):plan.assign(occurrences,plan.PLANS[0].replace(':253',':999',1))

    def test_real_logic_synthetic_full_inputs_and_private_permissions(self):
        grouped,templates,matched=plan.read_inputs(self.root,self.archive)
        self.assertEqual(matched,960);self.assertEqual(len(templates),6)
        plans,summary=plan.build(grouped,templates,matched)
        self.assertFalse(summary['training_authorized'])
        self.assertEqual(summary['covered_steps'],list(range(10,16)))
        for node in (0,1):
            self.assertEqual([x['step'] for x in plans[node]['steps']],list(range(10,16)))
            for step in plans[node]['steps']:
                self.assertEqual(len(step['source_packs']),32)
                self.assertTrue(all(36 <= x['pack_slot'] <= 59 for x in step['source_packs']))
        self.assertEqual(summary['variants']['A_prime']['occurrences'],summary['variants']['C']['occurrences'])
        self.assertTrue(plan.audit_plans(plans,summary))
        broken=copy.deepcopy(plans)
        occurrence=broken[0]['steps'][0]['variants']['B'][0]['packs'][0][0]
        occurrence['sample']=dict(occurrence['sample'],fixture_id='changed')
        with self.assertRaisesRegex(ValueError,'content mismatch'):plan.audit_plans(broken,summary)
        broken=copy.deepcopy(plans)
        batch=broken[0]['steps'][0]['variants']['B'][0]['packs'][0]
        batch[0]=copy.deepcopy(batch[1])
        with self.assertRaisesRegex(ValueError,'multiset mismatch'):plan.audit_plans(broken,summary)
        output=plan.write_private(plans,summary)
        self.addCleanup(lambda: [p.unlink() for p in output.iterdir()] and output.rmdir())
        self.assertEqual(stat.S_IMODE(output.stat().st_mode),0o700)
        self.assertEqual({stat.S_IMODE(p.stat().st_mode) for p in output.iterdir()},{0o600})

    def test_changed_private_record_is_rejected(self):
        path=self.root/'node0/training/trace/dp_rank_00000.jsonl'
        content=path.read_text();rows=content.splitlines();row=json.loads(rows[0]);row['samples'][0]['fixture_id']='changed'
        rows[0]=json.dumps(row)
        try:
            path.write_text('\n'.join(rows)+'\n')
            with self.assertRaisesRegex(ValueError,'fingerprint mismatch'):plan.read_inputs(self.root,self.archive)
        finally:path.write_text(content)


if __name__=='__main__':unittest.main()
