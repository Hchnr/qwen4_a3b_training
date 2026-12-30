"""Fail-closed A/A -> A/B audit and two-rank CPU guard tests."""
from __future__ import annotations
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

ROOT=Path(__file__).resolve().parents[2]
GUARD=ROOT/'tools'/'flash_native_pack_guard'
sys.path.insert(0,str(GUARD))
import audit_phase
import outer_reaper
import pair

MANIFEST='a'*64


def fake_scope(micros):
    names=['@fsdp_root','module.module.vision_model','module.module.language_model','module.module.mtp']
    names += [f'module.module.language_model.decoder.layers.{i}' for i in range(48)]
    names += [f'fake.{i}.dense_core_attention' for i in range(13)]
    names += [f'fake.vision.{i}.core_attention' for i in range(2)]
    rows=[]
    for micro in range(micros):
        for name in names:
            i=sum(row['micro']==micro for row in rows)
            row={'micro':micro,'id':i,'parent':None if i==0 else 0,'name':name,
                 'before':'b'*64,'after':'b'*64,'changed':False}
            if name.endswith(('.dense_core_attention','.core_attention')):
                row['metadata']={'class':'fake.TEDotProductAttention','training':True,
                                 'attention_dropout':0.0,'qkv':[{}, {}, {}]}
            rows.append(row)
            if 'metadata' in row:
                rows.append({'micro':micro,'id':i+1,'parent':i,'name':name+'.fused_attention',
                             'before':'b'*64,'after':'b'*64,'changed':False})
    return rows


def fake_phase(root,mode):
    root.mkdir()
    rescue={'tree_empty_echild':True,'observer_alive_before_stop':True,'errors':[],'rescued':[]}
    (root/'guard-result.json').write_text(json.dumps({'rank_exit_codes':[0,0],'incidents':[],
        'runtime_gpu_monitor':True,'rescue':rescue,'mode':mode,'recompute':'0','prefetch':'default','rng_scope':'0'}))
    source={'manifest_sha256':MANIFEST,'probe_sha256':'b'*64,'entries':100}
    runtime={'model_config_sha256':'c'*64,'megatron_revision':'d'*40,'critical_sources':{'x':'e'*64}}
    (root/'source-preflight.json').write_text(json.dumps({'source':source,'runtime':{**runtime,'python_packages':{'torch':'fake'}}}))
    (root/'source-postflight.json').write_text(json.dumps({'source':source,'runtime':runtime}))
    names=('input_ids','labels','loss_mask','position_ids','pixel_values','image_grid_thw')
    sources=[{'physical':n,'segments':[n//2,n-n//2,96-n],'tensors':{key:'f'*64 for key in names}}
             for n in (88,80,72,64)]
    for rank in (0,1):
        for step in (1,2):
            row={'rank':rank,'world':2,'ep':1,'edp':2,'mode':mode,'step':step,'recompute':'0',
                 'prefetch':'default','rng_scope_mode':'0','rng_scope_reference':[],'rng_scope_candidate':[],
                 'rng_scope_module_types':{},'randomness_config':audit_phase.RANDOMNESS_CONFIG,
                 'failure_count':0,'failures':[],'router_count':49,'qsa_count':13,
                 'source_count':4,'limits':audit_phase.LIMITS,'checked_parameters':20,'checked_gradient_shards':10,
                 'max_allocated':1024,'max_reserved':2048,'global_counts':{'ce':5,'mtp':4,'qsa':[3]*13},
                 'gradient_coverage_reference':{'indexers':13,'groups':{k:True for k in audit_phase.GROUPS}},
                 'gradient_coverage_packed':{'indexers':13,'groups':{k:True for k in audit_phase.GROUPS}},
                 'physical_geometry':{'baseline_slots':384,'packed_slots':384,'real_tokens':304,
                        'baseline_max_segments':[44,40,36,32],'packed_max_segment':44,
                        'packed_padding_segments':[44,36]},
                 'qsa_backend_reference':[{'selection_type':'_DenseQSASelection',
                                            'main_attention_backend':'DENSE_CORE_OBSERVED'}]*52,
                 'qsa_backend_candidate':[{'selection_type':'_DenseQSASelection',
                                            'main_attention_backend':'DENSE_CORE_OBSERVED'}]*(13 if mode=='ab' else 52),
                 'source_identity':sources,'initial_weights_sha256':'1'*64,'frozen_table_sha256':'2'*64,
                 'initial_rng_sha256':{'cpu':'3'*64,'cuda':'4'*64,'tracker':{'model':'5'*64}}}
            row['vision_rotary_init']={'max_hw':2,'patches':32,'grid':[[1,2,2]]*8,
                 'output_shape':[32,8],'inv_freq_sha256':'6'*64,
                 'buffer_name':'module.module.vision_model.rotary_pos_emb.inv_freq'}
            (root/f'rank-{rank:05d}-step-{step}.json').write_text(json.dumps(row))


class PhaseAudit(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='flash-pack-audit-',dir='/tmp')
        self.root=Path(self.tmp.name);self.aa=self.root/'aa';self.ab=self.root/'ab'
        fake_phase(self.aa,'baseline_aa');fake_phase(self.ab,'ab')

    def tearDown(self):self.tmp.cleanup()

    def audit(self,path,mode):
        return audit_phase.audit(path,mode=mode,manifest=MANIFEST,recompute='0',prefetch='default')

    def test_pass_and_cross_phase_identity(self):
        a=self.audit(self.aa,'baseline_aa');b=self.audit(self.ab,'ab')
        self.assertEqual(audit_phase.compare(a,b)['status'],'PASS')
        path=self.ab/'rank-00000-step-1.json';row=json.loads(path.read_text());row['initial_weights_sha256']='9'*64
        path.write_text(json.dumps(row))
        with self.assertRaises(ValueError):self.audit(self.ab,'ab')

    def test_fail_closed_on_rank_failure_missing_step_and_observer(self):
        path=self.aa/'guard-result.json';row=json.loads(path.read_text());row['rank_exit_codes']=[0,7]
        path.write_text(json.dumps(row))
        with self.assertRaises(ValueError):self.audit(self.aa,'baseline_aa')
        row['rank_exit_codes']=[0,0];row['rescue']['observer_alive_before_stop']=False;path.write_text(json.dumps(row))
        with self.assertRaises(ValueError):self.audit(self.aa,'baseline_aa')
        row['rescue']['observer_alive_before_stop']=True;path.write_text(json.dumps(row))
        (self.aa/'rank-00001-step-2.json').unlink()
        with self.assertRaises(ValueError):self.audit(self.aa,'baseline_aa')

    def test_fail_closed_on_weak_gate_and_mutated_input(self):
        path=self.aa/'rank-00000-step-1.json';row=json.loads(path.read_text());row['limits']['grad_rel']=.1
        path.write_text(json.dumps(row))
        with self.assertRaises(ValueError):self.audit(self.aa,'baseline_aa')
        row['limits']['grad_rel']=.05;row['gradient_coverage_reference']['indexers']=12;path.write_text(json.dumps(row))
        with self.assertRaises(ValueError):self.audit(self.aa,'baseline_aa')

    def test_no_cross_phase_promotion(self):
        a=self.audit(self.aa,'baseline_aa');b=self.audit(self.ab,'ab')
        b['rank_identities'][1]['frozen_table_sha256']='9'*64
        with self.assertRaisesRegex(ValueError,'identity'):audit_phase.compare(a,b)

    def test_observer_control_requires_instrumented_candidate_and_complete_scopes(self):
        guard=self.aa/'guard-result.json';row=json.loads(guard.read_text());row['rng_scope']='1'
        guard.write_text(json.dumps(row))
        for rank in (0,1):
            for step in (1,2):
                path=self.aa/f'rank-{rank:05d}-step-{step}.json';record=json.loads(path.read_text())
                record['rng_scope_mode']='1';record['rng_scope_candidate']=fake_scope(4)
                record['rng_scope_module_types']={x['name']:('fake.TEDotProductAttention' if 'metadata' in x else 'fake.Module')
                                                  for x in record['rng_scope_candidate']}
                path.write_text(json.dumps(record))
        result=audit_phase.audit(self.aa,mode='baseline_aa',manifest=MANIFEST,recompute='0',prefetch='default',rng_scope='1')
        self.assertEqual(result['status'],'PASS')
        path=self.aa/'rank-00000-step-1.json';record=json.loads(path.read_text())
        backend=next(x for x in record['rng_scope_candidate'] if x['name'].endswith('.fused_attention'))
        parent=backend['parent'];backend['parent']=0;path.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError,'backend invocation'):
            audit_phase.audit(self.aa,mode='baseline_aa',manifest=MANIFEST,recompute='0',prefetch='default',rng_scope='1')
        backend['parent']=parent
        record['rng_scope_reference']=fake_scope(4);path.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError,'reference must be uninstrumented'):
            audit_phase.audit(self.aa,mode='baseline_aa',manifest=MANIFEST,recompute='0',prefetch='default',rng_scope='1')
        record['rng_scope_reference']=[]
        record['rng_scope_candidate']=[x for x in record['rng_scope_candidate'] if x['name']!='module.module.mtp']
        path.write_text(json.dumps(record))
        with self.assertRaises(ValueError):
            audit_phase.audit(self.aa,mode='baseline_aa',manifest=MANIFEST,recompute='0',prefetch='default',rng_scope='1')


class FakeProc:
    def __init__(self,code):self.returncode=code
    def poll(self):return self.returncode


class PairOrder(unittest.TestCase):
    def test_aa_only_forwards_observer_flag_into_guard_and_audit(self):
        with tempfile.TemporaryDirectory(prefix='flash-pack-pair-',dir='/tmp') as tmp:
            output=Path(tmp)/'pair'
            args=['pair.py','--out',str(output),'--manifest-sha256',MANIFEST,'--base-port','44529',
                  '--recompute','0','--prefetch','default','--node','1','--aa-only','--rng-scope','1']
            with mock.patch.object(sys,'argv',args),mock.patch.object(pair.verify_sources,'verify_bundle',return_value={}),\
                 mock.patch.object(pair.subprocess,'Popen',return_value=FakeProc(0)) as spawn,\
                 mock.patch.object(pair.audit_phase,'audit',return_value={'status':'PASS'}) as audit:
                self.assertEqual(pair.main(),0)
            command=spawn.call_args.args[0];index=command.index('--rng-scope')
            self.assertEqual(command[index+1],'1');self.assertEqual(audit.call_args.kwargs['rng_scope'],'1')

    def test_aa_only_never_spawns_ab_after_passing(self):
        with tempfile.TemporaryDirectory(prefix='flash-pack-pair-',dir='/tmp') as tmp:
            output=Path(tmp)/'pair'
            args=['pair.py','--out',str(output),'--manifest-sha256',MANIFEST,'--base-port','44537',
                  '--recompute','0','--prefetch','default','--node','1','--aa-only']
            with mock.patch.object(sys,'argv',args),mock.patch.object(pair.verify_sources,'verify_bundle',return_value={}),\
                 mock.patch.object(pair.subprocess,'Popen',return_value=FakeProc(0)) as spawn,\
                 mock.patch.object(pair.audit_phase,'audit',return_value={'status':'PASS'}):
                self.assertEqual(pair.main(),0)
            self.assertEqual(spawn.call_count,1)
            self.assertFalse((output/'ab').exists())
            self.assertEqual(json.loads((output/'pair-result.json').read_text())['status'],'AA_PASS')

    def test_ab_never_runs_when_aa_guard_fails(self):
        with tempfile.TemporaryDirectory(prefix='flash-pack-pair-',dir='/tmp') as tmp:
            output=Path(tmp)/'pair'
            args=['pair.py','--out',str(output),'--manifest-sha256',MANIFEST,'--base-port','44531',
                  '--recompute','0','--prefetch','default','--node','1']
            with mock.patch.object(sys,'argv',args),mock.patch.object(pair.verify_sources,'verify_bundle',return_value={}),\
                 mock.patch.object(pair.subprocess,'Popen',return_value=FakeProc(1)) as spawn:
                self.assertEqual(pair.main(),1)
            self.assertEqual(spawn.call_count,1)
            self.assertFalse((output/'ab').exists())
            self.assertEqual(json.loads((output/'pair-result.json').read_text())['status'],'INCOMPLETE')

    def test_ab_never_runs_when_aa_audit_fails(self):
        with tempfile.TemporaryDirectory(prefix='flash-pack-pair-',dir='/tmp') as tmp:
            output=Path(tmp)/'pair'
            args=['pair.py','--out',str(output),'--manifest-sha256',MANIFEST,'--base-port','44533',
                  '--recompute','0','--prefetch','default','--node','1']
            with mock.patch.object(sys,'argv',args),mock.patch.object(pair.verify_sources,'verify_bundle',return_value={}),\
                 mock.patch.object(pair.subprocess,'Popen',return_value=FakeProc(0)) as spawn,\
                 mock.patch.object(pair.audit_phase,'audit',side_effect=ValueError('missing rank')):
                self.assertEqual(pair.main(),1)
            self.assertEqual(spawn.call_count,1)
            self.assertFalse((output/'ab').exists())


class ControllerWatch(unittest.TestCase):
    def test_dead_controller_stops_owned_ranks(self):
        with tempfile.TemporaryDirectory(prefix='flash-pack-controller-',dir='/tmp') as tmp:
            output=Path(tmp)/'phase';output.mkdir()
            controller=subprocess.Popen([sys.executable,'-c','import time; time.sleep(300)'],start_new_session=True)
            guard=None
            try:
                identity=outer_reaper.stat(controller.pid)
                self.assertIsNotNone(identity)
                cmd=[sys.executable,str(GUARD/'dual_guard.py'),'--script',str(GUARD/'dual_guard_test_rank.py'),
                     '--out',str(output),'--port','44539','--timeout','30','--cpu-test','--case','term',
                     '--test-controller-watch','--controller-pid',str(controller.pid),'--controller-start',str(identity['start'])]
                guard=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
                deadline=time.monotonic()+35
                while time.monotonic()<deadline and guard.poll() is None and not all((output/f'ready-{r}').exists() for r in (0,1)):
                    time.sleep(.1)
                self.assertTrue(all((output/f'ready-{r}').exists() for r in (0,1)))
                controller.terminate();controller.wait(timeout=5)
                log=guard.communicate(timeout=30)[0]
                self.assertEqual(guard.returncode,1,log)
                row=json.loads((output/'guard-result.json').read_text())
                self.assertIn('pair controller lost',row['incidents'])
                self.assertTrue(row['rescue']['tree_empty_echild'])
            finally:
                if controller.poll() is None:controller.kill();controller.wait(timeout=5)
                if guard is not None and guard.poll() is None:guard.kill();guard.wait(timeout=5)


if __name__=='__main__':unittest.main()
