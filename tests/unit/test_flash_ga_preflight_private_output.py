"""CPU fault tests for private GA preflight evidence and fail-closed status."""
import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('flash_test_local_preflight',ROOT/'tools/experimental/diagnostic_supervision/local_preflight.py')
preflight=importlib.util.module_from_spec(spec);spec.loader.exec_module(preflight)


class PrivateGaOutputTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='ga-private-test-',dir='/tmp')
        self.base=Path(self.tmp.name).resolve();self.run=self.base/'run';self.run.mkdir()
        digest=hashlib.sha256(os.fsencode(str(self.run))).hexdigest()[:24]
        self.private=Path('/tmp')/f'.flash-ga-data-private-{digest}-node0'
        self.assertFalse(self.private.exists())
    def tearDown(self):
        shutil.rmtree(self.private,ignore_errors=True);self.tmp.cleanup()
    def check_permissions(self):
        self.assertEqual(stat.S_IMODE(self.private.stat().st_mode),0o700)
        for name in ('stdout.bin','stderr.bin','result.json'):
            self.assertEqual(stat.S_IMODE((self.private/name).stat().st_mode),0o600)
        self.assertFalse(self.private.is_relative_to(self.run))

    def test_success_preserves_complete_stdout_and_binary_stderr(self):
        script='import os;os.write(1,b"{\\"status\\":\\"PASS\\"}\\n");os.write(2,b"private-stderr\\x00\\xff")'
        result=preflight.ga_data_command([sys.executable,'-c',script],run_root=self.run,node=0)
        self.assertEqual(json.loads(result),{'status':'PASS'});self.check_permissions()
        self.assertEqual((self.private/'stdout.bin').read_bytes(),b'{"status":"PASS"}\n')
        self.assertEqual((self.private/'stderr.bin').read_bytes(),b'private-stderr\x00\xff')
        self.assertEqual(json.loads((self.private/'result.json').read_text()),
                         {'exit_code':0,'timed_out':False,'failure_kind':None})

    def test_large_both_streams_are_complete_without_pipe_deadlock(self):
        size=2*1024*1024
        script=f'import os;os.write(1,b"O"*{size});os.write(2,b"E"*{size})'
        result=preflight.ga_data_command([sys.executable,'-c',script],run_root=self.run,node=0,timeout=5)
        self.assertEqual(result,'O'*size)
        self.assertEqual((self.private/'stdout.bin').read_bytes(),b'O'*size)
        self.assertEqual((self.private/'stderr.bin').read_bytes(),b'E'*size)
        self.check_permissions()

    def test_signal_exit_code_is_recorded(self):
        script='import os,signal;os.write(2,b"before-signal");os.kill(os.getpid(),signal.SIGTERM)'
        with self.assertRaises(preflight.GaDataError) as ctx:
            preflight.ga_data_command([sys.executable,'-c',script],run_root=self.run,node=0)
        self.assertIn('exit_code=-15',str(ctx.exception))
        self.assertEqual((self.private/'stderr.bin').read_bytes(),b'before-signal')
        self.assertEqual(json.loads((self.private/'result.json').read_text())['exit_code'],-15)
        self.check_permissions()

    def test_nonzero_exit_preserves_private_output_without_exposing_it(self):
        secret='private-value-never-in-report'
        script=f'import os,sys;os.write(1,b"out-before-failure");os.write(2,{secret!r}.encode());sys.exit(7)'
        with self.assertRaises(preflight.GaDataError) as ctx:
            preflight.ga_data_command([sys.executable,'-c',script],run_root=self.run,node=0)
        self.check_permissions();self.assertIn('exit_code=7',str(ctx.exception));self.assertNotIn(secret,str(ctx.exception))
        self.assertEqual((self.private/'stdout.bin').read_bytes(),b'out-before-failure')
        self.assertEqual((self.private/'stderr.bin').read_text(),secret)
        self.assertEqual(json.loads((self.private/'result.json').read_text())['exit_code'],7)

    def test_timeout_is_killed_and_partial_output_kept(self):
        script='import os,time;os.write(1,b"before-timeout");os.write(2,b"private-timeout");time.sleep(10)'
        with self.assertRaises(preflight.GaDataError) as ctx:
            preflight.ga_data_command([sys.executable,'-c',script],run_root=self.run,node=0,timeout=.2)
        self.assertIn('timeout',str(ctx.exception));self.assertNotIn('private-timeout',str(ctx.exception))
        self.assertEqual((self.private/'stdout.bin').read_bytes(),b'before-timeout')
        self.assertEqual((self.private/'stderr.bin').read_bytes(),b'private-timeout')
        meta=json.loads((self.private/'result.json').read_text());self.assertTrue(meta['timed_out']);self.assertEqual(meta['exit_code'],-9)
        self.check_permissions()

    def test_spawn_failure_has_safe_status_and_empty_private_streams(self):
        with self.assertRaises(preflight.GaDataError) as ctx:
            preflight.ga_data_command([str(self.base/'nonexistent-executable')],run_root=self.run,node=0)
        self.assertIn('spawn_error',str(ctx.exception));self.assertNotIn(str(self.base),str(ctx.exception))
        self.assertEqual((self.private/'stdout.bin').read_bytes(),b'')
        self.assertEqual((self.private/'stderr.bin').read_bytes(),b'')
        self.assertEqual(json.loads((self.private/'result.json').read_text()),
                         {'exit_code':None,'timed_out':False,'failure_kind':'spawn_error'})
        self.check_permissions()

    def test_nonlocal_private_tmp_fails_closed(self):
        with patch.object(preflight,'filesystem_type',return_value='nfs'):
            with self.assertRaises(ValueError):
                preflight.ga_data_command([sys.executable,'-c','pass'],run_root=self.run,node=0)
        self.assertFalse(self.private.exists())

    def test_existing_private_destination_fails_closed(self):
        self.private.mkdir(mode=0o700)
        with self.assertRaises(FileExistsError):
            preflight.ga_data_command([sys.executable,'-c','pass'],run_root=self.run,node=0)

    def test_c24_launcher_stops_before_identity_or_go_when_ga_fails(self):
        original=Path('/tmp/flash-ga4-omp16-c24/locked-admit-launch.sh')
        if not original.is_file():self.skipTest('original c24 node-local launcher is unavailable')
        script=original.read_text();source_base='base=/tmp/flash-ga4-omp16-c24'
        self.assertEqual(script.count(source_base),1);self.assertIn('set -euo pipefail',script)
        self.assertIn('bash "$base/preflight-node.sh" "$node"',script)
        launcher=self.base/'locked-admit-launch.sh';launcher.write_text(script.replace(source_base,'base='+str(self.base)))
        (self.run/'preheld_gpu_locks.py').write_text('pass\n')
        (self.base/'proof-node.sh').write_text('exit 0\n')
        (self.base/'verify-identity.py').write_text("from pathlib import Path; Path('"+str(self.base/'identity-reached')+"').touch()\n")
        (self.base/'start-node.sh').write_text('touch '+str(self.base/'GO')+'\n')
        child_secret='sensitive-ga-stderr-sentinel'
        code=("import sys\nfrom pathlib import Path\n"
              "sys.path.insert(0,"+repr(str(ROOT/'tools/experimental/diagnostic_supervision'))+")\n"
              "from local_preflight import ga_data_command,GaDataError\n"
              "try:\n ga_data_command([sys.executable,'-c',"+
              repr('import sys;print('+repr(child_secret)+',file=sys.stderr);sys.exit(23)')+
              "],run_root=Path("+repr(str(self.run))+"),node=0)\n"
              "except GaDataError:\n print('GA failure, private output retained',file=sys.stderr);sys.exit(1)\n")
        (self.base/'fake-preflight.py').write_text(code)
        (self.base/'preflight-node.sh').write_text('exec '+sys.executable+' '+str(self.base/'fake-preflight.py')+'\n')
        (self.base/'launch-go-admitted-node0').touch()  # Even a pre-existing GO cannot bypass the failed preflight.
        completed=subprocess.run(['bash',str(launcher),'0'],capture_output=True,text=True,timeout=10)
        self.assertNotEqual(completed.returncode,0)
        self.assertFalse((self.base/'identity-reached').exists());self.assertFalse((self.base/'GO').exists())
        self.assertNotIn(child_secret,completed.stdout+completed.stderr)
        self.assertEqual((self.private/'stderr.bin').read_text().strip(),child_secret)
        self.assertEqual(json.loads((self.private/'result.json').read_text())['exit_code'],23)
        self.check_permissions()

    def test_main_fails_and_does_not_authorize_go_on_ga_error(self):
        audit=self.base/'audit';baseline=self.base/'baseline';initial=self.base/'initial';hf=self.base/'hf'
        for x in (audit,baseline,initial,hf):x.mkdir()
        proof=self.base/'proof.json';proof.write_text(json.dumps({'checkpoint':str(initial),'source':str(hf)}))
        secret='private-child-stderr-sentinel'
        (self.run/'ga_admission.py').write_text('import sys\nprint('+repr(secret)+',file=sys.stderr)\nsys.exit(12)\n')
        (self.run/'monitor').mkdir();output=self.run/'report.json';go=self.base/'GO'
        digest='a'*64
        args=['local_preflight.py','--run',str(self.run),'--audit',str(audit),'--baseline',str(baseline),
              '--init',str(initial),'--proof',str(proof),'--python',preflight.EXPECTED_PYTHON,
              '--hf-source',str(hf),'--session','unit','--source-sha256',digest,'--ga-source-sha256',digest,
              '--ga-node0-sha256',digest,'--ga-node1-sha256',digest,'--baseline-sha256',digest,
              '--proof-sha256',digest,'--output',str(output),'--node','0','--ga','4','--qsa-mode','1','--precast-mode','0']
        monitor=types.ModuleType('preflight')
        monitor.data_checks=lambda *a: {'status':'PASS'}
        monitor.gpu_inventory=lambda: [{'index':i,'name':'H100','memory_total_mib':80000,
                                        'memory_used_mib':0,'utilization_percent':0} for i in range(8)]
        monitor.run=lambda *a: ''
        node=types.ModuleType('node_monitor')
        node.read_scalar=lambda name: 2_000_000_000_000 if name=='memory.max' else 1_000_000_000_000
        node.read_key_values=lambda name: {'anon':1,'shmem':1,'slab_unreclaimable':1} if name=='memory.stat' else {}
        node.read_pressure=lambda name: {'full':{'avg10':0}}
        def fake_command(command,**kwargs):
            if any('environment_identity.py' in str(x) for x in command):
                return 'QWEN_ENV_IDENTITY_JSON='+json.dumps({'python_executable':preflight.EXPECTED_PYTHON})+'\n'
            if any('proof-check.py' in str(x) for x in command):
                return 'GA4 BF16 PROOF, QSA MODE, NO-SAVE MFU WINDOW AND RECIPE PREFLIGHT PASS'
            return ''
        with patch.dict(sys.modules,{'preflight':monitor,'node_monitor':node}), \
             patch.object(sys,'argv',args),patch.object(sys,'path',list(sys.path)), \
             patch.object(preflight,'sha',return_value=digest),patch.object(preflight,'validate_training_python'), \
             patch.object(preflight,'filesystem_type',return_value='overlay'),patch.object(preflight,'writable_local'), \
             patch.object(preflight,'command',side_effect=fake_command),contextlib.redirect_stdout(io.StringIO()) as printed:
            rc=preflight.main()
            if rc==0:go.touch()  # The caller may authorize GO only after exit 0.
        result=json.loads(output.read_text());self.assertEqual(rc,1);self.assertFalse(go.exists())
        self.assertEqual(result['status'],'FAIL');self.assertFalse(result['training_authorization'])
        self.assertEqual(len(result['failures']),1);self.assertIn('exit_code=12',result['failures'][0])
        self.assertNotIn(secret,output.read_text()+printed.getvalue());self.assertEqual((self.private/'stderr.bin').read_text().strip(),secret)
        self.check_permissions()


if __name__=='__main__':unittest.main()
