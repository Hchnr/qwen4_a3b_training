"""CPU-only lifecycle checks; no CUDA, shared locks, or model data."""
import json,os,signal,subprocess,sys,tempfile,time,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
GUARD=ROOT/'tools/flash_native_pack_guard/single_guard.py'
class SingleGuardTests(unittest.TestCase):
 def test_owned_tree_cleanup(self):
  with tempfile.TemporaryDirectory(prefix='te-single-test-',dir='/tmp') as d:
   sentinel=subprocess.Popen([sys.executable,'-c','import time; time.sleep(90)'],start_new_session=True)
   try:
    for case in ('normal','fail','term','orphan'):
     out=Path(d)/case
     p=subprocess.Popen([sys.executable,str(GUARD),'--bundle','/tmp','--out',str(out),'--manifest-sha256','0'*64,'--port','45232','--scope','cpu','--node','0','--cpu-test','--case',case,'--timeout','20'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
     if case=='term':
      deadline=time.monotonic()+15
      while not (out/'ready').exists() and p.poll() is None and time.monotonic()<deadline:time.sleep(.05)
      self.assertTrue((out/'ready').exists());p.send_signal(signal.SIGTERM)
     stdout,_=p.communicate(timeout=45)
     self.assertEqual(p.returncode,0 if case=='normal' else 1,stdout.decode())
     result=json.loads((out/'guard-result.json').read_text());rescue=result['rescue']
     self.assertTrue(rescue['tree_empty_echild']);self.assertTrue(rescue['observer_alive_before_stop'])
     self.assertFalse(rescue['errors']);self.assertIsNone(sentinel.poll())
     if case=='orphan':self.assertTrue(rescue['rescued'])
   finally:
    sentinel.terminate();sentinel.wait(timeout=5)
if __name__=='__main__':unittest.main()
