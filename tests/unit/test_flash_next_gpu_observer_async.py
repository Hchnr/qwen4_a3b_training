"""Exercise GPU telemetry unknown without conflating it with training health."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'tools/experimental/diagnostic_supervision'


class GpuObserverAsyncTest(unittest.TestCase):
    def test_unknown_query_does_not_stop_observer_and_helper_is_reaped(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            for name in ('progress_watch.py', 'gpu_observer.py'):
                shutil.copyfile(SOURCE / name, base / name)
            (base / 'node_monitor.py').write_text('''import os,time\nfrom pathlib import Path\ndef query_gpu():\n if Path(os.environ['FAKE_HANG']).exists():\n  Path(os.environ['FAKE_PID']).write_text(str(os.getpid()))\n  time.sleep(90)\n return [dict(index=i,uuid=str(i),memory_used_mib=1,memory_total_mib=100,utilization_percent=0) for i in range(8)]\n''')
            output = base/'gpu.jsonl'; stop = base/'stop'; hang = base/'hang'; pidfile = base/'pid'
            env = dict(os.environ, FAKE_HANG=str(hang), FAKE_PID=str(pidfile))
            proc = subprocess.Popen([sys.executable, str(base/'gpu_observer.py'), '--output', str(output),
                                     '--stop-file', str(stop), '--interval-seconds', '.2'], env=env,
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                deadline = time.monotonic() + 10
                while time.monotonic() < deadline:
                    rows = [json.loads(x) for x in output.read_text().splitlines()] if output.exists() else []
                    if any(x['status']=='observing' for x in rows): break
                    if proc.poll() is not None: self.fail('observer exited before valid sample')
                    time.sleep(.1)
                else: self.fail('valid sample not produced')
                hang.touch()
                while time.monotonic() < deadline and not pidfile.exists(): time.sleep(.1)
                self.assertTrue(pidfile.exists())
                deadline = time.monotonic() + 2
                while time.monotonic() < deadline:
                    rows = [json.loads(x) for x in output.read_text().splitlines()]
                    if rows[-1]['status']=='unknown': break
                    time.sleep(.1)
                self.assertEqual(rows[-1]['status'], 'unknown')
                self.assertIsNone(proc.poll())
                helper = int(pidfile.read_text())
                proc.terminate(); proc.wait(timeout=5)
                self.assertFalse(Path('/proc',str(helper)).exists(), 'owned helper was not reaped')
            finally:
                if proc.poll() is None:
                    proc.kill(); proc.wait(timeout=5)


if __name__ == '__main__': unittest.main()
