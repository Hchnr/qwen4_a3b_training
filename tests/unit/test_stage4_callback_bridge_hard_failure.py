"""A dead WORLD2 peer must not yield a false successful callback update."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest


class HardFailureContract(unittest.TestCase):
    def test_torchrun_fails_and_no_recorded_rank_is_running(self):
        root = Path(__file__).resolve().parents[2]
        worker = root / 'tests/contract/stage4_callback_bridge_worker.py'
        with TemporaryDirectory() as temp:
            env = os.environ.copy()
            env.update(PYTHONPATH=os.pathsep.join((str(root / 'src'), str(root))),
                       OMP_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')
            process = subprocess.Popen([sys.executable, '-m', 'torch.distributed.run', '--standalone',
                                        '--nproc-per-node=2', str(worker), temp, 'hard-failure'],
                                       cwd=root, env=env, start_new_session=True,
                                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            try:
                stdout, stderr = process.communicate(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.communicate(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.communicate()
                self.fail('torchrun hard failure did not terminate within the bound')
            self.assertNotEqual(process.returncode, 0)
            self.assertIn('exitcode  : 71', stderr.decode(errors='replace'))
            self.assertNotIn('private-', (stdout + stderr).decode(errors='replace'))
            for rank in (0, 1):
                pidfile = Path(temp) / f'hard-pid{rank}.json'
                self.assertTrue(pidfile.exists(), f'rank {rank} failed before fault precondition')
                item = json.loads(pidfile.read_text())
                deadline = time.monotonic() + 2
                while True:
                    try:
                        stat = Path(f"/proc/{item['pid']}/stat").read_text()
                        fields = stat[stat.rfind(')') + 2:].split()
                        running = int(fields[19]) == item['start'] and fields[0] != 'Z'
                    except (OSError, ValueError, IndexError):
                        running = False
                    if not running or time.monotonic() >= deadline:
                        break
                    time.sleep(0.05)
                self.assertFalse(running, f'recorded rank {rank} remains active')
            self.assertFalse(list(Path(temp).rglob('trace.jsonl')))


if __name__ == '__main__':
    unittest.main()
