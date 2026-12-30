import io
import json
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[2] / 'tools/flash_next_omp8_sanitize_evidence.py'


def test_redacted_export_and_thread_mismatch_fail_closed():
    with tempfile.TemporaryDirectory(prefix='flash-omp-sanitize-', dir='/tmp') as directory:
        root = Path(directory)
        control, run, training = root / 'control', root / 'run', root / 'training'
        control.mkdir(); (run / 'configs').mkdir(parents=True); training.mkdir()
        config = run / 'configs/config.toml'; config.write_text('')
        (run / 'source.sha256').write_text('manifest')
        (run / 'diagnostic-node0').mkdir(); (run / 'diagnostic-node0/exit').write_text('143\n')
        (control / 'guard-config.json').write_text(json.dumps({'module_args': [
            '--out', str(training), '--config', str(config)]}))
        (control / 'supervisor.jsonl').write_text(json.dumps({'status': 'stopped', 'targets': [12345]}) + '\n')
        (control / 'progress.jsonl').write_text(json.dumps({'status': 'TARGET_EXITED', 'root': [12345, 1]}) + '\n')
        for name in ('trace', 'router_metrics', 'cpu_optimizer_events', 'flash_mfu_runtime'):
            (training / name).mkdir()
        for rank in range(8):
            sample = {'sequence_length': 2, 'grid': [[1, 2, 2]], 'vision_tokens': 1,
                      'source': 'secret-sample-id', 'index': 777}
            row = {'rank': rank, 'iteration': 1, 'global_id': 0, 'optimizer_step': 1,
                   'input_ids_hash': 'a' * 64, 'labels_hash': 'b' * 64, 'mask_hash': 'c' * 64,
                   'pixels_hash': 'd' * 64, 'grid': [[1, 2, 2]], 'segment_lengths': [2],
                   'sequence_length': 2, 'physical_sequence_length': 2, 'padding_tokens': 0,
                   'supervised_tokens': 1, 'vision_tokens': 1, 'vision_forwards': 1,
                   'source': 'secret-sample-id', 'index': 777, 'epoch': 0, 'position': 0,
                   'chunk': 0, 'samples': [sample]}
            name = f'dp_rank_{rank:05d}.jsonl'
            (training / 'trace' / name).write_text(json.dumps(row) + '\n')
            (training / 'router_metrics' / name).write_text(json.dumps({'rank': rank, 'iteration': 1}) + '\n')
            (training / 'cpu_optimizer_events' / name).write_text(json.dumps({
                'rank': rank, 'pid': 12345, 'phase': 'bucket_updates_start',
                'diagnostic_omp_requested': 2, 'diagnostic_omp_actual': 2}) + '\n')
            (training / 'flash_mfu_runtime' / f'rank{rank}.json').write_text(json.dumps({'rank': rank}))
        cmd = [sys.executable, str(SCRIPT), '--node', '0', '--control', str(control), '--expected-threads', '2']
        result = subprocess.run(cmd, capture_output=True, check=True)
        with tarfile.open(fileobj=io.BytesIO(result.stdout), mode='r:gz') as tar:
            contents = {entry.name: tar.extractfile(entry).read() for entry in tar if entry.isfile()}
        assert all(b'secret-sample-id' not in data and b'12345' not in data for data in contents.values())
        trace = json.loads(contents['trace/dp_rank_00000.jsonl'])
        assert set(trace['samples'][0]) == {'sequence_length', 'grid', 'vision_tokens'}
        assert len(trace['input_fingerprint_sha256']) == 64
        wrong = subprocess.run(cmd[:-1] + ['8'], capture_output=True, check=False)
        assert wrong.returncode != 0 and not wrong.stdout
