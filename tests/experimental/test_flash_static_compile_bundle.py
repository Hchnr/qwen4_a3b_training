import hashlib
import importlib.util
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch


path = Path(__file__).parents[2] / 'tools' / 'prepare_static_compile_probe.py'
spec = importlib.util.spec_from_file_location('prepare_static_compile_probe', path)
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


class BundleTest(unittest.TestCase):
    def test_immutable_commit_and_guard_pins(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
            root = Path(tmp)
            repo, guard = root / 'repo', root / 'guard'
            repo.mkdir(); guard.mkdir()
            subprocess.run(['git', 'init', '-q', str(repo)], check=True)
            subprocess.run(['git', '-C', str(repo), 'config', 'user.name', 'test'], check=True)
            subprocess.run(['git', '-C', str(repo), 'config', 'user.email', 'test@example.invalid'], check=True)
            files = ['src/qwen_sft/__init__.py',
                     'tests/experimental/flash_static_compile_mfsdp_2k.py',
                     'tests/experimental/flash_static_compile_stream_cuda.py',
                     'tests/experimental/flash_static_compile_gate.py',
                     'tests/experimental/flash_static_compile_moe_boundary.py',
                     'tests/experimental/flash_static_compile_capture.py',
                     'tests/experimental/flash_static_compile_capture_gate.py',
                     'tests/experimental/flash_qsa_dtype_observer.py',
                     'tests/experimental/flash_qsa_dtype_compare.py',
                     'tests/experimental/flash_qsa_teacher_compare_2k.py',
                     'tests/experimental/run_flash_static_compile_mfsdp_2k.sh',
                     'tests/experimental/FLASH_NEXT_STATIC_MFSDP_GATE.md']
            for name in files:
                item = repo / name
                item.parent.mkdir(parents=True, exist_ok=True)
                item.write_text('synthetic committed source\n')
            subprocess.run(['git', '-C', str(repo), 'add', '.'], check=True)
            subprocess.run(['git', '-C', str(repo), 'commit', '-qm', 'fixture'], check=True)
            commit = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
            fake_hashes = {}
            for name in builder.GUARD_SHA:
                contents = f"PROBE_SHA = '{builder.OLD_PROBE}'\n" if name == 'verify_sources.py' else name + '\n'
                (guard / name).write_text(contents)
                fake_hashes[name] = hashlib.sha256(contents.encode()).hexdigest()
            # A dirty source file cannot silently enter the committed bundle.
            (repo / files[1]).write_text('uncommitted modification\n')
            with patch.object(builder, 'GUARD_SHA', fake_hashes):
                out = root / 'bundle'
                result = builder.prepare(repo, guard, out, commit)
                self.assertEqual((out / 'probe.py').read_text(), 'synthetic committed source\n')
                self.assertIn(result['probe_sha256'], (out / 'guard' / 'verify_sources.py').read_text())
                self.assertEqual(builder.digest(out / 'source.sha256'), result['manifest_sha256'])
                stream_out = root / 'stream-bundle'
                stream_result = builder.prepare(repo, guard, stream_out, commit, kind='stream')
                self.assertEqual(stream_result['kind'], 'stream')
                self.assertEqual((stream_out / 'kind.txt').read_text(), 'stream\n')
                capture_out = root / 'capture-bundle'
                capture_result = builder.prepare(repo, guard, capture_out, commit, kind='capture')
                self.assertEqual(capture_result['kind'], 'capture')
                self.assertEqual(capture_result['probe_sha256'], result['probe_sha256'])
                self.assertEqual((capture_out / 'kind.txt').read_text(), 'capture\n')
                with self.assertRaises(FileExistsError):
                    builder.prepare(repo, guard, out, commit)
                (guard / 'start.sh').write_text('tampered\n')
                with self.assertRaisesRegex(ValueError, 'pinned guard mismatch'):
                    builder.prepare(repo, guard, root / 'must-not-exist', commit)
                self.assertFalse((root / 'must-not-exist').exists())


if __name__ == '__main__':
    unittest.main()
