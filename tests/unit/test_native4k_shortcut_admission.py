import hashlib
import importlib.util
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('native4k_gate', ROOT / 'tools/flash_native4k/native4k_admission.py')
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


class SourceIdentityTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='native4k-ce-gate-', dir='/tmp')
        self.addCleanup(self.tmp.cleanup)
        source = Path(self.tmp.name) / 'audit' / 'source'
        self.target = Path(self.tmp.name) / 'target'
        for root in (source, self.target):
            shutil.copytree(ROOT / 'configs', root / 'configs')
            shutil.copytree(ROOT / 'src/qwen_sft', root / 'src/qwen_sft', ignore=shutil.ignore_patterns('__pycache__'))
            (root / 'tools/flash_native4k').mkdir(parents=True)
            shutil.copy2(ROOT / 'tools/flash_native4k/audit_data.py', root / 'tools/flash_native4k/audit_data.py')
        for rel in ('src/qwen_sft/megatron/flash_next/vl_model.py', 'src/qwen_sft/train.py',
                    'src/qwen_sft/megatron/provider.py', 'src/qwen_sft/megatron/flash_next/builder.py',
                    'src/qwen_sft/megatron/flash_next/qsa_attention.py',
                    'src/qwen_sft/megatron/flash_next/update_batch.py'):
            (source / rel).write_bytes(subprocess.check_output(['git', 'show', f'ff943fe:{rel}'], cwd=ROOT))
        (source / 'src/qwen_sft/megatron/flash_next/chunked_ce.py').unlink()
        entries = sorted(p for p in source.rglob('*') if p.is_file())
        manifest = source / 'source.sha256'
        manifest.write_text(''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(source)}\n' for p in entries))
        self.audit, self.sha = source.parent, hashlib.sha256(manifest.read_bytes()).hexdigest()

    def test_exact_candidate(self):
        gate.verify_source(self.audit, self.target, self.sha)

    def test_rejects_unapproved_changes(self):
        paths = {'config': 'configs/run/flash_next_16gpu_native4k_ga1_diagnostic.toml',
                 'data': 'src/qwen_sft/data/action58.py', 'train': 'src/qwen_sft/train.py',
                 'vl': 'src/qwen_sft/megatron/flash_next/vl_model.py',
                 'ce': 'src/qwen_sft/megatron/flash_next/chunked_ce.py',
                 'provider': 'src/qwen_sft/megatron/provider.py',
                 'builder': 'src/qwen_sft/megatron/flash_next/builder.py',
                 'attention': 'src/qwen_sft/megatron/flash_next/qsa_attention.py',
                 'staging': 'src/qwen_sft/megatron/flash_next/update_batch.py'}
        original = self.target
        for name in (*paths, 'extra', 'missing', 'symlink'):
            with self.subTest(name=name):
                target = original.parent / f'target-{name}'
                shutil.copytree(original, target)
                if name in paths:
                    path = target / paths[name]
                    path.write_bytes(path.read_bytes() + b'\n# tampered\n')
                elif name == 'extra':
                    (target / 'src/qwen_sft/megatron/flash_next/unexpected.py').write_text('x=1\n')
                else:
                    path = target / paths['ce']
                    path.unlink()
                    if name == 'symlink':
                        path.symlink_to(ROOT / paths['ce'])
                with self.assertRaises(ValueError):
                    gate.verify_source(self.audit, target, self.sha)


if __name__ == '__main__':
    unittest.main()
