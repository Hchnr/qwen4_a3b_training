"""CPU-only config equivalence and fail-closed contract; no process launch."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / 'tools/experimental/diagnostic_supervision/native4k_guard_config.py'
spec = importlib.util.spec_from_file_location('native4k_guard_config', PATH)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class ConfigTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir='/tmp')
        root = Path(self.tmp.name).resolve()
        self.run = root / 'run'
        config = self.run / mod.CONFIG
        config.parent.mkdir(parents=True)
        config.write_text('fixture')
        self.ckpt = root / 'checkpoint'
        self.ckpt.mkdir()
        self.proof = root / 'proof'
        self.proof.write_text('fixture')
        self.kw = dict(run=self.run, output=root/'training', checkpoint=self.ckpt, proof=self.proof,
                       node=1, master='master', port=42100, steps=60,
                       environ={'QWEN_FLASH_CE_CHUNK_TOKENS':'64', 'QWEN_FLASH_FINAL_GATE_RUN_ID':'a'*32})

    def tearDown(self):
        self.tmp.cleanup()

    def test_matches_original_4k_train_node_argv(self):
        out = mod.build(**self.kw)
        self.assertEqual(out['torchrun_args'], ['--nnodes=2', '--nproc-per-node=8', '--node-rank=1',
                                              '--master-addr=master', '--master-port=42100', '--max-restarts=0'])
        self.assertEqual(out['module'], 'qwen_sft.train')
        self.assertEqual(out['module_args'], ['--config', str(self.run/mod.CONFIG), '--out', str(self.kw['output']),
                         '--native-fault-diagnostics', '--init', str(self.ckpt), '--import-proof', str(self.proof),
                         '--memory-diagnostic', '--no-checkpoint', '--stop-after-step', '60', '--diagnostic-local-output'])

    def test_rejects_invalid_diagnostic_config(self):
        for name, value in [('node', 2), ('port', 65530), ('steps', 0), ('steps', 129),
                            ('master', 'bad host'), ('proof', self.run/'missing'),
                            ('output', self.run), ('run', '/etc')]:
            with self.subTest(name=name, value=value):
                kwargs = dict(self.kw, **{name: value})
                with self.assertRaises((ValueError, FileNotFoundError)):
                    mod.build(**kwargs)
        for env in ({}, {'QWEN_FLASH_CE_CHUNK_TOKENS':'128', 'QWEN_FLASH_FINAL_GATE_RUN_ID':'a'*32},
                    {'QWEN_FLASH_CE_CHUNK_TOKENS':'64', 'QWEN_FLASH_FINAL_GATE_RUN_ID':'bad'}):
            with self.subTest(env=env), self.assertRaises(ValueError):
                mod.build(**dict(self.kw, environ=env))


if __name__ == '__main__':
    unittest.main()
