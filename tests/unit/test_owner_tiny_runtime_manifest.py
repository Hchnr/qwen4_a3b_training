"""CPU-only negative contracts for a multi-root tiny runtime manifest.

These use tiny synthetic package trees and never import the real runtime.
The caller provides origins gathered in the actual TE load order.
"""
import copy
import importlib.util
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest


CONTRACT = Path(__file__).resolve().parents[1] / 'contract'
sys.path.insert(0, str(CONTRACT))
spec = importlib.util.spec_from_file_location(
    'owner_mfsdp_tiny_node_guard', CONTRACT / 'owner_mfsdp_tiny_node_guard.py')
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)

PACKAGES = ('torch', 'triton', 'transformer_engine', 'transformers', 'numpy')
EXTENSION = 'transformer_engine_torch'


class RuntimeManifestContract(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory(prefix='owner-runtime-test-')
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.python = self.base / 'python'; self.python.write_bytes(b'interpreter')
        self.roots, self.origins = {}, {}
        for index, name in enumerate(PACKAGES):
            package = self.base / f'root-{index}' / name
            package.mkdir(parents=True)
            init = package / '__init__.py'; init.write_text(f'# fake {name}\n')
            (package / 'module.py').write_text('value = 1\n')
            self.roots[name] = package
            self.origins[name] = init
        extension = self.roots['transformer_engine'] / 'transformer_engine_torch.cpython-test.so'
        extension.write_bytes(b'test-only-extension')
        self.roots[EXTENSION] = extension
        self.origins[EXTENSION] = extension

    def manifest(self):
        return guard.build_runtime_manifest(self.roots, self.python)

    def validate(self, manifest, origins=None, python=None):
        return guard.validate_runtime_manifest(manifest, origins or self.origins,
                                               python or self.python)

    def test_five_packages_separate_roots_and_packaged_te_extension_pass(self):
        manifest = self.manifest()
        json.dumps(manifest, allow_nan=False)
        self.assertIsNotNone(self.validate(manifest))

    def test_runtime_digest_is_independent_of_node_local_root_paths(self):
        first = self.validate(self.manifest())['runtime_sha256']
        replica = self.base / 'other-node'; replica.mkdir()
        roots, origins = {}, {}
        for name in PACKAGES:
            roots[name] = replica / name
            shutil.copytree(self.roots[name], roots[name])
            origins[name] = roots[name] / '__init__.py'
        roots[EXTENSION] = roots['transformer_engine'] / self.roots[EXTENSION].name
        origins[EXTENSION] = roots[EXTENSION]
        python = replica / 'python'; shutil.copyfile(self.python, python)
        second = guard.validate_runtime_manifest(guard.build_runtime_manifest(roots, python),
                                                 origins, python)['runtime_sha256']
        self.assertEqual(first, second)

    def test_venv_interpreter_symlink_is_bound_to_its_real_file(self):
        venv_bin = self.base / 'venv' / 'bin'; venv_bin.mkdir(parents=True)
        entry = venv_bin / 'python'; entry.symlink_to(self.python)
        manifest = guard.build_runtime_manifest(self.roots, entry)
        self.assertIsNotNone(self.validate(manifest, python=entry))
        self.python.write_bytes(b'modified interpreter')
        with self.assertRaises(ValueError):
            self.validate(manifest, python=entry)

    def test_missing_or_unexpected_package_rejected(self):
        for key in (*PACKAGES, EXTENSION):
            with self.subTest(key=key):
                incomplete = dict(self.roots); incomplete.pop(key)
                with self.assertRaises((ValueError, KeyError)):
                    guard.build_runtime_manifest(incomplete, self.python)
                origins = dict(self.origins); origins.pop(key)
                with self.assertRaises((ValueError, KeyError)):
                    self.validate(self.manifest(), origins)
        unknown = dict(self.roots); unknown['surprise'] = self.roots['torch']
        with self.assertRaises(ValueError):
            guard.build_runtime_manifest(unknown, self.python)

    def test_package_or_extension_changes_after_manifest_rejected(self):
        for path in (self.roots['torch'] / 'module.py', self.roots[EXTENSION], self.python):
            with self.subTest(path=path):
                manifest = self.manifest()
                original = path.read_bytes()
                try:
                    path.write_bytes(original + b'changed')
                    with self.assertRaises(ValueError):
                        self.validate(manifest)
                finally:
                    path.write_bytes(original)

    def test_missing_file_and_new_file_rejected(self):
        manifest = self.manifest()
        target = self.roots['numpy'] / 'module.py'
        contents = target.read_bytes(); target.unlink()
        with self.assertRaises(ValueError):
            self.validate(manifest)
        target.write_bytes(contents)
        (self.roots['numpy'] / 'added.py').write_text('different package contents')
        with self.assertRaises(ValueError):
            self.validate(manifest)

    def test_wrong_actual_origins_or_extension_outside_te_rejected(self):
        manifest = self.manifest()
        swapped = dict(self.origins); swapped['torch'] = self.origins['numpy']
        with self.assertRaises(ValueError):
            self.validate(manifest, swapped)
        ext = self.base / 'foreign' / 'transformer_engine_torch.cpython-test.so'
        ext.parent.mkdir(); ext.write_bytes(self.roots[EXTENSION].read_bytes())
        wrong = dict(self.roots); wrong[EXTENSION] = ext
        with self.assertRaises(ValueError):
            guard.build_runtime_manifest(wrong, self.python)
        swapped = dict(self.origins); swapped[EXTENSION] = ext
        with self.assertRaises(ValueError):
            self.validate(manifest, swapped)

    def test_symlink_inside_package_and_symlinked_origin_rejected(self):
        manifest = self.manifest()
        link = self.roots['triton'] / 'escaped.py'
        link.symlink_to(self.base / 'outside.py')
        with self.assertRaises(ValueError):
            self.validate(manifest)
        with self.assertRaises(ValueError):
            self.manifest()
        link.unlink()
        alias = self.base / 'torch-origin-alias.py'
        alias.symlink_to(self.origins['torch'])
        wrong = dict(self.origins); wrong['torch'] = alias
        with self.assertRaises(ValueError):
            self.validate(manifest, wrong)

    def test_manifest_tampering_rejected(self):
        manifest = self.manifest()
        changed = copy.deepcopy(manifest)
        changed['unexpected'] = 'not-allowed'
        with self.assertRaises(ValueError):
            self.validate(changed)


if __name__ == '__main__':
    unittest.main()
