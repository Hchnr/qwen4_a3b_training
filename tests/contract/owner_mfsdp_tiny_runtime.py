"""Pin the actual split Python package origins for synthetic diagnostics."""
import hashlib
import json
from pathlib import Path
import subprocess

RUNTIME_PACKAGES = ('torch', 'triton', 'transformer_engine', 'transformers', 'numpy')


def digest(path):
    with Path(path).open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def package_hash(root):
    root = Path(root).resolve(strict=True)
    entries = []
    for path in root.rglob('*'):
        if '__pycache__' in path.parts or path.suffix == '.pyc':
            continue
        if path.is_symlink():
            raise ValueError('runtime package contains symlink')
        if path.is_file():
            entries.append(path)
    if not entries:
        raise ValueError('runtime package empty')
    result = hashlib.sha256()
    for path in sorted(entries):
        name = str(path.relative_to(root)).encode()
        result.update(len(name).to_bytes(4, 'big')); result.update(name)
        result.update(bytes.fromhex(digest(path)))
    return result.hexdigest()


def build_runtime_manifest(package_roots, python):
    if not isinstance(package_roots, dict) or set(package_roots) != set(RUNTIME_PACKAGES) | {'transformer_engine_torch'}:
        raise ValueError('runtime package coverage mismatch')
    packages = {}
    for name in RUNTIME_PACKAGES:
        original = Path(package_roots[name])
        if original.is_symlink() or not original.is_dir():
            raise ValueError('runtime package root missing or symbolic')
        root = original.resolve(strict=True)
        packages[name] = {'root': str(root), 'sha256': package_hash(root)}
    extension = Path(package_roots['transformer_engine_torch'])
    if extension.is_symlink() or not extension.is_file():
        raise ValueError('TE extension missing or symbolic')
    extension = extension.resolve(strict=True)
    if (not extension.is_relative_to(Path(packages['transformer_engine']['root']))
            or not extension.name.startswith('transformer_engine_torch.') or extension.suffix != '.so'):
        raise ValueError('TE extension outside bound TE package')
    return {'version': 'owner-runtime-v1', 'python_sha256': digest(Path(python).resolve(strict=True)),
            'packages': packages, 'te_extension': {'path': str(extension), 'sha256': digest(extension)}}


def validate_runtime_manifest(manifest, origins, python):
    if (not isinstance(manifest, dict) or set(manifest) != {'version', 'python_sha256', 'packages', 'te_extension'}
            or manifest['version'] != 'owner-runtime-v1' or manifest['python_sha256'] != digest(Path(python).resolve(strict=True))
            or not isinstance(manifest['packages'], dict) or set(manifest['packages']) != set(RUNTIME_PACKAGES)
            or not isinstance(origins, dict) or set(origins) != set(RUNTIME_PACKAGES) | {'transformer_engine_torch'}):
        raise ValueError('runtime manifest or origin coverage mismatch')
    hashes = {}
    for name in RUNTIME_PACKAGES:
        item = manifest['packages'][name]
        if not isinstance(item, dict) or set(item) != {'root', 'sha256'}:
            raise ValueError('invalid runtime package manifest')
        root, origin = Path(item['root']), Path(origins[name])
        if (root.is_symlink() or origin.is_symlink() or not root.is_dir() or not origin.is_file()
                or not origin.resolve(strict=True).is_relative_to(root.resolve(strict=True))
                or origin.name != '__init__.py'):
            raise ValueError('runtime module origin outside expected package')
        if package_hash(root) != item['sha256']:
            raise ValueError('runtime package changed')
        hashes[name] = item['sha256']
    extension = manifest['te_extension']
    if not isinstance(extension, dict) or set(extension) != {'path', 'sha256'}:
        raise ValueError('invalid TE extension manifest')
    path, actual = Path(extension['path']), Path(origins['transformer_engine_torch'])
    te_root = Path(manifest['packages']['transformer_engine']['root']).resolve(strict=True)
    if (path.is_symlink() or actual.is_symlink() or not path.is_file() or not actual.is_file()
            or path.resolve(strict=True) != actual.resolve(strict=True)
            or not path.resolve(strict=True).is_relative_to(te_root)
            or not path.name.startswith('transformer_engine_torch.') or path.suffix != '.so'
            or digest(path) != extension['sha256']):
        raise ValueError('TE extension origin or contents mismatch')
    hashes['transformer_engine_torch'] = extension['sha256']
    value = json.dumps(hashes, sort_keys=True, separators=(',', ':')).encode()
    return {'runtime_sha256': hashlib.sha256(value).hexdigest()}


def validate_runtime_origins(python, runtime_root, env):
    # TE registers its extension only after importing transformer_engine.pytorch.
    # Hide CUDA from this CPU-only subprocess and reject CUDA initialization.
    program = ("import importlib,json,torch; import transformer_engine.pytorch; "
               "names=['torch','triton','transformer_engine','transformers','numpy','transformer_engine_torch']; "
               "modules={n:importlib.import_module(n) for n in names}; "
               "assert not torch.cuda.is_initialized(); "
               "print(json.dumps({n:modules[n].__file__ for n in names}))")
    probe_env = dict(env, CUDA_VISIBLE_DEVICES='')
    output = subprocess.check_output([str(Path(python).absolute()), '-c', program], env=probe_env, text=True, timeout=120)
    origins = json.loads(output)
    roots = {name: str(Path(origins[name]).resolve(strict=True).parent) for name in RUNTIME_PACKAGES}
    roots['transformer_engine_torch'] = origins['transformer_engine_torch']
    manifest = build_runtime_manifest(roots, python)
    checked = validate_runtime_manifest(manifest, origins, python)
    return {'runtime_sha256': checked['runtime_sha256'], 'origins': origins, 'manifest': manifest}
