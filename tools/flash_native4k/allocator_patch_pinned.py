"""Verify and inject exactly one isolated pinned finalize_model_grads call."""
import hashlib
from pathlib import Path
import types

PINNED = 'bed6e8bfde238af8fbd9056ac995dc5e82e27eeeb6848440e145b95b082a14b5'
OLD = '        torch.distributed.all_reduce(num_tokens, group=dp_cp_group)\n'
NEW = '        _experimental_boundary(num_tokens, dp_cp_group, pg_collection)\n'

def isolated_function(module, boundary):
    source = Path(module.__file__).read_bytes()
    if hashlib.sha256(source).hexdigest() != PINNED:
        raise ValueError('pinned finalize source mismatch')
    text = source.decode('utf-8')
    if text.count(OLD) != 1:
        raise ValueError('expected unique token all-reduce call')
    namespace = types.ModuleType(module.__name__ + '_isolated_boundary')
    namespace.__package__ = module.__package__
    namespace.__file__ = module.__file__
    exec(compile(text.replace(OLD, NEW, 1), module.__file__ + ':isolated', 'exec'), namespace.__dict__)
    namespace.__dict__['_experimental_boundary'] = boundary
    return namespace.finalize_model_grads
