"""Fail closed on changed, extra, or symlinked files in a local fixture bundle."""
import hashlib
from pathlib import Path

REQUIRED={'probe.py','flash_te_rng_repro_input.py','flash_rng_scope_observer.py','evidence.json',
          *('guard/'+x for x in ('single_guard.py','single_guard_test_child.py','dual_guard.py','audit_phase.py','verify_sources.py','verify_te_bundle.py','outer_reaper.py','node_monitor.py','exec_shell.py'))}
EVIDENCE='8d57a0986271c47f60eefa972f2fcfe49759542460839e086f391826820cec13'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def verify(root,manifest_sha):
 root=Path(root)
 if not root.is_absolute() or not root.is_relative_to('/tmp') or root.resolve()!=root:raise ValueError('bundle must be canonical /tmp')
 manifest=root/'source.sha256'
 if sha(manifest)!=manifest_sha:raise ValueError('manifest mismatch')
 entries={}
 for line in manifest.read_text().splitlines():
  digest,name=line.split('  ',1);p=Path(name)
  if p.is_absolute() or '..' in p.parts or name in entries or len(digest)!=64:raise ValueError('invalid manifest')
  entries[name]=digest
 if set(entries)!=REQUIRED or entries['evidence.json']!=EVIDENCE:raise ValueError('unexpected source set or evidence')
 actual={str(p.relative_to(root)) for p in root.rglob('*') if p.is_file() or p.is_symlink()}
 if actual!=REQUIRED|{'source.sha256'}:raise ValueError('extra or missing files')
 for name,digest in entries.items():
  p=root/name
  if p.resolve()!=p or not p.is_file() or sha(p)!=digest:raise ValueError('changed source: '+name)
 return {'manifest_sha256':manifest_sha,'files':entries}
