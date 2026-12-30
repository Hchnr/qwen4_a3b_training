"""Create a source-hashed standalone bundle in a fresh local path."""
import hashlib
from pathlib import Path
import shutil
import sys

here=Path(__file__).resolve().parent
repo=here.parents[2]
out=Path(sys.argv[1])
out.mkdir(mode=0o700)
def ignored(_dir,names):
    return {n for n in names if n == '__pycache__' or n.endswith('.pyc')}
shutil.copytree(repo/'src',out/'src',ignore=ignored)
for p in (here/'src').iterdir():
    if p.is_file() and p.suffix=='.py':
        shutil.copyfile(p,out/'src'/p.name)
shutil.copytree(here/'guard',out/'guard',ignore=ignored)
for p in ('probe.py','compare.py','cpu_contract.py','cpu_config_contract.py','cpu_model_observer_contract.py'):
    shutil.copyfile(here/p,out/p)
probe_sha=hashlib.sha256((out/'probe.py').read_bytes()).hexdigest()
p=out/'guard/verify_sources.py'
s=p.read_text()
start=s.index("PROBE_SHA = '")+len("PROBE_SHA = '")
end=s.index("'",start)
p.write_text(s[:start]+probe_sha+s[end:])
paths=sorted(p for p in out.rglob('*') if p.is_file())
with (out/'source.sha256').open('w') as f:
    for p in paths:
        f.write(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(out))+'\n')
print('probe_sha256='+probe_sha)
print('manifest_sha256='+hashlib.sha256((out/'source.sha256').read_bytes()).hexdigest())
