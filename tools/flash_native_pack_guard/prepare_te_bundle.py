"""Build immutable-in-practice, hashed node-local TE fixture source snapshot."""
import argparse,hashlib,shutil,sys
from pathlib import Path
sys.dont_write_bytecode=True
import verify_te_bundle
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--evidence',type=Path,required=True)
a=p.parse_args();out=a.out
if not out.is_absolute() or not out.is_relative_to('/tmp') or out.exists() or out.resolve()!=out:raise ValueError('fresh canonical /tmp only')
if verify_te_bundle.sha(a.evidence)!=verify_te_bundle.EVIDENCE:raise ValueError('wrong scoped A/A evidence')
repo=Path(__file__).resolve().parents[2];out.mkdir(mode=0o700);(out/'guard').mkdir()
for name in sorted(verify_te_bundle.REQUIRED):
 if name=='evidence.json':src=a.evidence
 elif name.startswith('guard/'):src=Path(__file__).parent/name.removeprefix('guard/')
 elif name=='probe.py':src=repo/'tools/experimental/flash_te_rng_minimal.py'
 else:src=repo/'tools/experimental'/name
 shutil.copyfile(src,out/name)
manifest=out/'source.sha256';manifest.write_text(''.join(verify_te_bundle.sha(out/n)+'  '+n+'\n' for n in sorted(verify_te_bundle.REQUIRED)))
digest=verify_te_bundle.sha(manifest);verify_te_bundle.verify(out,digest);print(digest)
