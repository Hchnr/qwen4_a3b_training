"""Build a source-bound GA4 precast experiment; never authorize training.

The c22 reference is first copied through the existing strict GA builder.  An
explicit, checksum-pinned overlay is then applied; all non-overlay files and
all GA pins remain unchanged.  The original proof and its algorithm binding
are never modified.  A candidate still requires fresh resource/preflight,
two-node admission, per-rank barrier and WORLD16 fresh replay.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil

import build_ga_attempt as base

C26_SOURCE_SHA = '9b424372fb2f8fcbdb084b1dee3ac27cb3fdba2eb62afaf9e1fa438ad9081433'
# Pinned c26 source and the independently tested precast implementation.
# None of the five fresh-replay algorithm-bound files are in this overlay.
OVERLAYS = {
 'src/qwen_sft/train.py': ('ab95e1e1e534408de695204af1b433bfd07fce56a994fee8e225eb799a32c247', 'src/qwen_sft/train.py', '6306ce9c4b69aa927b349669d5d63dce36a2a8d465e70554dd15a145b29328af'),
 'src/qwen_sft/megatron/flash_next/qsa_native.py': ('673058dab9a6699881a1472e12dbbd2ce669341dc8f721964c22701e537b8a00', 'src/qwen_sft/megatron/flash_next/qsa_native.py', 'bcae3bde78dac7e061a676c2489c496f7db6cc4774d7d47ac6cb68c6ae0b5c23'),
 'src/qwen_sft/megatron/flash_next/qsa_loss.py': ('d60d15fb6b6e247dff460dbd6d10561c16bf2c17fbb5b42d061ccda34de76452', 'src/qwen_sft/megatron/flash_next/qsa_loss.py', '6272124d3d7c8d639b55e80541b23fbd4f3ada2274a124ab859bb590abd47ed1'),
 'src/qwen_sft/megatron/flash_next/pre_wrap.py': ('d88f92777cf2053fc2044edb14ad5e18bb1a1926974b93d288fb12cdb6e90090', 'src/qwen_sft/megatron/flash_next/pre_wrap.py', 'cac8a414fb4c3d3003915afef7564259ba9cd7544cb07c7a4bf5fe21f10ee9c7'),
 'src/qwen_sft/megatron/flash_next/world_modes.py': (None, 'src/qwen_sft/megatron/flash_next/world_modes.py', '9ae9c6bc119a19607f4f0c10cfdf3d78966894433611dcc3de48e46b9ebf8004'),
 'local_preflight.py': ('c7b35a1b4c9f3c3f2f368e9ae3239e949ece1d5e2bf6207f5f55a954e4216a1d', 'tools/experimental/diagnostic_supervision/local_preflight.py', '61cb93b7bfd35be099eec4703591a7f2f10d7c83149d68c9b167eb3366a21ded'),
 'make_guard_config.py': ('8e6dc54f36430fa2d255281186d9ae538f24276a602ace1966b480168a034381', 'tools/experimental/diagnostic_supervision/make_guard_config.py', '47ab8b8f442b80c4f8152f7b3bd6adc564940fed600b182eda061e3b9540d104'),
 'runtime_guard.py': ('31c962026e94eacfb623074bc7159f5df0be28080586e9c7877c8a2ffdb1f717', 'tools/experimental/diagnostic_supervision/runtime_guard.py', 'b7b4b7534222569ea09a9c7c8fcebd13bfdafd53dcfe82d8ac0d12c1b1a88087'),
 'rank_gate.py': ('ffdb5276a4ae054e60d497a8b6543f9a000f1634678b377cab79e82f673e813b', 'tools/experimental/diagnostic_supervision/rank_gate.py', '568c5a7031b2b5956d097f17be0609711fc706c7cbbb983c7e8054f708399d8e'),
 'rank_start_barrier.py': ('5b70d608e4402f9c3f45ef551a5543895b7347fb7b98dd4c0923ed00c1cae6bc', 'tools/experimental/diagnostic_supervision/rank_start_barrier.py', 'dff13f601b73cf00626571ddc008a317d94dfe757ccbe25de735848c1fbccb59'),
 'train_node.sh': ('c24936952b9e20ed736350f8cc29818b30b59c913312b1c1cf894429ef039cac', 'tools/flash_ga4_omp/train_node.sh', '4f114a83db36d6dc7cb71a33f88947f7d17e8b706b61408682a30592f18e74e8'),
 'progress_watch.py': ('9ab370caaeecde7cf834bd240f2bd023b84bd9041201f6988a1a3177f83e38de', 'tools/experimental/diagnostic_supervision/progress_watch.py', '5720a06bdc406f65639a2027473c1d408b9df4aae25321b77da85558f6c8338d'),
 'monitor/gpu_observer.py': ('2f0f9241544fcc12d053f3c939a3b4ce3618d0dcb4349b613fc01235eec13c5f', 'tools/experimental/diagnostic_supervision/gpu_observer.py', 'a332c4212e83401ccc37f3015adbf02f50c8bde7782e6dc589cfe8c532e953cf'),
 'proof-check.py': ('f6481f268893556453b10cd087cc7d4ff9215d6c68da75a595425aaad4247467', 'tools/experimental/diagnostic_supervision/proof_check_precast.py', '8041e86fe2f5d1dc5e2c90801a885778b6d8ccd34cd6f756277518dfdb568781'),
 'launcher.py': ('4891f3e32beff348e478eec2a10fe406096bef0db8413c969b948ca98f4223f6', 'tools/experimental/diagnostic_supervision/precast_launcher.py', 'c23ae8a2718aa6d2f3f79f73049d95e637f27290b8d0d55e7ad225137d5edca1'),
 'precast_mode.py': (None, 'tools/experimental/diagnostic_supervision/precast_mode.py', 'a0afc0d0c325f2407e21aa69870510724f445d59e9f9458ebe3286d32cb4c259'),
}

def exact(text, old, new, label):
    return base.replace_exact(text, old, new, count=1, label=label)


def apply_overlay(destination, candidate_root, mode):
    destination=Path(destination);candidate_root=Path(candidate_root)
    if type(mode) is not int or mode not in (0,1):raise ValueError('explicit mode 0 or 1 required')
    if (not destination.is_absolute() or destination.resolve(strict=True)!=destination
            or not destination.is_relative_to('/tmp') or not re.fullmatch(r'flash-ga4-omp16-c[0-9]+',destination.name)):
        raise ValueError('canonical node-local attempt required')
    run=destination/'run'
    if (run/'diagnostic-peer-token').exists() or any(destination.glob('launch-go-admitted-*')) or (destination/'precast-built.json').exists():
        raise ValueError('attempt already authorized or sealed')
    if base.sha(run/'source.sha256')!=C26_SOURCE_SHA:raise ValueError('baseline source manifest differs')
    original=base.manifest_entries(run);base.validate_outer(destination);base.validate_ga_pins(destination)
    # Block both supported start entry points before inspecting or copying the
    # overlay.  A failed/interrupted installation must not run a partial tree.
    p=destination/'locked-admit-launch.sh';text=p.read_text()
    text=exact(text,'run=$base/run\n', 'run=$base/run\ntest -f "$base/precast-built.json" || { echo "precast bundle incomplete" >&2; exit 2; }\n','seal gate')
    p.write_text(text)
    p=destination/'start-node.sh';text=p.read_text()
    text=exact(text,'audit='+str(destination)+'/audit\n',
               'audit='+str(destination)+'/audit\ntest -f "$(dirname "$run")/precast-built.json" || { echo "precast bundle incomplete" >&2; exit 2; }\n','direct start seal gate')
    p.write_text(text)
    if not candidate_root.is_absolute() or candidate_root.resolve(strict=True)!=candidate_root:
        raise ValueError('canonical candidate source root required')
    for target,(old,source,new) in OVERLAYS.items():
        item=candidate_root/source
        if item.is_symlink() or not item.is_file() or base.sha(item)!=new:raise ValueError('overlay source differs: '+target)
        if original.get(target)!=old:raise ValueError('baseline file differs: '+target)
        if old is None and (run/target).exists():raise ValueError('unexpected overlay destination: '+target)
    # Validate all candidates and old pins before writing anything.
    for target,(_,source,_) in OVERLAYS.items():
        out=run/target;out.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(candidate_root/source,out)
    names=sorted(set(original)|set(OVERLAYS))
    (run/'source.sha256').write_text(''.join(base.sha(run/name)+'  '+name+'\n' for name in names))
    new_sha=base.sha(run/'source.sha256')
    for filename in ('preflight-node.sh','verify-identity.py'):
        p=destination/filename;p.write_text(exact(p.read_text(), C26_SOURCE_SHA, new_sha, filename+' source pin'))
    p=destination/'preflight-node.sh'
    p.write_text(exact(p.read_text(),'--qsa-mode 1 --output',f'--qsa-mode 1 --precast-mode {mode} --output','preflight mode'))
    p=destination/'start-node.sh';text=p.read_text()
    text=exact(text,'unset FLA_TILELANG QWEN_FLASH_DIAGNOSTIC_CPU_AFFINITY\n',
               f'unset FLA_TILELANG QWEN_FLASH_DIAGNOSTIC_CPU_AFFINITY\nexport QWEN_FLASH_QSA_PRECAST_TEACHER={mode} PYTHONOPTIMIZE=0\n','start environment')
    text=exact(text,"assert i['source_sha256']==h and i['ga']==4 and i['qsa_mode']==1",
               f"assert type(i.get('qsa_precast_mode')) is int and i['qsa_precast_mode']=={mode}\nassert i['source_sha256']==h and i['ga']==4 and i['qsa_mode']==1",'start identity')
    p.write_text(text)
    p=destination/'proof-node.sh';text=p.read_text()
    text=exact(text,'set -u -o pipefail\n',f'set -u -o pipefail\nexport QWEN_FLASH_QSA_PRECAST_TEACHER={mode} PYTHONOPTIMIZE=0\n','proof environment')
    p.write_text(text)
    p=destination/'verify-identity.py';text=p.read_text()
    text=exact(text,'import hashlib,json,sys,time\n','import hashlib,json,sys,time\nif not __debug__: raise RuntimeError("optimized Python forbidden for identity gate")\n','identity optimization')
    text=exact(text,"before=dict(old['identity']); after=dict(new['identity'])\n",
               f"before=dict(old['identity']); after=dict(new['identity'])\nassert type(after.get('qsa_precast_mode')) is int and after.pop('qsa_precast_mode')=={mode}\n",'identity mode')
    p.write_text(text)
    (destination/'outer-files.sha256').write_text(''.join(base.sha(destination/name)+'  '+name+'\n' for name in base.SCRIPTS))
    updated=base.manifest_entries(run);base.validate_outer(destination);base.validate_ga_pins(destination)
    if set(updated)!=set(original)|set(OVERLAYS):raise ValueError('unexpected manifest inventory')
    for name,digest in original.items():
        if name not in OVERLAYS and updated[name]!=digest:raise ValueError('unrelated source changed: '+name)
    for name,(_,_,digest) in OVERLAYS.items():
        if updated[name]!=digest:raise ValueError('overlay changed after copy: '+name)
    report={'status':'PREPARED_ONLY','mode':mode,'source_manifest_sha256':new_sha,
            'outer_manifest_sha256':base.sha(destination/'outer-files.sha256'),
            'fresh_replay_required':True,'training_authorization':False,'credentials_created':False,'go_created':False}
    fd=os.open(destination/'precast-built.json',os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,'w') as out:json.dump(report,out,sort_keys=True);out.write('\n');out.flush();os.fsync(out.fileno())
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--destination',type=Path,required=True);p.add_argument('--candidate-root',type=Path,required=True)
    p.add_argument('--precast-mode',type=int,choices=(0,1),required=True)
    args=p.parse_args();print(json.dumps(apply_overlay(args.destination,args.candidate_root,args.precast_mode),sort_keys=True))


if __name__=='__main__':main()
