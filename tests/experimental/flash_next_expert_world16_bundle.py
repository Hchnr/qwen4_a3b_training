#!/usr/bin/env python3
"""Prepare/verify a reproducibility bundle for the synthetic EP8/EDP2 probe.

The JSON proof only binds source, tiny layout, HF *config*, runtime and pinned
checkout. It is not an HF weights/import proof or authorization to run.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
PACKAGES=('torch','transformer-engine','transformers','triton','flash-attn','fla-core')
PROBE='flash_next_placement_world16_probe.py'
COMPARE='compare_flash_next_placement_world16.py'
RUNNER='run_flash_next_expert_world16_node.sh'
COORDINATOR='run_flash_next_expert_world16_pair.sh'
SELF='flash_next_expert_world16_bundle.py'
GUARDS=('flash_next_expert_world16_guard.py','flash_next_expert_world16_pair.py',
        'expert_world16_node_monitor.py','expert_world16_outer_reaper.py')


def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def runtime():
    versions={}
    for name in PACKAGES:
        try:versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:versions[name]=None
    return {'python':'.'.join(map(str,sys.version_info[:3])), 'packages':versions}


def git_revision(root):
    revision=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()
    dirty=subprocess.check_output(['git','-C',str(root),'status','--porcelain'],text=True).strip()
    if dirty:raise ValueError('pinned Megatron checkout is not clean')
    return revision


def manifest(root):
    paths=[p for p in (root/'src/qwen_sft').rglob('*') if p.is_file()]
    paths += [root/name for name in (PROBE,COMPARE,RUNNER,COORDINATOR,SELF,*GUARDS,'layout.json')]
    if any(p.is_symlink() for p in paths):raise ValueError('bundle cannot contain symlink files')
    return {p.relative_to(root).as_posix():digest(p) for p in sorted(paths)}


def write_json(path,data):
    with path.open('x',encoding='utf-8') as f:
        json.dump(data,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())


def prepare(args):
    out=Path(args.out).resolve()
    if not out.is_relative_to(Path('/tmp').resolve()):raise ValueError('bundle must be in local /tmp')
    out.mkdir(mode=0o700,parents=False,exist_ok=False)
    try:
        shutil.copytree(ROOT/'src/qwen_sft',out/'src/qwen_sft',
                        ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        for name in (PROBE,COMPARE,RUNNER,COORDINATOR,SELF,*GUARDS):shutil.copyfile(ROOT/'tests/experimental'/name,out/name)
        perm=[15,0,14,1,13,2,12,3,11,4,10,5,9,6,8,7]
        groups=[perm[i:i+2] for i in range(0,16,2)]
        layout={'ep':8,'num_experts':16,'expert_mapping_hypothesis':
                {**{f'trunk.{i}':groups for i in range(48)},'mtp.0':groups}}
        write_json(out/'layout.json',layout)
        write_json(out/'source_manifest.json',manifest(out))
        config=Path(args.hf_config).resolve(strict=True)
        proof={'kind':'synthetic-no-hf-weights-no-checkpoint', 'world':16,'ep':8,'edp':2,
               'layers':49,'num_experts':16,'topk':10,'ga':2,'sequence_length':96,
               'dtype':'bf16','clip_grad':0.0001,'activation_recompute':True,
               'hf_config':str(config),'hf_config_sha256':digest(config),
               'megatron_revision':git_revision(Path(args.megatron)), 'runtime':runtime(),
               'layout_sha256':digest(out/'layout.json'),
               'source_manifest_sha256':digest(out/'source_manifest.json')}
        write_json(out/'synthetic_proof.json',proof)
    except BaseException:
        # Preserve the incomplete new bundle for diagnosis; it cannot pass verify.
        raise
    print(json.dumps({'bundle':str(out),'proof_sha256':digest(out/'synthetic_proof.json'),
                      'layout_sha256':proof['layout_sha256'],'config_sha256':proof['hf_config_sha256']},indent=2))


def verify(args):
    root=Path(args.bundle).resolve(strict=True)
    expected=args.proof_sha256
    if (not root.is_relative_to(Path('/tmp').resolve()) or len(expected)!=64
            or any(c not in '0123456789abcdef' for c in expected)):
        raise ValueError('local bundle and lowercase proof SHA256 required')
    if digest(root/'synthetic_proof.json')!=expected:raise ValueError('synthetic proof SHA mismatch')
    proof=json.loads((root/'synthetic_proof.json').read_text())
    if (proof['kind']!='synthetic-no-hf-weights-no-checkpoint'
            or (proof['world'],proof['ep'],proof['edp'],proof['layers'],proof['num_experts'],proof['topk'])
            !=(16,8,2,49,16,10)):
        raise ValueError('unexpected synthetic test topology')
    if (digest(root/'source_manifest.json')!=proof['source_manifest_sha256']
            or manifest(root)!=json.loads((root/'source_manifest.json').read_text())
            or digest(root/'layout.json')!=proof['layout_sha256']):
        raise ValueError('bundle files differ from the pinned manifest')
    if digest(proof['hf_config'])!=proof['hf_config_sha256']:
        raise ValueError('HF config SHA mismatch')
    if git_revision(Path(args.megatron))!=proof['megatron_revision']:
        raise ValueError('Megatron revision mismatch')
    if runtime()!=proof['runtime']:raise ValueError('runtime package versions differ')
    print(json.dumps({'verified':True,'proof_sha256':expected,'layout_sha256':proof['layout_sha256'],
                      'megatron_revision':proof['megatron_revision'],'runtime':proof['runtime']},sort_keys=True))


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    prep=sub.add_parser('prepare');prep.add_argument('--out',required=True);prep.add_argument('--megatron',required=True)
    prep.add_argument('--hf-config',default='/share-mixed/project/eai_pwm/models/Qwen3.8-Flash-Next--de4b8e4/config.json')
    val=sub.add_parser('verify');val.add_argument('--bundle',required=True);val.add_argument('--proof-sha256',required=True)
    val.add_argument('--megatron',required=True)
    args=p.parse_args();prepare(args) if args.command=='prepare' else verify(args)
if __name__=='__main__':main()
