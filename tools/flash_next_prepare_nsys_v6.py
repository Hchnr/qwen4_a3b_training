#!/usr/bin/env python3
"""Assemble a NEW node-local v6 GA4 profiler snapshot without launching it.

Only applies the pre-reviewed rank-gate, serial NVTX and short-stop changes.
The resulting snapshot still requires tiny CUDA/torchrun/guard verification,
full node admission and matched source/proof checks before it may be run.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
BASE_MANIFEST = 'd89bd61f15be95980242954f37078256ecc71d482e650c5a3694e637ddbf20a3'
BASE_SERIAL = 'e9d585069d85d882df3ba895710da01b3ee6f5194486171630cbb1ba4734cf40'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def prepare(base, out):
    base, out = Path(base), Path(out)
    if not base.is_absolute() or base.resolve(strict=True) != base or not base.is_dir():
        raise ValueError('canonical existing base required')
    if (not out.is_absolute() or not out.is_relative_to('/tmp') or out.exists()
            or out.parent.resolve(strict=True) != out.parent):
        raise ValueError('new canonical node-local /tmp output required')
    if digest(base/'source.sha256') != BASE_MANIFEST:
        raise ValueError('baseline manifest does not match pinned strict v6')
    entries = {}
    for line in (base/'source.sha256').read_text().splitlines():
        expected, sep, relative = line.partition('  ')
        part = Path(relative)
        if (not sep or len(expected) != 64 or any(c not in '0123456789abcdef' for c in expected)
                or part.is_absolute() or '..' in part.parts or relative in entries):
            raise ValueError('invalid source manifest')
        source = base / part
        if (source.is_symlink() or not source.is_file()
                or not source.resolve(strict=True).is_relative_to(base)
                or digest(source) != expected):
            raise ValueError('base source differs from manifest')
        entries[relative] = source
    serial = 'src/qwen_sft/megatron/flash_next/bucketed_cpu_adamw.py'
    if serial not in entries or digest(entries[serial]) != BASE_SERIAL:
        raise ValueError('not the expected serial optimizer source')
    if not {'rank_gate.py', 'launcher.py', 'proof-check.py'}.issubset(entries):
        raise ValueError('guard sources missing from baseline')
    out.mkdir(mode=0o700)
    try:
        for rel, source in entries.items():
            dest = out / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, dest)
        gate = out/'rank_gate.py'
        old = "if not isinstance(args,list) or not all(isinstance(x,str) for x in args):raise SystemExit('invalid argv')\nsys.argv=[module,*args]\n"
        new = "if not isinstance(args,list) or not all(isinstance(x,str) for x in args):raise SystemExit('invalid argv')\n# The rank has registered and received GO; optional profiler keeps its PID.\nfrom flash_next_nsys_post_guard import exec_if_target\nexec_if_target(module,args)\nsys.argv=[module,*args]\n"
        s = gate.read_text()
        if s.count(old) != 1:
            raise ValueError('unexpected rank gate source')
        gate.write_text(s.replace(old, new, 1))
        launcher = out/'launcher.py'
        s = launcher.read_text()
        changes = (("QWEN_FLASH_MFU_INTERVAL='1', QWEN_FLASH_MFU_WINDOW='10:59',\n"
                    "        QWEN_FLASH_MFU_SESSION=args.session)",
                    "QWEN_FLASH_MFU_INTERVAL='1')\n"
                    "    env.pop('QWEN_FLASH_MFU_WINDOW', None)\n"
                    "    env.pop('QWEN_FLASH_MFU_SESSION', None)"),
                   ("str(args.rendezvous_port), args.init, args.proof, config, token, '60']",
                    "str(args.rendezvous_port), args.init, args.proof, config, token, '16']"))
        for old, new in changes:
            if s.count(old) != 1:
                raise ValueError('unexpected launcher source')
            s = s.replace(old, new, 1)
        launcher.write_text(s)
        proof = out/'proof-check.py'
        s = proof.read_text()
        proof_changes = (
            ('stop_after_step=60, import_proof=proof', 'stop_after_step=16, import_proof=proof'),
            ('stop_iteration=60)', 'stop_iteration=16)'),
            ("    window = window_from_environment({'QWEN_FLASH_MFU_WINDOW': '10:59',\n"
             "                                      'QWEN_FLASH_MFU_SESSION': 'ga4-preflight'},\n"
             "                                     callback=callback, out=out, settings=cfg, resume_iteration=None,\n"
             "                                     diagnostic_stop_step=60)\n"
             "    callbacks = install_window_callbacks(callback, window, CallbackManager)\n",
             "    assert native.train.exit_interval == 16\n"
             "    assert window_from_environment({'QWEN_FLASH_MFU_INTERVAL': '1'}, callback=callback,\n"
             "                                   out=out, settings=cfg, resume_iteration=None,\n"
             "                                   diagnostic_stop_step=16) is None\n"
             "    callbacks = [callback]\n"),
            ('NO-SAVE MFU WINDOW AND RECIPE PREFLIGHT PASS',
             'NO-SAVE 16-STEP PROFILE RECIPE PREFLIGHT PASS'),
        )
        for old, new in proof_changes:
            if s.count(old) != 1:
                raise ValueError('unexpected proof source')
            s = s.replace(old, new, 1)
        proof.write_text(s)
        replacements = {
            serial: ROOT/serial,
            'src/qwen_sft/megatron/flash_next/adamw_nvtx.py': ROOT/'src/qwen_sft/megatron/flash_next/adamw_nvtx.py',
            'flash_next_nsys_post_guard.py': ROOT/'tools/flash_next_nsys_post_guard.py',
            'flash_next_nsys_rank_exec.py': ROOT/'tools/flash_next_nsys_rank_exec.py',
            'flash_next_nsys_capture.py': ROOT/'tools/flash_next_nsys_capture.py',
            'flash_next_nsys_sqlite_summary.py': ROOT/'tools/flash_next_nsys_sqlite_summary.py',
            'flash_next_nsys_optimizer_summary.py': ROOT/'tools/flash_next_nsys_optimizer_summary.py',
        }
        for rel, source in replacements.items():
            if rel != serial and rel in entries:
                raise ValueError('new profiling source collides with baseline')
            dest = out/rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, dest)
            entries[rel] = dest
        lines = [f'{digest(out/rel)}  {rel}\n' for rel in sorted(entries)]
        (out/'source.sha256').write_text(''.join(lines))
        return {'source_manifest_sha256': digest(out/'source.sha256'),
                'base_manifest_sha256': BASE_MANIFEST, 'entries': len(entries),
                'changed_existing': ['rank_gate.py', 'launcher.py', 'proof-check.py', serial],
                'new_entries': sorted(set(replacements)-{serial}),
                'stop_after_step': 16, 'configured_horizon': 60,
                'capture_window': 'after step 10 through step 12',
                'coordinator_mfu_window': 'DISABLED_SHORT_PROFILER_RUN',
                'status': 'PREPARED_NOT_ADMITTED_NOT_RUN'}
    except BaseException:
        # Preserve the failed artifact for inspection; never touch the base.
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('base'); p.add_argument('output')
    a = p.parse_args()
    print(json.dumps(prepare(a.base, a.output), indent=2))


if __name__ == '__main__':
    main()
