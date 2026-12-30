"""Compare two independently launched BF16 MFSDP tiny observation arms."""
import argparse
import json
from pathlib import Path

import torch


def compare_rank(a, b, rank):
    ra=json.loads((a/f'rank-{rank}.json').read_text())
    rb=json.loads((b/f'rank-{rank}.json').read_text())
    ga=torch.load(a/f'rank-{rank}-gradients.pt',map_location='cpu',weights_only=True)
    gb=torch.load(b/f'rank-{rank}-gradients.pt',map_location='cpu',weights_only=True)
    same_keys=ga.keys()==gb.keys()
    mismatch=[name for name in sorted(ga.keys() & gb.keys()) if not torch.equal(ga[name],gb[name])]
    if not same_keys:
        mismatch.extend('only_a:'+k for k in sorted(ga.keys()-gb.keys()))
        mismatch.extend('only_b:'+k for k in sorted(gb.keys()-ga.keys()))
    fields=('weights_sha256','inputs_sha256','torch_tf32_matmul','torch_float32_matmul_precision',
            'tf32_env','qsa_dense_implicit','qsa','loss','gradient_tensors','sharded_parameters','module_hashes')
    equal={name:ra[name]==rb[name] for name in fields}
    return {'rank':rank,'metadata_equal':equal,'all_gradients_bitwise_equal':not mismatch,
            'gradient_mismatches':mismatch,'gradient_count_a':len(ga),'gradient_count_b':len(gb),
            'pass':all(equal.values()) and not mismatch}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('a',type=Path);parser.add_argument('b',type=Path)
    args=parser.parse_args()
    reports=[compare_rank(args.a,args.b,rank) for rank in range(2)]
    print(json.dumps({'status':'PASS' if all(x['pass'] for x in reports) else 'FAIL',
                      'ranks':reports,'scope':'instrumented synthetic tiny A/A; not MFU'},indent=2))
    if not all(x['pass'] for x in reports): raise SystemExit(1)


if __name__=='__main__': main()
