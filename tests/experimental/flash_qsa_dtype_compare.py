"""Compare two independently launched BF16 MFSDP tiny observation arms."""
import argparse
import json
from pathlib import Path

import torch


def bitwise_equal(a,b):
    return (a.dtype==b.dtype and a.shape==b.shape and
            torch.equal(a.contiguous().reshape(-1).view(torch.uint8),
                        b.contiguous().reshape(-1).view(torch.uint8)))


def compare_tensor_dicts(a,b):
    names_a,names_b=set(a),set(b)
    mismatch=[name for name in sorted(names_a & names_b) if not bitwise_equal(a[name],b[name])]
    mismatch.extend('only_a:'+k for k in sorted(names_a-names_b))
    mismatch.extend('only_b:'+k for k in sorted(names_b-names_a))
    return mismatch


def compare_rank(a, b, rank):
    ra=json.loads((a/f'rank-{rank}.json').read_text())
    rb=json.loads((b/f'rank-{rank}.json').read_text())
    ga=torch.load(a/f'rank-{rank}-gradients.pt',map_location='cpu',weights_only=True)
    gb=torch.load(b/f'rank-{rank}-gradients.pt',map_location='cpu',weights_only=True)
    la=torch.load(a/f'rank-{rank}-loss-tensors.pt',map_location='cpu',weights_only=True)
    lb=torch.load(b/f'rank-{rank}-loss-tensors.pt',map_location='cpu',weights_only=True)
    mismatch=compare_tensor_dicts(ga,gb)
    loss_mismatch=compare_tensor_dicts(la,lb)
    fields=('weights_sha256','inputs_sha256','torch_tf32_matmul','torch_float32_matmul_precision',
            'tf32_env','qsa_dense_implicit','qsa','loss','gradient_tensors','sharded_parameters','module_hashes')
    equal={name:ra[name]==rb[name] for name in fields}
    return {'rank':rank,'metadata_equal':equal,'all_gradients_bitwise_equal':not mismatch,
            'gradient_mismatches':mismatch,'all_losses_bitwise_equal':not loss_mismatch,
            'loss_mismatches':loss_mismatch,'gradient_count_a':len(ga),'gradient_count_b':len(gb),
            'pass':all(equal.values()) and not mismatch and not loss_mismatch}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('a',type=Path);parser.add_argument('b',type=Path)
    args=parser.parse_args()
    reports=[compare_rank(args.a,args.b,rank) for rank in range(2)]
    print(json.dumps({'status':'PASS' if all(x['pass'] for x in reports) else 'FAIL',
                      'ranks':reports,'scope':'instrumented synthetic tiny A/A; not MFU'},indent=2))
    if not all(x['pass'] for x in reports): raise SystemExit(1)


if __name__=='__main__': main()
