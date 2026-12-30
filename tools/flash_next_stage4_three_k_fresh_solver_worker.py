"""Private stdio worker; never call on untrusted input or print its output."""
import json
import sys
from tools.flash_next_stage4_three_k_offline import solve


def main():
    try:
        import scipy
        if scipy.__version__!='1.16.3':raise ValueError('unsupported solver version')
        data=sys.stdin.buffer.read(100001)
        if len(data)>100000:raise ValueError('invalid input')
        doc=json.loads(data)
        if type(doc) is not dict or set(doc)!={'types'}:raise ValueError('invalid input')
        types=tuple(tuple(row) for row in doc['types'])
        proof=[]
        if solve(types,1024,seconds=25,proof_out=proof) is None or len(proof)!=1:
            raise ValueError('no verified plan')
        sys.stdout.write(json.dumps(proof[0],separators=(',',':')))
        return 0
    except BaseException:
        return 1

if __name__=='__main__':raise SystemExit(main())
