"""Dedicated node1 CPU capture, fresh plan, and 3K/2K refetch guard."""
import json
from tools import flash_next_stage4_certificate_match_supervisor as base
from tools.flash_next_stage4_three_k_refetch_supervisor import ThreeKProgress


def main():
    base.MatchProgress=ThreeKProgress
    base.PROBE_NAME='flash_next_stage4_three_k_node1_probe.py'
    return base.main()

if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception:
        print(json.dumps({'match':'unknown','independent_certificate_valid':False}),flush=True)
        raise SystemExit(1)
