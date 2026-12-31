"""Dummy two-node CPU handshake/heartbeat only; never authorizes GPU work."""
import argparse
import json
from pathlib import Path
from tools.experimental.owner_contract_guard.node_guard import (
    PeerMonitor, authenticated_exchange, check_identity, connect_peer, private_file, read_secret)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--node',type=int,choices=(0,1),required=True)
    p.add_argument('--identity',type=Path,required=True)
    p.add_argument('--secret',type=Path,required=True)
    args=p.parse_args()
    identity=check_identity(json.loads(private_file(args.identity).read_text()))
    token=read_secret(args.secret)
    keys=('source_sha256','config_sha256','python_sha256','megatron_sha256','runtime_sha256',
          'mapping_sha256','ptxas_sha256','cuda_headers_sha256','cc_sha256')
    preflight={'status':'PASS','node':args.node,'no_checkpoint':True,'synthetic_only':True,
               'hashes':{key:identity[key] for key in keys},'final_host':{'cpu_dryrun':True}}
    with connect_peer(args.node,identity['master_addr'],identity['control_port'],timeout=90) as sock:
        authenticated_exchange(sock,token,args.node,identity,preflight)
        if not PeerMonitor(sock,token,args.node,identity).finish(True):
            raise RuntimeError('peer did not finish')
    print(json.dumps({'status':'PASS','node':args.node,
        'scope':'dummy CPU identity; no GPU or training authorization'},sort_keys=True),flush=True)


if __name__=='__main__':
    main()
