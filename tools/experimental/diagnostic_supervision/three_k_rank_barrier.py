"""Authenticate both nodes' completed local rank registration before GO."""
import hashlib,json,os,sys
from pathlib import Path
import admission
from precast_mode import expected_from_environment, parse_mode

def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
 if len(sys.argv)!=9:raise ValueError('node host port token run activity qsa precast required')
 node=int(sys.argv[1]);host=sys.argv[2];port=int(sys.argv[3]);token=bytes.fromhex(sys.argv[4]);run=Path(sys.argv[5]);activity=Path(sys.argv[6]);mode=sys.argv[7];precast=parse_mode(sys.argv[8],qsa_mode=mode)
 ga=os.environ.get('QWEN_THREE_K_GA','2')
 if ga not in ('2','4'):raise ValueError('invalid accumulation')
 ga=int(ga)
 if expected_from_environment(os.environ,qsa_mode=mode)!=precast:raise ValueError('rank barrier environment differs')
 if node not in (0,1) or mode not in ('0','1') or len(token)!=32 or not 1024<=port<=65535:raise ValueError('invalid rank barrier arguments')
 ready=json.loads((activity/'ranks-ready.json').read_text())
 if ready.get('registered')!=list(range(8)) or ready.get('qsa_mode')!=mode or ready.get('qsa_precast_mode')!=precast:raise ValueError('local rank registration incomplete or execution mode differs')
 preflight=json.loads((run/f'fresh-preflight-node{node}.json').read_text())
 identity=preflight.get('identity')
 if (preflight.get('status')!='PASS' or preflight.get('training_authorization') is not False
     or not isinstance(identity,dict) or identity.get('ga')!=ga or identity.get('mode')!='3k_single_arm_no_save_v1' or identity.get('qsa_mode')!=int(mode)
     or type(identity.get('qsa_precast_mode')) is not int or identity.get('qsa_precast_mode')!=int(precast)
     or identity.get('source_sha256')!=sha(run/'source.sha256')):raise ValueError('authenticated preflight identity differs')
 report={'status':'PASS','training_authorization':False,'node':node,
         'identity':{'phase':'world16-qsa-ranks-ready-v1','preflight_identity':identity,
                     'ga':ga,'qsa_mode':mode,'qsa_precast_mode':precast,'local_rank_count':8}}
 directory=activity/'rank-admission';directory.mkdir(mode=0o700)
 address=('0.0.0.0' if node==0 else host,port)
 timeout=float(os.environ.get('QWEN_BARRIER_TEST_TIMEOUT','30')) if os.environ.get('QWEN_BARRIER_TEST_ENABLE')=='1' else 30
 admission.run(node,address,token,report,directory,timeout=timeout)
 print('AUTHENTICATED_WORLD16_RANKS_READY')
if __name__=='__main__':main()
