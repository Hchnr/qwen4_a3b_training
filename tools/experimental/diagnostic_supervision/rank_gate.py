"""Experimental torchrun rank barrier; execute the configured module after GO."""
import json,os,runpy,socket,sys
EXPECTED_PYTHON='/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe/runtime-recovery-1741/venv/bin/python'
EXPECTED_PREFIX=str(__import__('pathlib').Path(EXPECTED_PYTHON).parent.parent)
if sys.executable!=EXPECTED_PYTHON or sys.prefix!=EXPECTED_PREFIX:raise SystemExit('rank interpreter mismatch')
expected=os.environ.get('GUARD_EXPECTED_QSA_MODE')
if expected=='native4k-ce64':
 if os.environ.get('QWEN_FLASH_CE_CHUNK_TOKENS')!='64' or not os.environ.get('QWEN_FLASH_FINAL_GATE_RUN_ID'):
  raise SystemExit('rank native 4K final diagnostic identity mismatch')
 mode=expected
else:
 mode=os.environ.get('QWEN_FLASH_QSA_DENSE_IMPLICIT')
 if mode not in ('0','1') or mode!=expected:raise SystemExit('rank QSA mode mismatch')
sock=socket.socket(socket.AF_UNIX);sock.connect(os.environ['GUARD_SOCKET'])
sock.sendall((json.dumps({'rank':int(os.environ['LOCAL_RANK']),'token':os.environ['GUARD_TOKEN'],'qsa_mode':mode})+'\n').encode())
if sock.makefile('rb').readline()!=b'GO\n':raise SystemExit('guard refused rank')
sock.close()
module=os.environ['GUARD_MODULE'];args=json.loads(os.environ['GUARD_MODULE_ARGS'])
if not isinstance(args,list) or not all(isinstance(x,str) for x in args):raise SystemExit('invalid argv')
sys.argv=[module,*args]
runpy.run_module(module,run_name='__main__',alter_sys=True)
