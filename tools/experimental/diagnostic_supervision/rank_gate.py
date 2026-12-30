"""Experimental torchrun rank barrier; execute the configured module after GO."""
import json,os,runpy,socket,sys
from precast_mode import expected_from_environment
EXPECTED_PYTHON='/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe/runtime-recovery-1741/venv/bin/python'
EXPECTED_PREFIX=str(__import__('pathlib').Path(EXPECTED_PYTHON).parent.parent)
if sys.executable!=EXPECTED_PYTHON or sys.prefix!=EXPECTED_PREFIX:raise SystemExit('rank interpreter mismatch')
mode=os.environ.get('QWEN_FLASH_QSA_DENSE_IMPLICIT')
if mode not in ('0','1') or mode!=os.environ.get('GUARD_EXPECTED_QSA_MODE'):raise SystemExit('rank QSA mode mismatch')
precast=expected_from_environment(os.environ,qsa_mode=mode,expected_key='GUARD_EXPECTED_QSA_PRECAST_MODE')
if os.environ.get('QWEN_FLASH_TRACE_TORCHRUN_SIGNALS')=='1':
 from rank_parent_death import bind
 bind(os.environ.get('GUARD_TORCHRUN_PID'),os.environ.get('GUARD_TORCHRUN_START'))
sock=socket.socket(socket.AF_UNIX);sock.connect(os.environ['GUARD_SOCKET'])
sock.sendall((json.dumps({'rank':int(os.environ['LOCAL_RANK']),'token':os.environ['GUARD_TOKEN'],'qsa_mode':mode,'qsa_precast_mode':precast})+'\n').encode())
if sock.makefile('rb').readline()!=b'GO\n':raise SystemExit('guard refused rank')
sock.close()
module=os.environ['GUARD_MODULE'];args=json.loads(os.environ['GUARD_MODULE_ARGS'])
if not isinstance(args,list) or not all(isinstance(x,str) for x in args):raise SystemExit('invalid argv')
sys.argv=[module,*args]
runpy.run_module(module,run_name='__main__',alter_sys=True)
