from pathlib import Path
import os,subprocess

SCRIPT=(Path(__file__).resolve().parents[2] / 'tools/flash_next_train_node.sh').read_text()
BLOCK=SCRIPT[SCRIPT.index('diagnostic_omp_threads=${QWEN_FLASH_DIAGNOSTIC_OMP_THREADS:-2}'):SCRIPT.index('export PYTHONPATH=',SCRIPT.index('diagnostic_omp_threads=${QWEN_FLASH_DIAGNOSTIC_OMP_THREADS:-2}'))]

def launch(value,stage='diagnostic',ga='4',steps='60'):
 env={'PATH':os.defpath,'stage':stage,'diagnostic_ga':ga,'diagnostic_steps':steps}
 if value is not None:env['QWEN_FLASH_DIAGNOSTIC_OMP_THREADS']=value
 return subprocess.run(['/bin/bash','-c','set -u\n'+BLOCK+'printf "%s" "$OMP_NUM_THREADS"'],env=env,capture_output=True,text=True)

def test_default_two_and_explicit_eight():
 assert launch(None).returncode==0 and launch(None).stdout=='2'
 assert launch('8').returncode==0 and launch('8').stdout=='8'

def test_invalid_and_out_of_scope_are_rejected():
 for v in ('0','4','bad'):
  assert launch(v).returncode!=0
 assert launch('8',stage='fresh').returncode!=0
 assert launch('8',ga='1').returncode!=0
 assert launch('8',steps='12').returncode!=0
