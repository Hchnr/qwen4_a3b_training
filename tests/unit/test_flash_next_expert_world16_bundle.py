import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
SCRIPT=ROOT/'tests/experimental/flash_next_expert_world16_bundle.py'


def test_bundle_preflight_binds_source_layout_runtime_and_config(tmp_path):
    upstream=tmp_path/'megatron';upstream.mkdir()
    subprocess.run(['git','init','-q',str(upstream)],check=True)
    (upstream/'core.py').write_text('value = 1\n')
    subprocess.run(['git','-C',str(upstream),'add','core.py'],check=True)
    subprocess.run(['git','-C',str(upstream),'-c','user.name=Test','-c','user.email=test@example.test',
                    'commit','-qm','tiny test checkout'],check=True)
    config=tmp_path/'config.json';config.write_text('{}')
    bundle=tmp_path/'bundle'
    prepared=subprocess.run([sys.executable,str(SCRIPT),'prepare','--out',str(bundle),'--megatron',str(upstream),
                             '--hf-config',str(config)],capture_output=True,text=True,check=True,timeout=60)
    proof=json.loads(prepared.stdout)['proof_sha256']
    cmd=[sys.executable,str(bundle/'flash_next_expert_world16_bundle.py'),'verify','--bundle',str(bundle),
         '--proof-sha256',proof,'--megatron',str(upstream)]
    assert json.loads(subprocess.run(cmd,capture_output=True,text=True,check=True,timeout=60).stdout)['verified']
    (bundle/'src/qwen_sft/__init__.py').write_text('tampered\n')
    failure=subprocess.run(cmd,capture_output=True,text=True,timeout=60)
    assert failure.returncode and 'bundle files differ' in failure.stderr
