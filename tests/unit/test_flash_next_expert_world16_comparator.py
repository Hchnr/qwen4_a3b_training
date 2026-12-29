import json
import hashlib
from pathlib import Path
import subprocess
import sys

import torch

ROOT=Path(__file__).resolve().parents[2]
SCRIPT=ROOT/'tests/experimental/compare_flash_next_placement_world16.py'


def test_world16_comparator_maps_semantics_and_keeps_both_edp_replicas(tmp_path):
    perm=[15,0,14,1,13,2,12,3,11,4,10,5,9,6,8,7]
    groups=[perm[i:i+2] for i in range(0,16,2)]
    layout={'ep':8,'num_experts':16,'expert_mapping_hypothesis':
            {**{f'trunk.{i}':groups for i in range(48)},'mtp.0':groups}}
    layout_file=tmp_path/'layout.json';layout_file.write_text(json.dumps(layout))
    digest=hashlib.sha256(layout_file.read_bytes()).hexdigest()
    for mode in ('baseline','placed'):
        for rank in range(16):
            states={}
            for slot in range(2):
                semantic=(rank%8)*2+slot if mode=='baseline' else perm[(rank%8)*2+slot]
                value=torch.tensor([float(semantic + 100 * (rank//8))])
                for layer in [*(f'language_model.decoder.layers.{i}' for i in range(48)), 'mtp.decoder.layers.0']:
                    for fc in ('linear_fc1','linear_fc2'):
                        name=f'module.{layer}.mlp.experts.{fc}.weight{slot}'
                        states[name]={'grad':value,'weight':value,'master':value,'m':value,'v':value,'step':1}
            states['shared']={'grad':torch.tensor([float(rank)]),'weight':torch.tensor([float(rank)]),
                              'master':torch.tensor([float(rank)]),'m':torch.tensor([float(rank)]),
                              'v':torch.tensor([float(rank)]),'step':1}
            report={'rank':rank,'world':16,'mode':mode,'ga':2,'optimizer_step':True,'losses':[1.,2.],
                    'reported_grad_norm':2.,'route_calls':[2]*48+[4], 'placement_sha256':digest}
            torch.save({'report':report,'states':states},tmp_path/f'{mode}-rank{rank}.pt')
    result=subprocess.run([sys.executable,str(SCRIPT),str(tmp_path),str(layout_file)],
                          capture_output=True,text=True,check=True,timeout=90)
    assert json.loads(result.stdout)['status']=='PASS'
    assert json.loads((tmp_path/'comparison.json').read_text())['ranks']==16
    # Corrupt only replica 1: comparator must not conflate it with replica 0.
    path=tmp_path/'placed-rank8.pt'; data=torch.load(path,weights_only=False)
    name=next(k for k in data['states'] if '.experts.' in k)
    data['states'][name]['grad']=torch.tensor([10000.])
    torch.save(data,path)
    failure=subprocess.run([sys.executable,str(SCRIPT),str(tmp_path),str(layout_file)],
                           capture_output=True,text=True,timeout=90)
    assert failure.returncode!=0 and 'gradient tolerance failed' in failure.stderr
