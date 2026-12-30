import importlib.util
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
PATH=ROOT/'tests/experimental/flash_next_expert_world16_pair.py'
spec=importlib.util.spec_from_file_location('expert_world16_pair',PATH)
pair=importlib.util.module_from_spec(spec);spec.loader.exec_module(pair)
GUARD=ROOT/'tests/experimental/flash_next_expert_world16_guard.py'


class LocalNode:
    def __init__(self,index,root,session,script):
        self.index=index;self.phase='baseline';self.session=session;self.bundle=str(root/f'node{index}')
        Path(self.bundle).mkdir();(Path(self.bundle)/'layout.json').write_text('{}')
        self.phase_dir=f'{self.bundle}/node{index}_baseline';self.script=Path(self.bundle)/'test.py'
        self.script.write_text(script);self.process=None
    def read(self,path):
        p=Path(path);return p.read_text() if p.is_file() else None
    def marker(self,name,contents,replace=False):
        p=Path(self.phase_dir)/name
        if not replace and p.exists():raise ValueError('duplicate marker')
        p.write_text(contents)
    def start(self,proof,address,port):
        cmd=[sys.executable,str(GUARD),'--bundle',self.bundle,'--proof-sha256',proof,
             '--node',str(self.index),'--phase',self.phase,'--session',self.session,
             '--master-addr',address,'--port',str(port),'--timeout','20',
             '--cpu-test','--test-script',str(self.script)]
        self.process=subprocess.Popen(cmd,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    def close(self):pass


def test_both_nodes_require_ready_and_exit_success(tmp_path):
    session='1'*32
    nodes=[LocalNode(i,tmp_path,session,'print("complete")\n') for i in range(2)]
    result=pair.coordinate(nodes,session,'0'*64,'127.0.0.1',29501,startup=10,runtime=20,peer_grace=5,allow_cpu_test=True)
    assert result['success'] and result['node_ssh_exits']==[0,0]
    for node in nodes:
        assert Path(node.phase_dir,'READY').read_text()==session+'\n'
        assert Path(node.phase_dir,'GO').read_text()==session+'\n'
        assert json.loads(Path(node.phase_dir,'guard-result.json').read_text())['rescue']['tree_empty_echild']


def test_one_node_failure_aborts_other_and_cannot_report_success(tmp_path):
    session='2'*32
    nodes=[LocalNode(0,tmp_path,session,'raise SystemExit(13)\n'),
           LocalNode(1,tmp_path,session,'import time\ntime.sleep(120)\n')]
    result=pair.coordinate(nodes,session,'0'*64,'127.0.0.1',29501,startup=10,runtime=20,peer_grace=5,allow_cpu_test=True)
    assert not result['success'] and any('node failure' in x for x in result['incidents'])
    assert all(n.process.poll() is not None for n in nodes)
    assert any('peer/coordinator abort' in s for s in result['node_results'][1]['incidents'])


def test_cpu_simulation_cannot_claim_production_phase_success(tmp_path):
    session='3'*32
    nodes=[LocalNode(i,tmp_path,session,'print("complete")\n') for i in range(2)]
    result=pair.coordinate(nodes,session,'0'*64,'127.0.0.1',29501,startup=10,runtime=20,peer_grace=5)
    assert not result['success'] and result['node_ssh_exits']==[0,0]
    assert len([x for x in result['incidents'] if 'guard did not prove' in x])==2
