import hashlib
import importlib.util
from pathlib import Path
import pytest

PATH=Path(__file__).resolve().parents[2]/'tools/flash_native4k/ga2_node_operator.py'
spec=importlib.util.spec_from_file_location('ga2_operator',PATH)
op=importlib.util.module_from_spec(spec);spec.loader.exec_module(op)

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(root,name,data):
    p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(data);return p

def make_manifest(root):
    names=sorted(p for p in root.rglob('*') if p.is_file())
    target=root/'source.sha256'
    target.write_text(''.join(f'{sha(p)}  {p.relative_to(root).as_posix()}\n' for p in names))
    return sha(target)

def fixture(tmp_path):
    bundle=tmp_path/'bundle';src=bundle/'audit/source';run=bundle/'run'
    contents={f'tools/flash_native4k/{name}':f'content:{name}\n' for name in op.SOURCES}
    contents.update({'src/qwen_sft/data.py':'source\n','configs/run.toml':'config\n'})
    for name,data in contents.items():write(src,name,data);write(run,name,data)
    for alias,name in op.ALIASES.items():write(run,alias,contents['tools/flash_native4k/'+name])
    a=make_manifest(src);b=make_manifest(run);proof=write(tmp_path,'proof.json','proof\n')
    return bundle,a,b,proof,sha(proof)

def test_bundle_binds_all_audit_scripts_aliases_and_proof(tmp_path):
    bundle,a,b,proof,p=fixture(tmp_path)
    assert op.check_bundle(bundle,a,b,proof,p)['proof_sha256']==p
    (bundle/'run/ga2_admission.py').write_text('tampered\n')
    with pytest.raises(ValueError):op.check_bundle(bundle,a,b,proof,p)

def test_different_source_even_with_new_run_manifest_is_rejected(tmp_path):
    bundle,a,b,proof,p=fixture(tmp_path)
    (bundle/'run/source.sha256').unlink()
    (bundle/'run/tools/flash_native4k/ga2_admission.py').write_text('modified\n')
    (bundle/'run/ga2_admission.py').write_text('modified\n')
    b=make_manifest(bundle/'run')
    with pytest.raises(ValueError,match='not bound'):op.check_bundle(bundle,a,b,proof,p)

def test_unmanifested_file_symlink_and_wrong_proof_rejected(tmp_path):
    bundle,a,b,proof,p=fixture(tmp_path)
    with pytest.raises(ValueError,match='proof digest'):op.check_bundle(bundle,a,b,proof,'0'*64)
    write(bundle/'run','src/qwen_sft/evil.py','evil\n')
    with pytest.raises(ValueError,match='file set'):op.check_bundle(bundle,a,b,proof,p)
    (bundle/'run/src/qwen_sft/evil.py').unlink()
    (bundle/'run/src/qwen_sft/link.py').symlink_to(bundle/'run/src/qwen_sft/data.py')
    with pytest.raises(ValueError,match='symlink'):op.check_bundle(bundle,a,b,proof,p)

def test_operator_dry_run_and_explicit_resource_guard(tmp_path,monkeypatch,capsys):
    import sys
    bundle,a,b,proof,p=fixture(tmp_path)
    args=['--bundle',str(bundle),'--source-sha',a,'--run-sha',b,'--proof',str(proof),'--proof-sha',p,
          '--session','test-session-1234567890','--created-utc','2026-01-01T00:00:00Z',
          '--node','0','--phase','ga1','--master','127.0.0.1','--port','29001',
          '--python',sys.executable,'--megatron',str(tmp_path)]
    monkeypatch.setattr(op.subprocess,'run',lambda *args,**kwargs:pytest.fail('must not launch'))
    monkeypatch.setattr(op,'runtime_info',lambda python:{'executable':str(python),'prefix':'mock'})
    assert op.main(args)==0
    assert '"training_authorization": false' in capsys.readouterr().out
    with pytest.raises(ValueError,match='resource check'):
        op.main(args+['--execute'])

def test_runtime_preserves_venv_symlink_and_rejects_base_python(tmp_path,monkeypatch):
    import json,sys
    from types import SimpleNamespace
    python=tmp_path/'venv/bin/python';python.parent.mkdir(parents=True)
    python.symlink_to(sys.executable)
    info={'executable':str(python),'prefix':str(tmp_path/'venv'),'base_prefix':'/usr',
          'torch':'test','transformers':'test','numpy':'test','pillow':'test'}
    def run(command,**kwargs):
        assert command[0]==str(python)
        assert command[0]!=str(python.resolve())
        assert kwargs['env']['CUDA_VISIBLE_DEVICES']==''
        return SimpleNamespace(stdout=json.dumps(info))
    monkeypatch.setattr(op.subprocess,'run',run)
    assert op.runtime_info(python)==info
    info['prefix']='/usr'
    with pytest.raises(ValueError,match='virtual environment'):op.runtime_info(python)
