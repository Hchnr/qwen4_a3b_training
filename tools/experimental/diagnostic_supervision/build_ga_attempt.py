"""Build one isolated GA diagnostic attempt without modifying opaque hashes.

This is a constrained node-local research builder, not a training launcher.
It copies a manifest-verified template and explicitly pinned diagnostic
components, renders only full path/session/port tokens, and verifies the GA
pin chain before and after construction.  It never creates credentials or GO.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil


SCRIPTS=('launch-supervisor-node.sh','locked-admit-launch.sh','start-node.sh',
         'proof-node.sh','preflight-node.sh','verify-identity.py')
COMPONENT_SHA={
 'local_preflight.py':'c7b35a1b4c9f3c3f2f368e9ae3239e949ece1d5e2bf6207f5f55a954e4216a1d',
 'ssh_peer_worker.py':'839a91e47a0d950790afa8fd5774e9d6da8e97c50067db5294a8fa6b10f7891a',
 'signal_sender_snapshot.py':'2a89b15d91d4aa2952347e406bc0163b813f32b8d1dc9f3915a2547d05a01a85',
 'ssh_peer_async.py':'49a3334a53ef839762e276eedcd8bc2c4de68c46e1c3e8976c1851439e0920ef',
}
TEMPLATE_SOURCE_SHA='ea7b4f54daeb2935d8544c6ded8758e32238671f2ee7593868b1040dd028e2a9'
TEMPLATE_OUTER_SHA='fad864678000bcf2939bcdec2c44d261d27c84a04ff53c3446c72000ab9e86e2'
TEMPLATE_REFERENCE_SHA=('115d8cec4171b49ae281511460add84b3c16d279a5599fa54e20b38961bf9866',
                        '027b8403bf80baf7b33ca46261e94cfa1904158f2c4d30cdd24d1313fb334e60')
GA_PIN_SHA={
 'source.sha256':'685a8c16a2dc0ee4f5e23420dcce72477a09b69c4d3402942cc410890d391eb2',
 'node0-manifest.sha256':'50698765c25be89e0dc239606efa408c8a924c40b072413bf61ec25deea38c75',
 'node1-manifest.sha256':'c95581be049af76c1b614caa4c87236420209d19066b9281130629a4f252ad35',
}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def manifest_entries(run):
    entries={}
    for line in (run/'source.sha256').read_text().splitlines():
        digest,sep,name=line.partition('  ');p=Path(name)
        if (not sep or not re.fullmatch('[0-9a-f]{64}',digest) or not name
                or p.is_absolute() or '..' in p.parts or name in entries):raise ValueError('invalid source manifest')
        file=run/p
        if file.is_symlink() or not file.is_file() or sha(file)!=digest:raise ValueError('source manifest mismatch: '+name)
        entries[name]=digest
    if not entries:raise ValueError('empty source manifest')
    return entries


def validate_outer(base, *, expected_manifest_sha=None):
    manifest=base/'outer-files.sha256'
    if expected_manifest_sha is not None and sha(manifest)!=expected_manifest_sha:
        raise ValueError('outer template manifest digest mismatch')
    entries={}
    for line in manifest.read_text().splitlines():
        digest,sep,name=line.partition('  ')
        if not sep or not re.fullmatch('[0-9a-f]{64}',digest) or name not in SCRIPTS or name in entries:
            raise ValueError('invalid outer manifest')
        path=base/name
        if path.is_symlink() or not path.is_file() or sha(path)!=digest:raise ValueError('outer script digest mismatch')
        entries[name]=digest
    if set(entries)!=set(SCRIPTS):raise ValueError('incomplete outer manifest')


def one(pattern,text,label):
    matches=re.findall(pattern,text,flags=re.MULTILINE)
    if len(matches)!=1:raise ValueError('expected exactly one '+label)
    return matches[0]


def validate_ga_pins(base):
    pre=(base/'preflight-node.sh').read_text();start=(base/'start-node.sh').read_text()
    for filename,flag,env in (
      ('source.sha256','--ga-source-sha256','QWEN_FLASH_GA_SOURCE_SHA256'),
      ('node0-manifest.sha256','--ga-node0-sha256','QWEN_FLASH_GA_NODE0_SHA256'),
      ('node1-manifest.sha256','--ga-node1-sha256','QWEN_FLASH_GA_NODE1_SHA256')):
        expected=GA_PIN_SHA[filename]
        arg=one(re.escape(flag)+r'\s+([0-9a-f]{64})(?=\s|$)',pre,flag)
        export=one(r'^export\s+'+re.escape(env)+r'=([0-9a-f]{64})\s*$',start,env)
        if arg!=expected or export!=expected or sha(base/'audit'/filename)!=expected:
            raise ValueError('GA pin mismatch: '+filename)


def replace_exact(text,old,new,*,count,label):
    if text.count(old)!=count:raise ValueError('unexpected '+label+' occurrence count')
    return text.replace(old,new)


def render_scripts(source,destination,*,old_id,new_id,old_data_port,old_admit_port,new_data_port,new_admit_port,new_source_sha):
    old_base=str(source);new_base=str(destination);old_session='ga4-omp16-'+old_id;new_session='ga4-omp16-'+new_id
    old_source_sha=sha(source/'run'/'source.sha256')
    # Exact path and session counts are part of the pinned template contract.
    path_counts={'launch-supervisor-node.sh':1,'locked-admit-launch.sh':1,'start-node.sh':5,
                 'proof-node.sh':3,'preflight-node.sh':1,'verify-identity.py':3}
    session_counts={'launch-supervisor-node.sh':0,'locked-admit-launch.sh':0,'start-node.sh':2,
                    'proof-node.sh':0,'preflight-node.sh':1,'verify-identity.py':1}
    rendered={}
    for name in SCRIPTS:
        text=(source/name).read_text()
        text=replace_exact(text,old_base,new_base,count=path_counts[name],label=name+' path')
        text=replace_exact(text,old_session,new_session,count=session_counts[name],label=name+' session')
        count=1 if name in ('preflight-node.sh','verify-identity.py') else 0
        text=replace_exact(text,old_source_sha,new_source_sha,count=count,label=name+' source pin')
        if name=='locked-admit-launch.sh':
            text=replace_exact(text,'--port '+str(old_admit_port)+' ', '--port '+str(new_admit_port)+' ',count=1,label='admission port')
        if name=='start-node.sh':
            text=replace_exact(text,' diagnostic '+str(old_data_port)+' ', ' diagnostic '+str(new_data_port)+' ',count=1,label='data port')
        if old_base in text or old_session in text:raise ValueError('stale attempt identity')
        rendered[name]=text
    return rendered


def build(source,destination,component_dir,*,old_id,new_id,old_data_port,old_admit_port,new_data_port,new_admit_port):
    source=Path(source);destination=Path(destination);component_dir=Path(component_dir)
    if (not source.is_absolute() or source.resolve(strict=True)!=source or not source.is_relative_to('/tmp')
            or not destination.is_absolute() or not destination.is_relative_to('/tmp') or destination.exists()
            or destination.parent.resolve(strict=True)!=destination.parent):raise ValueError('unsafe template or destination')
    if not re.fullmatch(r'c[0-9]+',old_id) or not re.fullmatch(r'c[0-9]+',new_id) or old_id==new_id:
        raise ValueError('invalid attempt identifiers')
    if source.name!='flash-ga4-omp16-'+old_id or destination.name!='flash-ga4-omp16-'+new_id:
        raise ValueError('attempt paths do not match identifiers')
    ports=(old_data_port,old_admit_port,new_data_port,new_admit_port)
    if any(type(p) is not int or not 1024<=p<=65535 for p in ports) or len(set(ports))!=4:
        raise ValueError('invalid or reused ports')
    if old_id!='c22' or (old_data_port,old_admit_port)!=(39541,39542):
        raise ValueError('unsupported reference template')
    if sha(source/'run'/'source.sha256')!=TEMPLATE_SOURCE_SHA:raise ValueError('template source digest mismatch')
    validate_outer(source,expected_manifest_sha=TEMPLATE_OUTER_SHA)
    for node,want in enumerate(TEMPLATE_REFERENCE_SHA):
        if sha(source/f'reference-preflight-node{node}.json')!=want:raise ValueError('template reference digest mismatch')
    entries=manifest_entries(source/'run');validate_ga_pins(source)
    for name,want in COMPONENT_SHA.items():
        path=component_dir/name
        if path.is_symlink() or not path.is_file() or sha(path)!=want:raise ValueError('diagnostic component mismatch: '+name)
    if set(COMPONENT_SHA)&{k for k in entries if k.startswith(('src/','configs/'))}:
        raise ValueError('diagnostic override overlaps training source')
    destination.mkdir(mode=0o700);run=destination/'run';run.mkdir(mode=0o700)
    for name in entries:
        p=Path(name);target=run/p;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source/'run'/p,target)
    for name in COMPONENT_SHA:shutil.copy2(component_dir/name,run/name)
    names=sorted(set(entries)|set(COMPONENT_SHA))
    text=''.join(sha(run/name)+'  '+name+'\n' for name in names)
    (run/'source.sha256').write_text(text);new_sha=sha(run/'source.sha256')
    for dirname in ('audit','baseline'):shutil.copytree(source/dirname,destination/dirname)
    for name in ('reference-preflight-node0.json','reference-preflight-node1.json'):shutil.copy2(source/name,destination/name)
    rendered=render_scripts(source,destination,old_id=old_id,new_id=new_id,old_data_port=old_data_port,
        old_admit_port=old_admit_port,new_data_port=new_data_port,new_admit_port=new_admit_port,new_source_sha=new_sha)
    for name,body in rendered.items():(destination/name).write_text(body)
    (destination/'outer-files.sha256').write_text(''.join(sha(destination/name)+'  '+name+'\n' for name in SCRIPTS))
    target=manifest_entries(run);validate_outer(destination);validate_ga_pins(destination)
    for name in entries:
        if name.startswith(('src/','configs/')) and target[name]!=entries[name]:raise ValueError('training source or recipe changed')
    if any(target[name]!=want for name,want in COMPONENT_SHA.items()):raise ValueError('component changed after copy')
    return {'status':'PASS','source_manifest_sha256':new_sha,'ga_pins_verified':True,
            'training_source_and_config_unchanged':True,'credentials_created':False,'go_created':False}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','destination','component-dir','old-id','new-id'):p.add_argument('--'+name,required=True)
    for name in ('old-data-port','old-admit-port','new-data-port','new-admit-port'):p.add_argument('--'+name,type=int,required=True)
    a=p.parse_args()
    print(json.dumps(build(a.source,a.destination,a.component_dir,old_id=a.old_id,new_id=a.new_id,
        old_data_port=a.old_data_port,old_admit_port=a.old_admit_port,new_data_port=a.new_data_port,new_admit_port=a.new_admit_port),sort_keys=True))


if __name__=='__main__':main()
