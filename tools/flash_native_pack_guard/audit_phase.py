"""Read-only fail-closed audit for a two-rank native-packing tiny phase."""
from __future__ import annotations
import json
from pathlib import Path
import re

SHA=re.compile(r'^[0-9a-f]{64}$')
LIMITS={'grad_rel':.05,'weight_rel':.01,'weight_max':.0021,'m_rel':.05,'v_rel':.10,
        'loss_rtol':.005,'loss_atol':1e-5,'route_exact':True}
TENSORS={'input_ids','labels','loss_mask','position_ids','pixel_values','image_grid_thw'}
GROUPS={'vision','mtp','ple_non_table','output_head'}
RANDOMNESS_CONFIG={'language_hidden_dropout':0.0,'language_attention_dropout':0.0,
                   'vision_hidden_dropout':0.0,'vision_attention_dropout':0.0,
                   'moe_input_jitter_eps':None,'moe_router_force_load_balancing':False,'moe_router_force_biased':None}


def _read(root,name):
    p=root/name
    if p.is_symlink() or not p.is_file() or p.stat().st_size>10_000_000:
        raise ValueError('missing or unsafe phase file: '+name)
    return json.loads(p.read_text())


def _sha(value):
    return isinstance(value,str) and SHA.fullmatch(value) is not None


def _scope_events(events,microbatches,scope_types):
    if not isinstance(events,list):raise ValueError('missing RNG scope events')
    for micro in range(microbatches):
        rows=[row for row in events if row.get('micro')==micro]
        if not rows or rows[0].get('name')!='@fsdp_root' or rows[0].get('parent') is not None:
            raise ValueError('missing root RNG scope')
        if [row.get('id') for row in rows]!=list(range(len(rows))):
            raise ValueError('RNG scope order differs')
        for row in rows:
            parent=row.get('parent')
            if (not _sha(row.get('before')) or not _sha(row.get('after'))
                    or row.get('name') not in scope_types
                    or row.get('changed')!=(row['before']!=row['after'])
                    or (parent is not None and (type(parent) is not int or not 0<=parent<row['id']))):
                raise ValueError('invalid RNG scope event')
        names=[row['name'] for row in rows]
        if (not all(any(name.endswith(suffix) for name in names) for suffix in ('.vision_model','.language_model','.mtp'))
                or sum(name.endswith('.dense_core_attention') for name in names)!=13
                or {int(m.group(1)) for name in names if (m:=re.search(r'\.language_model\.decoder\.layers\.(\d+)$',name))}!=set(range(48))):
            raise ValueError('incomplete executed RNG scope coverage')
        attention=[row for row in rows if scope_types[row['name']].endswith('.TEDotProductAttention')]
        if len(attention)!=15:raise ValueError('unexpected TE attention scope count')
        for parent in attention:
            meta=parent.get('metadata',{})
            if (meta.get('class')!=scope_types[parent['name']] or meta.get('training') is not True
                    or meta.get('attention_dropout')!=0.0 or not isinstance(meta.get('qkv'),list)
                    or len(meta['qkv'])!=3):
                raise ValueError('missing TE dropout or QKV input geometry')
            children=[row for row in rows if row.get('parent')==parent['id'] and row['name'].endswith(
                ('.flash_attention','.fused_attention','.unfused_attention'))]
            if len(children)!=1:raise ValueError('TE actual backend invocation not observed')
    if any(type(row.get('micro')) is not int or not 0<=row['micro']<microbatches for row in events):
        raise ValueError('unexpected RNG scope microbatch')


def audit(output,*,mode,manifest,recompute,prefetch,rng_scope='0'):
    root=Path(output)
    if (not root.is_absolute() or not root.is_relative_to('/tmp') or root.is_symlink()
            or not root.is_dir() or root.resolve(strict=True)!=root
            or mode not in ('baseline_aa','ab') or not _sha(manifest)
            or recompute not in ('0','1') or prefetch not in ('0','default') or rng_scope not in ('0','1')):
        raise ValueError('invalid phase audit arguments')
    guard=_read(root,'guard-result.json')
    rescue=guard.get('rescue') or {}
    if (guard.get('rank_exit_codes')!=[0,0] or guard.get('incidents')!=[]
            or guard.get('mode')!=mode or guard.get('recompute')!=recompute or guard.get('prefetch')!=prefetch
            or guard.get('rng_scope')!=rng_scope
            or guard.get('runtime_gpu_monitor') is not True
            or rescue.get('tree_empty_echild') is not True
            or rescue.get('observer_alive_before_stop') is not True
            or rescue.get('errors')!=[] or rescue.get('rescued')!=[]):
        raise ValueError('phase guard did not complete cleanly')
    pre=_read(root,'source-preflight.json');post=_read(root,'source-postflight.json')
    if pre.get('source')!=post.get('source') or pre.get('source',{}).get('manifest_sha256')!=manifest:
        raise ValueError('phase source identity differs')
    pre_runtime=pre.get('runtime',{});post_runtime=post.get('runtime',{})
    if not pre_runtime.get('python_packages') or any(pre_runtime.get(k)!=v for k,v in post_runtime.items()):
        raise ValueError('phase runtime identity differs')
    identities=[]
    for rank in (0,1):
        records=[_read(root,f'rank-{rank:05d}-step-{step}.json') for step in (1,2)]
        for step,row in enumerate(records,1):
            if (row.get('rank')!=rank or row.get('world')!=2 or row.get('ep')!=1 or row.get('edp')!=2
                    or row.get('mode')!=mode or row.get('step')!=step or row.get('recompute')!=recompute
                    or row.get('prefetch')!=prefetch or row.get('failure_count')!=0 or row.get('failures')!=[]
                    or row.get('rng_scope_mode')!=rng_scope
                    or row.get('router_count')!=49 or row.get('qsa_count')!=13 or row.get('source_count')!=4
                    or row.get('limits')!=LIMITS or row.get('checked_parameters',0)<=0
                    or row.get('checked_gradient_shards',0)<=0
                    or row.get('max_allocated',0)<=0 or row.get('max_reserved',0)<row.get('max_allocated',0)):
                raise ValueError('phase training report failed fixed gate')
            a_scope=row.get('rng_scope_reference');b_scope=row.get('rng_scope_candidate')
            scope_types=row.get('rng_scope_module_types')
            if (row.get('randomness_config')!=RANDOMNESS_CONFIG or not isinstance(scope_types,dict)
                    or any(not isinstance(k,str) or not isinstance(v,str) or not v for k,v in scope_types.items())):
                raise ValueError('invalid runtime dropout, router, or scope configuration')
            if rng_scope=='0':
                if a_scope!=[] or b_scope!=[] or scope_types!={}:raise ValueError('unexpected RNG scope instrumentation')
            else:
                if mode=='baseline_aa':
                    if a_scope!=[]:raise ValueError('A/A reference must be uninstrumented')
                else:_scope_events(a_scope,4,scope_types)
                _scope_events(b_scope,1 if mode=='ab' else 4,scope_types)
            for key in ('gradient_coverage_reference','gradient_coverage_packed'):
                coverage=row.get(key,{})
                if (coverage.get('indexers')!=13 or set(coverage.get('groups',{}))!=GROUPS
                        or not all(value is True for value in coverage['groups'].values())):
                    raise ValueError('incomplete trainable gradient coverage')
            counts=row.get('global_counts',{})
            if (type(counts.get('ce')) is not int or counts['ce']<=0 or type(counts.get('mtp')) is not int
                    or counts['mtp']<=0 or not isinstance(counts.get('qsa'),list) or len(counts['qsa'])!=13
                    or any(type(x) is not int or x<=0 for x in counts['qsa'])):
                raise ValueError('invalid global loss denominators')
            identity=row.get('source_identity')
            if not isinstance(identity,list) or len(identity)!=4:raise ValueError('missing source identities')
            for sample,physical in zip(identity,(88,80,72,64),strict=True):
                if (sample.get('physical')!=physical or sample.get('segments')!=[physical//2,physical-physical//2,96-physical]
                        or set(sample.get('tensors',{}))!=TENSORS
                        or not all(_sha(v) for v in sample['tensors'].values())):
                    raise ValueError('invalid source identity')
            geometry=row.get('physical_geometry',{})
            if (geometry.get('baseline_slots')!=384 or geometry.get('packed_slots')!=384
                    or geometry.get('real_tokens')!=304
                    or geometry.get('baseline_max_segments')!=[44,40,36,32]
                    or geometry.get('packed_max_segment')!=44
                    or geometry.get('packed_padding_segments')!=[44,36]):
                raise ValueError('unexpected physical packing geometry')
            for key,number in (('qsa_backend_reference',52),('qsa_backend_candidate',13 if mode=='ab' else 52)):
                observed=row.get(key)
                if (not isinstance(observed,list) or len(observed)!=number
                        or any(not isinstance(x.get('selection_type'),str) or
                               x.get('main_attention_backend') not in ('DENSE_CORE_OBSERVED','SPARSE_OR_UNKNOWN','UNOBSERVED')
                               for x in observed)):
                    raise ValueError('QSA backend observations are missing')
            rng=row.get('initial_rng_sha256',{})
            if (not _sha(row.get('initial_weights_sha256')) or not _sha(row.get('frozen_table_sha256'))
                    or not _sha(rng.get('cpu')) or not _sha(rng.get('cuda'))
                    or not isinstance(rng.get('tracker'),dict)
                    or not all(_sha(v) for v in rng['tracker'].values())):
                raise ValueError('invalid initial weight/RNG identity')
            rotary=row.get('vision_rotary_init',{})
            if (rotary.get('max_hw')!=2 or rotary.get('patches')!=32 or rotary.get('grid')!=[[1,2,2]]*8
                    or rotary.get('output_shape')!=[32,8] or not _sha(rotary.get('inv_freq_sha256'))
                    or rotary.get('buffer_name')!='module.module.vision_model.rotary_pos_emb.inv_freq'):
                raise ValueError('vision rotary warmup evidence differs')
        keys=('source_identity','initial_weights_sha256','initial_rng_sha256','frozen_table_sha256','global_counts',
              'vision_rotary_init','rng_scope_module_types','randomness_config')
        if any(records[0][key]!=records[1][key] for key in keys):
            raise ValueError('phase identity changed between updates')
        identities.append({key:records[0][key] for key in keys})
    return {'status':'PASS','mode':mode,'manifest_sha256':manifest,'recompute':recompute,'prefetch':prefetch,'rng_scope':rng_scope,
            'runtime':pre_runtime,'source':pre['source'],'rank_identities':identities}


def compare(aa,ab):
    if (aa.get('status')!='PASS' or ab.get('status')!='PASS' or aa.get('mode')!='baseline_aa'
            or ab.get('mode')!='ab'):
        raise ValueError('both A/A and A/B phases must pass')
    for key in ('manifest_sha256','recompute','prefetch','rng_scope','runtime','source','rank_identities'):
        if aa.get(key)!=ab.get(key):raise ValueError('cross-phase identity differs: '+key)
    return {'status':'PASS','scope':'WORLD2 BF16 tiny validation, no MFU'}
