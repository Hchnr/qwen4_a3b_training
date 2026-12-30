"""CPU-only fail-closed extraction for a future isolated TE RNG reproduction.

Input is a completed scoped tiny rank report; no model weights or CUDA required.
This does not start a reproduction or infer an unobserved backend.
"""
from __future__ import annotations


def extract(report,*,arm,micro,name):
    if arm not in ('reference','candidate') or type(micro) is not int or micro<0 or not name:
        raise ValueError('explicit comparison arm, microbatch and module name required')
    events=report.get('rng_scope_'+arm)
    if not isinstance(events,list):raise ValueError('missing scope events')
    matches=[x for x in events if x.get('micro')==micro and x.get('name')==name]
    if len(matches)!=1:raise ValueError('expected exactly one named attention event')
    parent=matches[0];meta=parent.get('metadata',{})
    if (not meta.get('class','').endswith('.TEDotProductAttention') or meta.get('training') is not True
            or meta.get('attention_dropout')!=0.0 or not isinstance(meta.get('qkv'),list)
            or len(meta['qkv'])!=3):
        raise ValueError('attention was not observed in training with zero dropout')
    for q in meta['qkv']:
        if (q.get('dtype')!='torch.bfloat16' or not isinstance(q.get('shape'),list)
                or len(q['shape']) not in (3,4) or any(type(n) is not int or n<1 for n in q['shape'])):
            raise ValueError('unsupported observed QKV shape or dtype')
    children=[x for x in events if x.get('micro')==micro and x.get('parent')==parent['id']
              and x.get('name','').endswith(('.flash_attention','.fused_attention','.unfused_attention'))]
    if len(children)!=1:raise ValueError('actual attention backend was not uniquely observed')
    backend=children[0]['name'].rsplit('.',1)[-1]
    if meta.get('qkv_format')!='thd':raise ValueError('only observed THD inputs are supported')
    for key in ('cu_seqlens_q','cu_seqlens_kv'):
        values=meta.get(key)
        if (not isinstance(values,list) or len(values)<2 or values[0]!=0
                or any(type(n) is not int or n<0 for n in values)
                or any(a>=b for a,b in zip(values,values[1:]))):
            raise ValueError('missing or invalid observed packed offsets')
    if (meta['cu_seqlens_q'][-1]!=meta['qkv'][0]['shape'][0]
            or meta['cu_seqlens_kv'][-1]!=meta['qkv'][1]['shape'][0]):
        raise ValueError('packed offsets do not cover the observed QKV rows')
    for key in ('max_seqlen_q','max_seqlen_kv'):
        if type(meta.get(key)) is not int or meta[key]<1:raise ValueError('missing observed maximum sequence')
    for maximum,offsets in (('max_seqlen_q','cu_seqlens_q'),('max_seqlen_kv','cu_seqlens_kv')):
        if meta[maximum]!=max(b-a for a,b in zip(meta[offsets],meta[offsets][1:])):
            raise ValueError('observed maximum sequence disagrees with packed offsets')
    if meta.get('attn_mask_type') not in ('AttnMaskType.causal','AttnMaskType.padding',
                                           'AttnMaskType.padding_causal','AttnMaskType.no_mask'):
        raise ValueError('unsupported or missing observed attention mask')
    return {'scope_name':name,'arm':arm,'micro':micro,'backend':backend,'attention':meta,
            'scope_rng_changed':parent.get('changed'),'backend_rng_changed':children[0].get('changed'),
            'scope_before_sha256':parent.get('before'),'scope_after_sha256':parent.get('after')}
