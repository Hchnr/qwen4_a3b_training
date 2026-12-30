"""CPU-only EP grouped-export descriptor adapter; NEVER used by training.

The caller must supply the existing grouped-task HF source inventory and the
observed grouped-export order. This module neither opens real weights nor runs
Megatron conversion. Every virtual expert is covered independently while the
source traversal order is preserved exactly.
"""
from __future__ import annotations

import json
import math

from tools.experimental.flash_replay_node_broadcast import MAX_BLOCK_BYTES, _validate_plan


def _virtual_name(source_name, expert_index):
    # JSON is an injective encoding of a (string, integer) pair, unlike a
    # delimiter-based name. Readers must use lookup, never parse guesses.
    return json.dumps([source_name, expert_index], ensure_ascii=True, separators=(',', ':'))


def grouped_expert_descriptors(source_inventory, expected_source_names, export_order, *,
                               ep_size, chunk_rows=1024, max_block_bytes=MAX_BLOCK_BYTES):
    """Produce node-broadcast plan, virtual coverage and exact source lookup.

    ``source_inventory`` has dictionaries {name,dtype,shape,total_bytes} for
    rank-3 grouped HF expert tensors. ``expected_source_names`` must come from
    the original verifier's grouped task inventory, not the candidate plan.
    ``export_order`` lists {name,local_expert} in the existing conversion
    task/value order. Each item represents the pinned export loop's expert
    indices ``local_expert + i*(num_experts//ep_size)`` in that order.
    """
    if (type(ep_size) is not int or ep_size < 1 or type(chunk_rows) is not int or chunk_rows < 1
            or type(max_block_bytes) is not int or not 1 <= max_block_bytes <= MAX_BLOCK_BYTES):
        raise ValueError('invalid EP size, row chunk or block limit')
    if not isinstance(source_inventory,(list,tuple)) or not source_inventory:
        raise ValueError('nonempty grouped source inventory required')
    if (not isinstance(expected_source_names,(list,tuple,set,frozenset)) or not expected_source_names
            or any(not isinstance(x,str) or not x for x in expected_source_names)
            or len(expected_source_names)!=len(set(expected_source_names))):
        raise ValueError('invalid independent grouped source names')
    inventory={}
    for entry in source_inventory:
        if (not isinstance(entry,dict) or set(entry)!={'name','dtype','shape','total_bytes'}
                or not isinstance(entry['name'],str) or not entry['name'] or entry['dtype']!='BF16'
                or not isinstance(entry['shape'],(list,tuple)) or len(entry['shape'])!=3
                or any(type(x) is not int or x<=0 for x in entry['shape'])
                or type(entry['total_bytes']) is not int or entry['total_bytes']<=0):
            raise ValueError('invalid grouped source metadata')
        name=entry['name']; experts,rows,width=entry['shape']
        if (name in inventory or experts>4096 or experts%ep_size
                or math.prod(entry['shape'])*2!=entry['total_bytes']
                or entry['total_bytes']>2**50 or width*2>max_block_bytes):
            raise ValueError('duplicate source or unsupported expert geometry')
        inventory[name]=(experts,rows,width)
    if set(inventory)!=set(expected_source_names):
        raise ValueError('grouped source inventory differs from independent task keys')
    if not isinstance(export_order,(list,tuple)) or not export_order:
        raise ValueError('nonempty observed export order required')

    coverage=[];lookup={}
    for name in sorted(inventory):
        experts,rows,width=inventory[name]
        for expert in range(experts):
            virtual=_virtual_name(name,expert)
            if virtual in lookup: raise ValueError('virtual expert identity collision')
            lookup[virtual]={'source_name':name,'expert_index':expert,
                             'source_shape':(experts,rows,width),'dtype':'BF16'}
            coverage.append({'kind':'shared_expert','name':virtual,'dtype':'BF16',
                             'shape':(rows,width),'total_bytes':rows*width*2})

    plan=[];seen=set()
    for item in export_order:
        if (not isinstance(item,dict) or set(item)!={'name','local_expert'}
                or not isinstance(item.get('name'),str) or item['name'] not in inventory
                or type(item.get('local_expert')) is not int):
            raise ValueError('invalid grouped export descriptor')
        name=item['name']; local=item['local_expert']; experts,rows,width=inventory[name]
        per_rank=experts//ep_size
        if not 0<=local<per_rank or (name,local) in seen:
            raise ValueError('duplicate or out-of-range local expert export')
        seen.add((name,local))
        step=min(chunk_rows,max_block_bytes//(width*2))
        for i in range(ep_size):
            expert=local+i*per_rank
            virtual=_virtual_name(name,expert)
            for start in range(0,rows,step):
                count=min(step,rows-start)
                plan.append({'kind':'shared_expert','name':virtual,
                             'offset':start*width*2,'size':count*width*2})
    # This checks every virtual expert's full bytes exactly once in order,
    # including absence, duplicate/overlap, gap and block-size constraints.
    _validate_plan(plan,coverage,max_block_bytes)
    return plan,coverage,lookup
