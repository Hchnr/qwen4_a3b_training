"""Small CPU/safetensors fixtures; no real checkpoint or GPU access."""
import ast
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, main

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from tools.experimental.flash_replay_expert_descriptors import grouped_expert_descriptors
from tools.experimental.flash_replay_node_broadcast import _validate_plan


def fixture():
    source=[{'name':'a.weight','dtype':'BF16','shape':(16,5,3),'total_bytes':16*5*3*2}]
    order=[{'name':'a.weight','local_expert':i} for i in range(4)]
    return source,order


def reference_functions():
    """Execute the unmodified checked-in verifier functions on tiny tensors."""
    path=Path(__file__).resolve().parents[2]/'src/qwen_sft/megatron/flash_next/checkpoint_verify.py'
    tree=ast.parse(path.read_text())
    names={'_same_bytes','_compare_expert'}
    nodes=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in names]
    assert len(nodes)==2
    scope={'torch':torch,'safe_open':safe_open}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),scope)
    return scope['_compare_expert']


class TestExpertDescriptors(TestCase):
    def test_real_ep8_order_is_preserved_and_fully_covered(self):
        source=[{'name':'gate_up','dtype':'BF16','shape':(512,3,7),'total_bytes':512*3*7*2}]
        order=[{'name':'gate_up','local_expert':i} for i in range(64)]
        plan,coverage,lookup=grouped_expert_descriptors(source,['gate_up'],order,ep_size=8,
                                                         chunk_rows=2,max_block_bytes=28)
        indices=[lookup[p['name']]['expert_index'] for p in plan if p['offset']==0]
        self.assertEqual(indices,[local+i*64 for local in range(64) for i in range(8)])
        self.assertEqual(len(coverage),512)
        self.assertEqual(len(plan),1024)
        self.assertEqual(sum(p['size'] for p in plan),source[0]['total_bytes'])
        _validate_plan(plan,coverage,28)

    def test_small_safetensors_and_existing_verifier_agree(self):
        source,order=fixture()
        plan,coverage,lookup=grouped_expert_descriptors(source,['a.weight'],order,ep_size=4,
                                                         chunk_rows=2,max_block_bytes=12)
        weights=torch.arange(16*5*3,dtype=torch.float32).reshape(16,5,3).to(torch.bfloat16)
        original_compare=reference_functions()
        record=SimpleNamespace(dtype='BF16',shape=(16,5,3),shard='tiny.safetensors')
        with TemporaryDirectory(dir='/tmp') as tmp:
            root=Path(tmp)
            save_file({'a.weight':weights},str(root/record.shard))
            with safe_open(str(root/record.shard),framework='pt',device='cpu') as stream:
                view=stream.get_slice('a.weight')
                for block in plan:
                    ref=lookup[block['name']];expert=ref['expert_index'];row=block['offset']//6
                    rows=block['size']//6
                    expected=view[expert:expert+1,row:row+rows].contiguous().reshape(-1).view(torch.uint8)
                    actual=weights[expert:expert+1,row:row+rows].contiguous().reshape(-1).view(torch.uint8)
                    self.assertTrue(torch.equal(expected,actual))
            for expert in range(16):
                original_compare(root,'a.weight',record,weights[expert],expert,2)
            corrupted=weights[7].clone();corrupted[3,1]+=1
            with self.assertRaisesRegex(ValueError,'bytes mismatch'):
                original_compare(root,'a.weight',record,corrupted,7,2)
            # The descriptor covering the altered value catches exactly the
            # rank-local corruption; it never accepts a leader-only result.
            with safe_open(str(root/record.shard),framework='pt',device='cpu') as stream:
                view=stream.get_slice('a.weight')
                equal=[]
                for block in plan:
                    expert=lookup[block['name']]['expert_index'];row=block['offset']//6;rows=block['size']//6
                    actual=(corrupted if expert==7 else weights[expert])[row:row+rows].unsqueeze(0)
                    equal.append(torch.equal(view[expert:expert+1,row:row+rows].contiguous().reshape(-1).view(torch.uint8),
                                             actual.contiguous().reshape(-1).view(torch.uint8)))
                self.assertEqual(equal.count(False),1)

    def test_multiple_sources_preserve_interleaved_export_order(self):
        names=('x,2.weight','x[2].weight')
        source=[{'name':n,'dtype':'BF16','shape':(4,3,2),'total_bytes':48} for n in names]
        order=[{'name':names[1],'local_expert':0},{'name':names[0],'local_expert':1},
               {'name':names[1],'local_expert':1},{'name':names[0],'local_expert':0}]
        plan,coverage,lookup=grouped_expert_descriptors(source,names,order,ep_size=2,chunk_rows=2,max_block_bytes=8)
        actual=[(lookup[p['name']]['source_name'],lookup[p['name']]['expert_index'])
                for p in plan if p['offset']==0]
        self.assertEqual(actual,[(names[1],0),(names[1],2),(names[0],1),(names[0],3),
                                 (names[1],1),(names[1],3),(names[0],0),(names[0],2)])
        self.assertEqual(len(lookup),8)
        self.assertEqual(sum(item['total_bytes'] for item in coverage),96)

    def test_missing_duplicate_and_invalid_inputs_fail_closed(self):
        source,order=fixture()
        cases=[(source,[],order[:-1],4),
               (source,['a.weight'],order[:-1],4),
               (source,['a.weight'],order+[order[0]],4),
               (source,['a.weight'],order[:-1]+[{'name':'a.weight','local_expert':4}],4),
               (source,['a.weight'],order,3),
               ([{**source[0],'total_bytes':479}],['a.weight'],order,4),
               ([{**source[0],'dtype':'FP32'}],['a.weight'],order,4),
               (source+source,['a.weight'],order,4),
               (source,['a.weight','other'],order,4),
               (source,['a.weight'],[{'name':[],'local_expert':0}],4)]
        for inventory,names,observed,ep in cases:
            with self.subTest(inventory=inventory,names=names,observed=observed,ep=ep):
                with self.assertRaises(ValueError):
                    grouped_expert_descriptors(inventory,names,observed,ep_size=ep,chunk_rows=2,max_block_bytes=12)

    def test_mutated_virtual_intervals_are_rejected(self):
        source,order=fixture()
        plan,coverage,_=grouped_expert_descriptors(source,['a.weight'],order,ep_size=4,
                                                    chunk_rows=2,max_block_bytes=12)
        variants=[plan[:-1],plan+[plan[-1]],
                  [{**plan[0],'offset':1},*plan[1:]],
                  [plan[0],{**plan[1],'size':6},*plan[2:]],
                  [{**plan[0],'size':13},*plan[1:]]]
        for candidate in variants:
            with self.subTest(candidate=candidate[:2]),self.assertRaises(ValueError):
                _validate_plan(candidate,coverage,12)


if __name__=='__main__': main()
