"""Packing boundaries and loss contracts; CPU reference, not the CUDA model."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
path=ROOT/'tools'/'experimental'/'flash_native_pack_group.py'
spec=importlib.util.spec_from_file_location('flash_native_pack_group',path)
pack_module=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=pack_module
spec.loader.exec_module(pack_module)
gate_path=ROOT/'tools'/'experimental'/'flash_native_pack_gate.py'
gate_spec=importlib.util.spec_from_file_location('flash_native_pack_gate',gate_path)
gate=importlib.util.module_from_spec(gate_spec)
sys.modules[gate_spec.name]=gate
gate_spec.loader.exec_module(gate)
from qwen_sft.megatron.flash_next.loss_step import mtp_supervision_mask
from qwen_sft.megatron.flash_next.mtp import shift_mtp_inputs
from qwen_sft.megatron.flash_next.update_batch import batch_loss_counts
from qwen_sft.megatron.flash_next.qsa_native import selected_blocks_from_native
from qwen_sft.sft.collate import TokenBatch, collate_microbatch
from qwen_sft.sft.conversation import SequenceLengths


def make_sample(index,real_segments,padded,grids):
    physical=sum(real_segments);assert physical<=padded
    ids=(torch.arange(padded,dtype=torch.long)+index*50+1).reshape(1,-1)
    labels=((torch.arange(padded)+index*3)%17).reshape(1,-1).long()
    mask=torch.zeros(1,padded,dtype=torch.float32)
    mask[0,:physical]=1;mask[0,index%2:physical:3]=0
    pos=torch.stack([torch.arange(padded)+index*1000+axis*100 for axis in range(3)]).reshape(3,1,padded)
    grid=torch.tensor(grids,dtype=torch.long).reshape(-1,3)
    patches=int(grid.prod(dim=1).sum())
    pixels=(torch.arange(patches*4,dtype=torch.float32)+index*1000).reshape(patches,4)
    return SimpleNamespace(input_ids=ids,labels=labels,loss_mask=mask,
            lengths=SimpleNamespace(physical=physical),
            segment_lengths=tuple(real_segments)+((padded-physical,) if padded>physical else ()),
            position_ids=pos,image_grid_thw=grid,pixel_values=pixels)


def valid_lengths(batch):
    offset=0;result=[]
    for n in batch.segment_lengths:
        result.append(max(0,min(n,batch.lengths.physical-offset)))
        offset+=n
    return tuple(result)


def causal_mask(batch):
    n=batch.input_ids.shape[1];out=torch.zeros(n,n,dtype=torch.bool)
    offset=0
    for seg,valid in zip(batch.segment_lengths,valid_lengths(batch),strict=True):
        out[offset:offset+valid,offset:offset+valid]=torch.ones(valid,valid,dtype=torch.bool).tril()
        offset+=seg
    return out


def segmented_recurrence(batch,values):
    """Simple resetting recurrence; not a Gated DeltaNet implementation."""
    out=torch.zeros_like(values);offset=0
    for seg,valid in zip(batch.segment_lengths,valid_lengths(batch),strict=True):
        state=values.new_zeros(())
        for i in range(valid):
            state=values[offset+i]+0.5*state
            out[offset+i]=state
        offset+=seg
    return out


class PackingGroupContract(unittest.TestCase):
    def setUp(self):
        self.samples=[make_sample(0,(3,3),8,[(1,1,2),(1,2,2)]),
                      make_sample(1,(2,5),8,[(1,1,3)]),
                      make_sample(2,(5,),8,[(1,2,1)]),
                      make_sample(3,(1,4),8,[(1,1,1)])]
        self.packed,self.sources=pack_module.pack_group(self.samples,target_length=32,pad_token_id=7)

    def test_tokens_labels_masks_positions_images_are_exact_slices(self):
        self.assertEqual(self.packed.lengths.physical,23)
        self.assertEqual(self.packed.input_ids.shape,(1,32))
        for source,batch in zip(self.sources,self.samples,strict=True):
            s,e=source.target_start,source.target_end;physical=batch.lengths.physical
            for name in ('input_ids','labels','loss_mask'):
                self.assertTrue(torch.equal(getattr(self.packed,name)[:,s:e],getattr(batch,name)[:,:physical]))
            self.assertTrue(torch.equal(self.packed.position_ids[:,:,s:e],batch.position_ids[:,:,:physical]))
            self.assertTrue(torch.equal(self.packed.image_grid_thw[source.image_start:source.image_end],batch.image_grid_thw))
            self.assertTrue(torch.equal(self.packed.pixel_values[source.patch_start:source.patch_end],batch.pixel_values))
        self.assertEqual(self.packed.input_ids[0,23:].tolist(),[7]*9)
        self.assertFalse(bool(self.packed.loss_mask[0,23:].any()))
        self.assertEqual(self.packed.segment_lengths,(3,3,2,5,5,1,4,5,4))

    def test_production_tokenbatch_multiple_docs_and_bounded_tail(self):
        def document(n,index):
            fake=make_sample(index,(n,),n,[(1,2,2)])
            return TokenBatch(fake.input_ids,fake.labels,fake.loss_mask,fake.pixel_values,
                              fake.image_grid_thw,SequenceLengths(1,1,1,n))
        # Actual collation creates multiple padding segments bounded by the
        # maximum document length; position IDs are explicit for this probe.
        packed_input=collate_microbatch([document(4,0),document(4,1)],padding_length=16,max_segment_length=4)
        self.assertEqual(packed_input.segment_lengths,(4,4,4,4))
        from dataclasses import replace
        packed_input=replace(packed_input,position_ids=torch.arange(16).reshape(1,1,16).expand(3,1,16).clone())
        combined,sources=pack_module.pack_group([packed_input,packed_input],target_length=64,pad_token_id=7)
        self.assertEqual(combined.lengths.physical,16)
        self.assertEqual(sum(combined.segment_lengths),64)
        self.assertLessEqual(max(combined.segment_lengths),4)
        self.assertEqual(combined.segment_lengths[:4],(4,4,4,4))
        self.assertEqual(len(sources),2)
        self.assertEqual(batch_loss_counts(combined).qsa,
                         tuple(2*x for x in batch_loss_counts(packed_input).qsa))

    def test_real_qsa_document_local_dense_selection(self):
        class _DenseQSASelection:pass
        def selected(batch):
            return selected_blocks_from_native(_DenseQSASelection(),batch.segment_lengths,valid_lengths(batch),
                                               block_size=2,budget=8,device=torch.device('cpu'))
        whole=selected(self.packed);cursor=0
        for batch in self.samples:
            real=[x for x,v in zip(selected(batch),valid_lengths(batch),strict=True) if v]
            for item in real:
                self.assertTrue(torch.equal(item,whole[cursor]));cursor+=1
        self.assertTrue(all(x.shape[0]==0 for x in whole[cursor:]))

    def test_real_qsa_sparse_selection_rejects_cross_document_ids(self):
        selection=SimpleNamespace(doc_ids=torch.tensor([[0,0,0,0,0,0,0,0]]),
            positions=torch.tensor([[0,1,2,3,0,1,2,3]]),
            selected_bits=torch.tensor([0,1,1,3,0,1,1,3],dtype=torch.uint8),
            bits_per_row=1,compress_ratio=2,key_doc_ids=None,key_positions=None,cp_layout=None)
        with self.assertRaisesRegex(ValueError,'document IDs'):
            selected_blocks_from_native(selection,(4,4),(4,4),block_size=2,budget=2,device=torch.device('cpu'))
        selection.doc_ids[0,4:]=1
        result=selected_blocks_from_native(selection,(4,4),(4,4),block_size=2,budget=2,device=torch.device('cpu'))
        self.assertEqual(len(result),2)
        selection.selected_bits[4]=1
        with self.assertRaisesRegex(ValueError,'noncausal'):
            selected_blocks_from_native(selection,(4,4),(4,4),block_size=2,budget=2,device=torch.device('cpu'))

    def test_identity_guard_rejects_changed_boundaries_and_slices(self):
        for name in ('input_ids','labels','loss_mask','position_ids','image_grid_thw','pixel_values'):
            tensor=getattr(self.packed,name);original=tensor.clone()
            tensor.reshape(-1)[0]+=1
            with self.assertRaises(RuntimeError,msg=name):
                pack_module.assert_packed_identity(self.samples,self.packed,self.sources)
            tensor.copy_(original)
        old=self.packed.segment_lengths
        self.packed.segment_lengths=(6,)+old[2:]
        with self.assertRaisesRegex(RuntimeError,'boundaries'):
            pack_module.assert_packed_identity(self.samples,self.packed,self.sources)

    def test_buffer_diagnostic_retains_every_stage_without_mutation(self):
        original={'cache':('float32',(2,),'a'*64),'constant':('int64',(1,),'c'*64)}
        updated={**original,'cache':('float32',(4,),'b'*64)}
        changes=gate.buffer_changes(original,updated,updated,updated)
        self.assertEqual(changes,[{'name':'cache','stages':[original['cache']]+[updated['cache']]*3}])
        self.assertEqual(original['cache'][1],(2,))
        self.assertEqual(gate.buffer_changes(original,original),[])

    def test_rng_components_and_exact_small_tensor_records(self):
        a={'cpu':'a','cuda':'b','tracker':{'data':'c','model':'d'}}
        b={'cpu':'a','cuda':'x','tracker':{'data':'z','model':'d','expert':'e'}}
        self.assertEqual(gate.rng_fingerprint_changes(a,b),{'cpu':False,'cuda':True,
                         'tracker':{'data':True,'expert':True,'model':False}})
        x=torch.tensor([0.0,0.5,-0.25],dtype=torch.bfloat16)
        record=gate.small_tensor_record(x)
        self.assertEqual(record['shape'],[3]);self.assertEqual(record['values'],[0.,0.5,-0.25])
        self.assertAlmostEqual(record['l2'],(0.5**2+0.25**2)**0.5)
        stats=gate.small_tensor_difference(torch.tensor([1.,-2.]),torch.tensor([1.5,2.]))
        self.assertEqual(stats['signed_difference'],[0.5,4.]);self.assertEqual(stats['opposite_sign_count'],1)
        self.assertAlmostEqual(stats['relative_l2'],(0.5**2+4**2)**0.5/(1+4)**0.5)
        self.assertIsNone(gate.small_tensor_difference(torch.zeros(1),torch.ones(1))['relative_l2'])
        with self.assertRaises(ValueError):gate.small_tensor_record(torch.ones(65))
        with self.assertRaises(ValueError):gate.small_tensor_record(torch.tensor([float('nan')]))

    def test_vision_rotary_preparation_uses_actual_grids_and_exact_values(self):
        class Rotary(torch.nn.Module):
            def __init__(self):super().__init__();self.dim=8;self.theta=10000.0
            def forward(self,n):
                if not hasattr(self,'inv_freq'):
                    inv=1.0/(self.theta**(torch.arange(0,self.dim,2,dtype=torch.float32)/self.dim))
                    self.register_buffer('inv_freq',inv,persistent=False)
                return torch.outer(torch.arange(n,dtype=torch.float32),self.inv_freq)
        class Vision(torch.nn.Module):
            def __init__(self):super().__init__();self.spatial_merge_size=2;self.rotary_pos_emb=Rotary()
            def rot_pos_emb(self,grid):
                freq=self.rotary_pos_emb(int(grid[:,1:].max()))
                pos=[]
                for t,h,w in grid.tolist():
                    pos.extend([(a*2+i,b*2+j) for a in range(h//2) for b in range(w//2)
                                for i in range(2) for j in range(2)]*t)
                return freq[torch.tensor(pos,dtype=torch.long)].flatten(1)
        grid=torch.tensor([[1,2,2],[1,2,4]],dtype=torch.long)
        cpu_rng=torch.get_rng_state().clone()
        result=gate.warm_vision_rotary(Vision(),grid)
        self.assertEqual((result['max_hw'],result['patches'],result['output_shape']),(4,12,[12,8]))
        self.assertTrue(torch.equal(cpu_rng,torch.get_rng_state()))
        with self.assertRaisesRegex(ValueError,'invalid source vision grid'):
            gate.warm_vision_rotary(Vision(),torch.tensor([[1,3,2]]))
        class WrongVision(Vision):
            def rot_pos_emb(self,grid):return super().rot_pos_emb(grid)+1
        with self.assertRaisesRegex(ValueError,'output differs'):
            gate.warm_vision_rotary(WrongVision(),grid)

    def test_causal_attention_never_crosses_original_documents(self):
        whole=causal_mask(self.packed)
        for source,batch in zip(self.sources,self.samples,strict=True):
            s,e=source.target_start,source.target_end
            self.assertTrue(torch.equal(whole[s:e,s:e],causal_mask(batch)[:e-s,:e-s]))
            self.assertFalse(bool(whole[s:e,:s].any()))
            self.assertFalse(bool(whole[s:e,e:].any()))
        self.assertFalse(bool(whole[23:].any()))
        self.assertFalse(bool(whole[:,23:].any()))

    def test_segment_reset_recurrence_preserves_each_source_and_no_leak(self):
        values=self.packed.input_ids[0].to(torch.float64)
        grouped=segmented_recurrence(self.packed,values)
        for source,batch in zip(self.sources,self.samples,strict=True):
            s,e=source.target_start,source.target_end
            original=segmented_recurrence(batch,batch.input_ids[0].to(torch.float64))
            self.assertTrue(torch.equal(grouped[s:e],original[:e-s]))
        # Perturb all earlier microbatches: a later source is unchanged.
        s,e=self.sources[2].target_start,self.sources[2].target_end
        perturbed=values.clone();perturbed[:s]+=5000
        self.assertTrue(torch.equal(segmented_recurrence(self.packed,perturbed)[s:e],grouped[s:e]))

    def test_production_mtp_shift_and_supervision_stay_inside_segments(self):
        def shift(batch):
            embeddings=batch.input_ids[0].to(torch.float32).unsqueeze(1)
            return shift_mtp_inputs(embeddings,batch.labels[0],batch.loss_mask[0],batch.segment_lengths,
                                    valid_lengths=valid_lengths(batch))
        whole=shift(self.packed)
        whole_supervision=mtp_supervision_mask(self.packed)
        for source,batch in zip(self.sources,self.samples,strict=True):
            s,e=source.target_start,source.target_end
            part=shift(batch)
            for name in ('embeddings','labels','loss_mask','next_input_valid'):
                self.assertTrue(torch.equal(getattr(whole,name)[s:e],getattr(part,name)[:e-s]))
            self.assertTrue(torch.equal(whole_supervision[:,s:e],mtp_supervision_mask(batch)[:,:e-s]))
        offset=0
        for n in self.packed.segment_lengths[:-1]:
            self.assertFalse(bool(whole.next_input_valid[offset+n-1]))
            offset+=n

    def test_supervised_ce_values_and_gradients_match(self):
        # Preassigned logits isolate loss/mask preservation, not model forward equivalence.
        generator=torch.Generator().manual_seed(318)
        pieces=[torch.randn(b.input_ids.shape[1],17,generator=generator,dtype=torch.float64) for b in self.samples]
        originals=[x.clone().requires_grad_() for x in pieces]
        merged=torch.zeros(32,17,dtype=torch.float64)
        for source,piece in zip(self.sources,pieces,strict=True):
            merged[source.target_start:source.target_end]=piece[:source.source_physical]
        merged.requires_grad_()
        count=sum(batch_loss_counts(b).ce for b in self.samples)
        baseline=sum((F.cross_entropy(x,b.labels[0],reduction='none')*b.loss_mask[0]).sum()
                     for x,b in zip(originals,self.samples,strict=True))/count
        packed=(F.cross_entropy(merged,self.packed.labels[0],reduction='none')*self.packed.loss_mask[0]).sum()/count
        baseline.backward();packed.backward()
        torch.testing.assert_close(baseline,packed,atol=1e-12,rtol=1e-12)
        for source,original in zip(self.sources,originals,strict=True):
            torch.testing.assert_close(merged.grad[source.target_start:source.target_end],
                                       original.grad[:source.source_physical],atol=1e-12,rtol=1e-12)
        self.assertFalse(bool(merged.grad[23:].any()))

    def test_loss_counts_all_thirteen_and_overflow_guard(self):
        counts=[batch_loss_counts(x) for x in self.samples]
        combined=batch_loss_counts(self.packed)
        self.assertEqual(combined.ce,sum(c.ce for c in counts))
        self.assertEqual(combined.mtp,sum(c.mtp for c in counts))
        self.assertEqual(combined.qsa,tuple(sum(c.qsa[j] for c in counts) for j in range(13)))
        with self.assertRaisesRegex(ValueError,'truncate'):
            pack_module.pack_group(self.samples,target_length=22,pad_token_id=7)

    def test_rejects_image_patch_mismatch_and_invalid_positions(self):
        self.samples[0].pixel_values=self.samples[0].pixel_values[:-1]
        with self.assertRaisesRegex(ValueError,'image grid/patches'):
            pack_module.pack_group(self.samples,target_length=32,pad_token_id=7)
        self.samples[0]=make_sample(0,(3,3),8,[(1,1,2),(1,2,2)])
        self.samples[0].position_ids=None
        with self.assertRaisesRegex(ValueError,'mRoPE positions'):
            pack_module.pack_group(self.samples,target_length=32,pad_token_id=7)

    def test_fixed_numeric_gate_rejects_shape_nan_and_undefined_relative(self):
        ref=torch.tensor([1.,-1.])
        self.assertIsNone(gate.compare_tensor('x',ref,ref.clone(),rtol=.05))
        self.assertIsNone(gate.compare_tensor('x',ref,ref+0.01,rtol=.05))
        self.assertIsNotNone(gate.compare_tensor('x',ref,ref+0.1,rtol=.05))
        self.assertEqual(gate.compare_tensor('x',ref,torch.tensor([1.]),rtol=.05)['reason'],'shape_or_nonfinite')
        self.assertEqual(gate.compare_tensor('x',ref,torch.tensor([1.,float('nan')]),rtol=.05)['reason'],'shape_or_nonfinite')
        zero_failure=gate.compare_tensor('x',torch.zeros(1),torch.tensor([1e-9]),rtol=.05)
        self.assertIsNone(zero_failure['rel_l2'])

    def test_router_gate_detects_dropped_and_changed_real_token(self):
        originals=[];packed=torch.zeros(32,12,dtype=torch.bool)
        for source,batch in zip(self.sources,self.samples,strict=True):
            route=torch.zeros(batch.input_ids.shape[1],12,dtype=torch.bool)
            route[:,:10]=True
            originals.append(route)
            packed[source.target_start:source.target_end]=route[:source.source_physical]
        self.assertEqual(gate.compare_valid_routes('router',originals,packed,self.sources),[])
        changed=packed.clone();changed[0,0]=False;changed[0,10]=True
        self.assertEqual(gate.compare_valid_routes('router',originals,changed,self.sources)[0]['name'],
                         'router_exact:router:0')
        dropped=packed.clone();dropped[0,0]=False
        self.assertTrue(any('router_not_top10' in x['name'] for x in
                            gate.compare_valid_routes('router',originals,dropped,self.sources)))
        # Padding routing is intentionally not part of the valid-token gate.
        padding=packed.clone();padding[23:,0]=True
        self.assertEqual(gate.compare_valid_routes('router',originals,padding,self.sources),[])


if __name__=='__main__':unittest.main()
