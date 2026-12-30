"""Pure-CPU packing probe; not wired into training or a dataset iterator.

Merge the real prefix of fixed-length, batch-one samples into one longer
batch-one sample. Existing document boundaries, labels, masks, mRoPE positions,
visual patch order and grid order are preserved. Only trailing padding is
removed and a new trailing padding segment is appended; tokens are never
truncated. Full model, data-loader, GPU and checkpoint semantics remain untested.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import torch

from qwen_sft.megatron.flash_next.update_batch import batch_loss_counts


@dataclass(frozen=True)
class PackSource:
    sample: int
    source_physical: int
    target_start: int
    target_end: int
    segments: tuple[int, ...]
    image_start: int
    image_end: int
    patch_start: int
    patch_end: int


def _padding_segments(batches, tail):
    # A single giant padding segment can increase max_seqlen and switch the
    # native QSA path, even though it contributes no supervised tokens.
    if tail<=0:return ()
    bound=max(max(tuple(b.segment_lengths) or tuple(n for n in
                 (b.lengths.physical,b.input_ids.shape[1]-b.lengths.physical) if n)) for b in batches)
    count,remainder=divmod(tail,bound)
    return (bound,)*count+((remainder,) if remainder else ())


def assert_packed_identity(batches, packed, sources):
    """Fail closed if any source boundary or tensor slice was changed."""
    if len(batches)!=len(sources):raise RuntimeError('source count changed')
    cursor=image_cursor=patch_cursor=0;segments=[]
    for index,(batch,source) in enumerate(zip(batches,sources,strict=True)):
        real,_=_real_segments(batch);physical=batch.lengths.physical
        expected=PackSource(index,physical,cursor,cursor+physical,real,image_cursor,
                            image_cursor+batch.image_grid_thw.shape[0],patch_cursor,
                            patch_cursor+batch.pixel_values.shape[0])
        if source!=expected:raise RuntimeError('source boundaries changed')
        for name in ('input_ids','labels','loss_mask'):
            if not torch.equal(getattr(packed,name)[:,cursor:cursor+physical],getattr(batch,name)[:,:physical]):
                raise RuntimeError('packed '+name+' changed')
        for name,actual,original in (
            ('mRoPE',packed.position_ids[:,:,cursor:cursor+physical],batch.position_ids[:,:,:physical]),
            ('image grids',packed.image_grid_thw[source.image_start:source.image_end],batch.image_grid_thw),
            ('image patches',packed.pixel_values[source.patch_start:source.patch_end],batch.pixel_values)):
            if not torch.equal(actual,original):raise RuntimeError('packed '+name+' changed')
        cursor=source.target_end;image_cursor=source.image_end;patch_cursor=source.patch_end
        segments.extend(real)
    tail=packed.input_ids.shape[1]-cursor
    segments.extend(_padding_segments(batches,tail))
    if (tail<0 or packed.lengths.physical!=cursor or tuple(segments)!=tuple(packed.segment_lengths)
            or image_cursor!=packed.image_grid_thw.shape[0] or patch_cursor!=packed.pixel_values.shape[0]
            or bool(packed.loss_mask[:,cursor:].any())):
        raise RuntimeError('packed document or padding boundaries changed')


def _real_segments(batch):
    # Uses production validation for binary loss mask and prefix/segments.
    counts=batch_loss_counts(batch)
    seq=batch.input_ids.shape[1]
    physical=batch.lengths.physical
    segments=tuple(batch.segment_lengths) or tuple(n for n in (physical,seq-physical) if n)
    offset=0;real=[]
    for length in segments:
        end=offset+length
        if end<=physical:real.append(length)
        elif offset<physical:raise ValueError('padding begins within a document')
        offset=end
    if offset!=seq or sum(real)!=physical:
        raise ValueError('invalid sample segment coverage')
    return tuple(real),counts


def pack_group(batches,*,target_length,pad_token_id):
    if not batches or type(target_length) is not int or target_length<=0:
        raise ValueError('nonempty input and positive fixed target length required')
    if type(pad_token_id) is not int or pad_token_id<0:
        raise ValueError('pad token must be an explicit nonnegative integer')
    ids=[];labels=[];loss=[];positions=[];pixels=[];grids=[];segments=[];sources=[];source_counts=[]
    cursor=0;image_cursor=0;patch_cursor=0;dtype_signature=None
    for index,batch in enumerate(batches):
        if (batch.input_ids.ndim!=2 or batch.input_ids.shape[0]!=1
                or batch.labels.shape!=batch.input_ids.shape
                or batch.loss_mask.shape!=batch.input_ids.shape
                or batch.input_ids.device.type!='cpu' or batch.labels.device.type!='cpu'
                or batch.loss_mask.device.type!='cpu'):
            raise ValueError('batch must contain CPU batch-one ids, labels and loss mask')
        seq=batch.input_ids.shape[1];physical=batch.lengths.physical
        if (not isinstance(batch.position_ids,torch.Tensor) or batch.position_ids.device.type!='cpu'
                or tuple(batch.position_ids.shape)!=(3,1,seq)):
            raise ValueError('each sample requires explicit CPU mRoPE positions')
        grid=batch.image_grid_thw;pixel=batch.pixel_values
        if (not isinstance(grid,torch.Tensor) or grid.device.type!='cpu' or grid.ndim!=2
                or grid.shape[1]!=3 or not grid.numel() or not bool((grid>0).all())
                or not isinstance(pixel,torch.Tensor) or pixel.device.type!='cpu'
                or pixel.ndim<2 or not pixel.numel() or int(grid.prod(dim=1).sum())!=pixel.shape[0]):
            raise ValueError('each sample must have aligned nonempty CPU image grid/patches')
        sig=(batch.input_ids.dtype,batch.labels.dtype,batch.loss_mask.dtype,batch.position_ids.dtype,
             pixel.dtype,tuple(pixel.shape[1:]),grid.dtype)
        if dtype_signature is None:dtype_signature=sig
        if sig!=dtype_signature:raise ValueError('sample tensor dtypes or patch shape differ')
        current_segments,counts=_real_segments(batch)
        if physical<=0 or not current_segments:
            raise ValueError('empty real sample is unsupported')
        end=cursor+physical
        if end>target_length:raise ValueError('target length would truncate real tokens')
        ids.append(batch.input_ids[:,:physical]);labels.append(batch.labels[:,:physical]);loss.append(batch.loss_mask[:,:physical])
        positions.append(batch.position_ids[:,:,:physical]);pixels.append(pixel);grids.append(grid)
        segments.extend(current_segments)
        sources.append(PackSource(index,physical,cursor,end,current_segments,
                                  image_cursor,image_cursor+grid.shape[0],patch_cursor,patch_cursor+pixel.shape[0]))
        image_cursor+=grid.shape[0];patch_cursor+=pixel.shape[0]
        source_counts.append(counts);cursor=end
    tail=target_length-cursor
    def pad2(parts,value):
        out=torch.cat(parts,dim=1)
        if tail:out=torch.cat((out,out.new_full((1,tail),value)),dim=1)
        return out
    packed_positions=torch.cat(positions,dim=2)
    if tail:
        packed_positions=torch.cat((packed_positions,packed_positions.new_zeros((3,1,tail))),dim=2)
        segments.extend(_padding_segments(batches,tail))
    result=SimpleNamespace(input_ids=pad2(ids,pad_token_id),labels=pad2(labels,0),loss_mask=pad2(loss,0),
          lengths=SimpleNamespace(physical=cursor),segment_lengths=tuple(segments),position_ids=packed_positions,
          pixel_values=torch.cat(pixels,dim=0),image_grid_thw=torch.cat(grids,dim=0))
    packed=batch_loss_counts(result)
    expected=(sum(c.ce for c in source_counts),sum(c.mtp for c in source_counts),
              tuple(sum(c.qsa[i] for c in source_counts) for i in range(len(packed.qsa))))
    if (packed.ce,packed.mtp,packed.qsa)!=expected:
        raise RuntimeError('packing changed the CE/MTP/QSA count contract')
    assert_packed_identity(batches,result,sources)
    return result,tuple(sources)
