import pytest
import torch

from qwen_sft.megatron.flash_next.mfu_runtime import (
    FlashRuntimeAudit, _aggregate_forward_observations, _head_useful_rows, capture_forward, record_head_piece,
)


def test_compact_head_shapes_are_recorded_without_retaining_logits(tmp_path):
    ticks=iter((1.,2.))
    audit=FlashRuntimeAudit(tmp_path,1,rank=0,world_size=1,dp_rank=0,dp_size=1,
                            synchronize=lambda:None,clock=lambda:next(ticks))
    audit.begin(1)
    main=torch.randn(4,1,3,requires_grad=True); mtp=torch.randn(8,1,3,requires_grad=True)
    with capture_forward(audit):
        record_head_piece('main',main,main*2)
        record_head_piece('mtp',mtp,mtp*2)
    assert len(audit.heads)==1 and not audit._head_pieces
    assert audit.heads[0]['main_logits']['shape']==[4,1,3]
    assert audit.heads[0]['mtp_logits']['shape']==[8,1,3]
    assert all(not isinstance(v,torch.Tensor) for v in audit.heads[0].values())
    audit.end()


def test_incomplete_and_duplicate_pieces_fail_closed(tmp_path):
    ticks=iter((1.,2.));audit=FlashRuntimeAudit(tmp_path,1,rank=0,world_size=1,dp_rank=0,dp_size=1,
                                                synchronize=lambda:None,clock=lambda:next(ticks))
    audit.begin(1);t=torch.ones(2,1,1,requires_grad=True)
    audit.observe_head_piece('main',t,t)
    with pytest.raises(ValueError,match='duplicate'): audit.observe_head_piece('main',t,t)
    with pytest.raises(ValueError,match='incomplete'): audit.end()


def test_actual_compact_and_fallback_shapes_are_verified():
    def item(rows):return {'shape':[rows,1,3],'dtype':'torch.bfloat16','requires_grad':True}
    row={'physical_tokens':8,'nonpadding_tokens':8,'supervised_tokens':3,'mtp_supervised_tokens':5,
         'head_execution':{'main':{'mode':'fixed_slots','projected_rows':4,'supervised_rows':3,'useful_rows':3},
                           'mtp':{'mode':'dense_fallback','projected_rows':8,'supervised_rows':5,'useful_rows':7}}}
    h={'microbatch_index':0,'main_hidden':item(4),'main_logits':item(4),
       'mtp_hidden':item(8),'mtp_logits':item(8)}
    r={'gradient_accumulation':1,'microbatches':[row],'head_observations':[h],
       'vision_observations':[], 'qsa_observations':[]}
    result,_ = _aggregate_forward_observations({0:r})
    assert result['observed_heads']=={'main_projected_rows':4,'mtp_projected_rows':8}
    assert _head_useful_rows(row,7)==(3,7)
    assert _head_useful_rows({'nonpadding_tokens':8},7)==(8,7)
    row['head_execution']['mtp']['useful_rows']=8
    with pytest.raises(ValueError,match='useful rows'): _head_useful_rows(row,7)
    row['head_execution']['mtp']['useful_rows']=7
    h['main_logits']=item(8)
    with pytest.raises(ValueError,match='projection rows'):_aggregate_forward_observations({0:r})
