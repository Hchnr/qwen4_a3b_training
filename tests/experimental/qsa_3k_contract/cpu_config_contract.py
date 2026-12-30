"""CPU contract for actual FlashNextVLModelConfig and builder adapter forwarding."""
import json
from pathlib import Path
from unittest.mock import patch
import torch
from transformers import Qwen4ExpConfig
from megatron.bridge import AutoBridge
from megatron.bridge.models.qwen.qwen4_moe.validation.proxy import proxy_config
from qwen_sft.megatron.flash_next import builder
from qwen_sft.megatron.flash_next.model_config import flash_next_config_from_hf, FlashNextVLModelConfig

raw=json.loads(Path('/share-mixed/project/eai_pwm/models/Qwen3.8-Flash-Next--de4b8e4/config.json').read_text())
cfg=proxy_config(raw)
cfg['text_config']['num_hidden_layers']=48
cfg['text_config']['layer_types']=raw['text_config']['layer_types']
cfg['text_config']['num_experts_per_tok']=10
cfg['text_config']['max_position_embeddings']=3072
cfg['text_config']['indexer_budget']=2048
base=AutoBridge.from_hf_config(Qwen4ExpConfig.from_dict(cfg)).get_model_config()
t=base.transformer
for k,v in [('tensor_model_parallel_size',1),('pipeline_model_parallel_size',1),('context_parallel_size',1),
            ('expert_model_parallel_size',1),('expert_tensor_parallel_size',1),('moe_router_load_balancing_type','none'),
            ('moe_aux_loss_coeff',0.0),('bf16',True),('params_dtype',torch.bfloat16),('perform_initialization',False),
            ('use_cpu_initialization',False),('ple_embedding_sharding','ep'),('ple_freeze_ngram_embeddings',True),
            ('moe_single_grouped_weight',False),('moe_single_grouped_bias',False),('calculate_per_token_loss',True)]:
    setattr(t,k,v)
base.seq_length=3072
base.init_model_with_meta_device=False
for flag in (False, True):
    model=flash_next_config_from_hf(base,query_chunk=64,packed_shortcut=flag)
    assert type(model) is FlashNextVLModelConfig and model.qsa_packed_shortcut is flag
    assert model.transformer is not base.transformer
    assert model.transformer.qsa_indexer_budget==2048 and model.transformer.qsa_indexer_compress_ratio==4
    assert model.seq_length==3072 and model.qsa_query_chunk==64
    model.validate()
    sentinel=object()
    with patch.object(builder,'build_flash_next_vl_model',return_value=sentinel) as target:
        assert builder.FlashNextVLModelBuilder(model).build_model('test-pg') is sentinel
        assert target.call_args.args[0] is model and target.call_args.args[1]=='test-pg'
        assert target.call_args.args[0].qsa_packed_shortcut is flag
        assert target.call_args.kwargs['query_chunk']==64
    print('PASS config factory, validate and real adapter forwards flag',flag,flush=True)
try: flash_next_config_from_hf(base,query_chunk=64,packed_shortcut='1')
except ValueError: print('PASS rejects non-boolean flag',flush=True)
else: raise AssertionError('invalid flag accepted')
try: builder.FlashNextVLModelBuilder(base).build_model('test-pg')
except TypeError: print('PASS builder rejects unwrapped base config',flush=True)
else: raise AssertionError('invalid base config accepted')
print('No real model or GPU created; per-layer flags require actual model audit.')
