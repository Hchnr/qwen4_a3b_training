"""Real Action58 rank-0/DP16 simulation; emits only aggregate counts.

No GPU or cross-rank claim. It reads captions/images internally but never emits
sample text, tensors, dataset paths, or window keys. Failures are redacted.
"""
from contextlib import ExitStack,redirect_stdout,redirect_stderr
from unittest.mock import patch
import argparse,hashlib,json,sys,torch
from qwen_sft.config import load_run_settings
from qwen_sft.data.action58 import LoaderRuntime,build_action58_loader
from qwen_sft.megatron.flash_next.update_batch import batch_loss_counts
from qwen_sft.data import action58

torch.set_num_threads(1)
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--config',default='configs/run/flash_next_16gpu_2k_weighted_frozen_engram_ga4.toml')
args=parser.parse_args()
settings=load_run_settings(args.config)
assert settings.data.mode=='weighted' and settings.gradient_accumulation(16)==4

def digest(t):
 t=t.detach().cpu().contiguous();h=hashlib.sha256(f'{t.dtype}/{tuple(t.shape)}'.encode());h.update(t.numpy().tobytes());return h.hexdigest()
def fake_gather(out,value,group=None):out[:]=[value]*16

def do_update(loader,step):
 signatures=[];identities=[];counts=[]
 for _ in range(4):
  batch=next(loader);record=loader.pending[-1];items=record.samples or (record,)
  counts.append(batch_loss_counts(batch))
  signatures.append((digest(batch.input_ids),digest(batch.labels),digest(batch.loss_mask),digest(batch.pixel_values),
    digest(batch.image_grid_thw),tuple(batch.segment_lengths),batch.lengths.physical,
    tuple((x.candidate.source,x.key,x.candidate.epoch,x.candidate.index,x.chunk) for x in items)))
  identities.extend((x.candidate.source,x.key) for x in items)
 loader.commit_update(step)
 return signatures,identities,counts

try:
 with ExitStack() as stack:
  stack.enter_context(patch.object(action58.dist,'is_initialized',return_value=True))
  stack.enter_context(patch.object(action58.dist,'get_rank',return_value=0))
  stack.enter_context(patch.object(action58.dist,'get_world_size',return_value=16))
  stack.enter_context(patch.object(action58.dist,'all_gather_object',side_effect=fake_gather))
  # Silence dependency/library logs, including any unexpected sample diagnostics.
  import io
  quiet=io.StringIO();stack.enter_context(redirect_stdout(quiet));stack.enter_context(redirect_stderr(quiet))
  r1=LoaderRuntime();loader=build_action58_loader(settings,r1,dp_group=None)
  first,first_ids,c1=do_update(loader,1);saved=loader.save_state()
  expected,ids,c2=do_update(loader,2);state2=loader.save_state();r1.close()
  r2=LoaderRuntime();loader2=build_action58_loader(settings,r2,dp_group=None)
  loader2.restore_state(saved);actual,again,c3=do_update(loader2,2);state2_again=loader2.save_state();r2.close()
  if actual!=expected or ids!=again or c2!=c3 or state2!=state2_again:
   raise AssertionError('actual weighted replay differed')
  result={'status':'PASS','scope':'real Action58, one simulated rank0 of DP16; no cross-rank or checkpoint file',
          'optimizer_updates':2,'microbatches':8,'replayed_microbatches':4,
          'source_count_seen':len({x[0] for x in first_ids+ids}),
          'unique_source_window_pairs':len(set(first_ids+ids)),'sample_count':len(first_ids+ids),
          'local_ce_tokens':sum(x.ce for x in c1+c2),'local_mtp_tokens':sum(x.mtp for x in c1+c2),
          'local_qsa_queries':sum(sum(x.qsa) for x in c1+c2),
          'resume_batch_hash_and_cursor_state_match':True,
          'limitations':['mocked DP collectives; not a 16 rank test','only a small sampled data prefix',
                         'not end-to-end model/optimizer checkpoint recovery']}
 print(json.dumps(result,sort_keys=True))
except Exception as e:
 print(json.dumps({'status':'INCOMPLETE','error_type':type(e).__name__,'detail':'redacted to avoid emitting sample content'}))
 sys.exit(1)
