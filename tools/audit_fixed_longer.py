"""Read local fixed-budget full-row run artifacts on the owning node. Emit an audited 24-step or short control."""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import math
import os
import sys
from pathlib import Path
import statistics

BASE = Path(os.environ.get("QWEN35_AUDIT_BASE", "/share-mixed/project/eai_pwm/home/hcr/tmp/qwen35-bf16.PXjBhe")).resolve()
sys.path.insert(0, str(BASE))
import report_loader_stats as loader
NODES = Path(os.environ.get("QWEN35_AUDIT_NODES", "/tmp/qwen35-bf16-PXjBhe"))


def load_performance_analyzer(paired, *, current=False):
    # Paired traces must be interpreted by this revision's GA2-aware analyzer.
    path = (Path(__file__).resolve().with_name("compare_performance.py") if paired or current
            else BASE / "src-73ec4da" / "tools/compare_performance.py")
    spec = importlib.util.spec_from_file_location("pair_perf" if paired else "original_perf", path)
    analyzer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(analyzer)
    return analyzer


def same(a, b, epsilon=1e-9):
    return math.isclose(a, b, rel_tol=epsilon, abs_tol=epsilon)


def summary(xs):
    ordered = sorted(xs)
    def percentile(q):
        pos = q * (len(ordered) - 1)
        i = int(pos)
        return ordered[i] + (pos-i) * (ordered[min(i+1, len(ordered)-1)] - ordered[i])
    return dict(mean=statistics.mean(xs), p50=percentile(0.5), p95=percentile(.95), maximum=max(xs))


def digest(row):
    return hashlib.sha256(json.dumps(row, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def pack_fingerprint(row, fields):
    # With alignment=1 the collator legitimately omits this optional field;
    # all other fingerprint fields remain required.
    return digest({key: row.get(key) if key == 'logical_segment_lengths' else row[key] for key in fields})


def totals(packs):
    values = {field: sum(p[field] for p in packs) for field in ('num_questions','physical_sequence_length','sequence_length','padding_tokens','supervised_tokens','vision_tokens')}
    values.update(padding_fraction=values['padding_tokens']/values['physical_sequence_length'],
                  min_padding_per_pack=min(p['padding_tokens'] for p in packs), max_padding_per_pack=max(p['padding_tokens'] for p in packs),
                  pack_count=len(packs))
    return values


def validated_longer_ga(budget, actual_ga, *, paired=False):
    # A short 16K reference can be replayed to verify against the original auditor.
    expected = {16128: 4, 24576: 3, 32256: 2}
    if type(paired) is not bool:
        raise ValueError("paired must be boolean")
    if paired:
        if (budget, actual_ga) != (16128, 2):
            raise ValueError(f"Unexpected paired-pack geometry: {budget=}, {actual_ga=}")
        return 4  # logical pack slots, not physical model calls
    if budget not in expected or actual_ga != expected[budget]:
        raise ValueError(f"Unexpected long-pack budget or GA: {budget=}, {actual_ga=}")
    return actual_ga


def validate_window(steps, warmup):
    # The eight-step probe has just four timed steps under the current runner;
    # never compare that screening window to a 24-step result as a long run.
    if (steps, warmup) not in ((8, 1), (8, 4), (24, 4)):
        raise ValueError(f"Unexpected timing window: {steps=}, {warmup=}")


def audit(label):
    p = NODES/label
    assert (p/'exit').read_text().strip() == '0'
    compiled_perf = json.loads((p/'performance.json').read_bytes())
    cached = compiled_perf['runs'][label]
    warm, n = cached['warmup_steps'], cached['steps']
    assert compiled_perf['status'] == cached['status'] == 'PASS'
    validate_window(n, warm)
    raw_config = json.loads((p/'run'/'run_config.json').read_text())
    requested_pair = raw_config['settings']['train'].get('pair_fixed_packs', False)
    analyzer = load_performance_analyzer(requested_pair, current=os.environ.get("QWEN35_AUDIT_CURRENT_ANALYZER") == "1")
    native, config, rows = analyzer._run_result(p/'run',p/'train.log',warm,None,None)
    cfg = config['settings']
    budget = cfg['sft']['pack_token_budget']
    paired = cfg['train'].get('pair_fixed_packs', False)
    ga = validated_longer_ga(budget, config['gradient_accumulation'], paired=paired)
    assert all(row["physical_sequence_length"] == budget for row in rows.values())
    assert config['world_size'] == 8 and cfg['train']['global_batch_size'] == 8*ga
    assert cfg['train']['micro_batch_size'] == (2 if paired else 1)
    assert config['gradient_accumulation'] == ga // cfg['train']['micro_batch_size']
    assert cfg['train']['precision']=='bf16' and not cfg['train']['fp8'] and not cfg['train']['optimizer_cpu_offload'] and cfg['parallel']['torch_fsdp2'] and cfg['model']['trainable']=='all'
    assert native['steps'] == n and len(rows)==n*ga*8 and set(rows)=={(r,s) for r in range(8) for s in range(ga*n)}
    official = analyzer._qwen38_mfu(native,config,rows,989.4)
    for field in ['useful_tflop_sum','useful_mfu_percent','timed_seconds_sum','lm_head_tokens']:
        assert same(official[field],cached['mfu'][field]),field
    assert official['lm_head_rows']=='nonpadding'
    tele = [json.loads(l) for l in (p/'run/telemetry/steps.jsonl').read_bytes().splitlines()]
    assert len(tele)==n and [v['iteration'] for v in tele]==list(range(1,n+1))
    digest_fields = (*analyzer._SAMPLE_FIELDS,*analyzer._PACK_FIELDS,'action_rows','action_scalars','camera_valid','media_delta_s','requested_rows','state_dims','rank','global_id','skips')
    ids=list(range(warm+1,n+1)); target=tuple(row for row in rows.values() if row['iteration']>warm)
    hashes={};memory={};pack_fingerprints={};loaders={};probes={};init_probes={}
    for rank in range(8):
        packs=[rows[rank,j] for j in range(n*ga)]
        pack_fingerprints[rank]=[pack_fingerprint(row, digest_fields) for row in packs]
        hashes[rank]=digest(pack_fingerprints[rank])
        loaders[rank]={}
        changed=Counter();by_step={}
        for j in range(n):
            group=packs[j*ga:(j+1)*ga]; representative=group[-1]
            assert all((row['rank'], row['iteration'],row['optimizer_step'])==(rank,j+1,j+1) for row in group)
            assert all(('loader_stats' in row) == (i==ga-1) for i,row in enumerate(group))
            assert all(math.isfinite(float(row[k])) for row in group for k in ['loss','grad_norm','local_loss_sum'])
            # The trainer attaches the global norm/loss after successful optimizer updates.
            assert all(same(row['grad_norm'],tele[j]['grad_norm']) and same(row['loss'],tele[j]['loss']) and same(row['lr'],tele[j]['learning_rate']) for row in group)
            if j==0: init_probes[rank]={k:v['sample_sha256'] for k,v in representative['parameter_probes'].items()}
            changing=[]
            for k,v in representative['parameter_probes'].items():
                if v['changed_values']>0:
                    changed[k]+=1; changing.append(k)
            by_step[j+1]=changing
            s=representative['loader_stats']
            assert s['collate_calls']==ga and s['future_ready']+s['future_not_ready']>0
            loaders[rank][j+1]=s
        probes[rank]=dict(steps_with_changes_per_component=changed, components_changed_per_update=by_step)
        end=packs[-1];before=packs[ga*warm-1]
        memory[rank]=dict(peak_allocated_gib=end['cuda_peak_allocated']/2**30,peak_reserved_gib=end['cuda_peak_reserved']/2**30,retries=end['cuda_alloc_retries'],
                          retries_in_timed_window=end['cuda_alloc_retries']-before['cuda_alloc_retries'],ooms=end['cuda_ooms'],
                          graphs_after_first=packs[0]['dynamo_counters']['unique_graphs'],graphs_end=end['dynamo_counters']['unique_graphs'],
                          new_graphs_timed=end['dynamo_counters']['unique_graphs']-before['dynamo_counters']['unique_graphs'])
        for field in ['cuda_peak_allocated','cuda_peak_reserved','cuda_alloc_retries','cuda_ooms']:
            series=[v[field] for v in packs];assert series==sorted(series),field
    reconstructed=[]
    for i in range(n):
        block=[rows[r,j] for r in range(8) for j in range(i*ga,(i+1)*ga)]
        assert all(v['local_loss_tokens']==v['supervised_tokens'] for v in block)
        if cfg['data'].get('balance_fixed_packs'):
            assert {(v['execution_rank'],v['execution_microbatch']) for v in block} == {(r,k) for r in range(8) for k in range(ga)}
        ce=math.fsum(v['local_loss_sum'] for v in block)/sum(v['local_loss_tokens'] for v in block)
        reconstructed.append(abs(ce-tele[i]['loss']))
    assert max(reconstructed) < 2e-6
    changed_ids=[i for i in range(1,n+1) if any(probes[r]['components_changed_per_update'][i] for r in range(8))]
    assert changed_ids == list(range(2,n+1))
    sections = {}
    for name, steps in [('first',[1]),('after_first',list(range(2,n+1))),('formal',ids)]:
        blocks={r:{i:loaders[r][i] for i in steps} for r in range(8)}
        a=loader.summarize(blocks);next_seconds=[tele[i-1]['phase_seconds']['dataloader_next'] for i in steps]
        # Telemetry hooks TransactionalLoader.__next__, which is called once
        # per logical pack even when two are combined in one model forward.
        assert all(tele[i-1]['phase/dataloader_next_calls']==ga for i in steps)
        seconds=sum(native['step_seconds'][i] for i in steps)
        a['rank0_native_next_seconds']=summary(next_seconds);a['rank0_native_next_pct_of_timed_seconds']=100*sum(next_seconds)/seconds
        sections[name]=a
    with_lrs=lambda k:[v[k] for v in tele]
    allpacks=list(rows.values()); allocated=[v['peak_allocated_gib'] for v in memory.values()]
    assert same(max(allocated),cached['max_trace_allocated_gib'])
    result=dict(label=label,node=str(NODES),run=str(p/'run'),code_sha256=config['code_sha256'],config_sha256=config['config_sha256'],package_versions=config['packages'],
                megatron_revision=config['megatron_revision'],config_settings=cfg,train_iters=n,
                ga=config['gradient_accumulation'],physical_ga=config['gradient_accumulation'],logical_pack_slots_per_rank=ga,
                packs_per_model_call=cfg['train']['micro_batch_size'],dp=8,gbs=8*ga,pack=budget,timed_steps=ids,
                input_fp_sha256=digest(hashes),per_rank_input_sha256=hashes,pack_fingerprints=pack_fingerprints,all_packs=totals(allpacks),timed_packs=totals(target),
                useful=official,native_step_seconds=native['step_seconds'],steady=native['steady'],
                max_rank_local_reconstructed_loss_abs_error=max(reconstructed),loss=with_lrs('loss'),grad_norm=with_lrs('grad_norm'),lr=with_lrs('learning_rate'),native_updates=n,skipped=0,nonfinite=0,
                parameter_probe_updates=changed_ids,initial_probes=init_probes,probes=probes,per_rank_memory=memory,loader=sections,loader_updates=loaders)
    dest=BASE/(label+'-longer-audit');dest.mkdir(exist_ok=False)
    out=dest/'replay-audit.json';tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');tmp.replace(out)
    print(label,official['useful_mfu_percent'],result['input_fp_sha256'],result['timed_packs'],flush=True)
    return result



if __name__=='__main__':
    import sys
    for label in sys.argv[1:]:
        audit(label)
