"""Optional integration: combine real GA1 rank records into a synthetic GA4.

Run with FLASH_MFU_GA1_FIXTURE pointing to the archived 5eotsg54 ``inputs``.
This is an aggregation test, not evidence of a real GA4 training result.
"""
import json
import os
from argparse import Namespace
from pathlib import Path

import pytest

from tools.estimate_flash_mfu_window import run


@pytest.mark.skipif(not os.environ.get('FLASH_MFU_GA1_FIXTURE'), reason='archived real trace not provided')
def test_ga4_aggregation_matches_four_ga1_steps(tmp_path):
    source = Path(os.environ['FLASH_MFU_GA1_FIXTURE'])
    nodes = [tmp_path / 'node0', tmp_path / 'node1']
    for node in nodes:
        (node / 'trace').mkdir(parents=True)
        (node / 'router_metrics').mkdir()
    for rank in range(16):
        name = f'dp_rank_{rank:05d}.jsonl'
        src, dst = source / f'node{rank // 8}', nodes[rank // 8]
        traces = [json.loads(line) for line in (src / 'trace' / name).read_text().splitlines()]
        routes = [json.loads(line) for line in (src / 'router_metrics' / name).read_text().splitlines()]
        traces = [r for r in traces if 5 <= r['iteration'] <= 8]
        routes = [r for r in routes if 5 <= r['iteration'] <= 8]
        assert len(traces) == len(routes) == 4
        for i, row in enumerate(traces):
            row.update(iteration=1, optimizer_step=1, global_id=i, vision_forwards=4)
        (dst / 'trace' / name).write_text(''.join(json.dumps(row) + '\n' for row in traces))
        merged = routes[0]
        merged.update(iteration=1, global_id=0, first_global_slot=0, microbatches=4)
        for entry in merged['layers']:
            remaining = [next(x for x in row['layers'] if x['layer'] == entry['layer']) for row in routes[1:]]
            for key in ('tokens', 'useful_tokens', 'useful_assignments', 'expected_assignments',
                        'actual_assignments', 'omitted_assignments'):
                entry[key] += sum(item[key] for item in remaining)
            for item in remaining:
                entry['expert_counts'] = [a + b for a, b in zip(entry['expert_counts'], item['expert_counts'], strict=True)]
        (dst / 'router_metrics' / name).write_text(json.dumps(merged) + '\n')
    log = tmp_path / 'synthetic.log'
    log.write_text('iteration 1/ 1 | elapsed time per iteration (ms): 1000.0 | number of skipped iterations: 0 | number of nan iterations: 0\n')
    common = dict(model_config=str(source / 'model' / 'config.json'),
                  weight_shapes=str(source / 'model' / 'weight_shapes.json'), world=16,
                  ranks_per_node=8, seqlen=2048, peak=989., engram_mode='frozen', window_json=None)
    baseline = run(Namespace(**common, node_training=[str(source/'node0'), str(source/'node1')],
                             log=str(source/'node1'/'train.log'), first=5, last=8, ga=1))
    combined = run(Namespace(**common, node_training=[str(x) for x in nodes],
                             log=str(log), first=1, last=1, ga=4))
    assert combined['observed'] == baseline['observed']
    assert combined['dominant_flops'] == baseline['dominant_flops']
    assert combined['dominant_flops_by_component'] == baseline['dominant_flops_by_component']
