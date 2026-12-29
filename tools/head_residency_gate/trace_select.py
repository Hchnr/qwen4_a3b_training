"""Select execution ranks from all data-owner trace files; fail on any missing/duplicate slot."""
import json


def select_training_rows(trace_dir, iteration):
    selected={}
    for owner in range(8):
        path=trace_dir/f'dp_rank_{owner:05d}.jsonl'
        with path.open() as f:
            for line in f:
                row=json.loads(line)
                if row['iteration']!=iteration:continue
                if row['rank']!=owner:raise ValueError(f'trace owner mismatch in {path}')
                key=(row['execution_rank'],row['execution_microbatch'])
                if key in selected:raise ValueError(f'duplicate execution coordinate {key}')
                selected[key]=(path,row)
    expected={(rank,slot) for rank in range(8) for slot in range(4)}
    if selected.keys()!=expected:
        raise ValueError(f'wrong execution coordinates: missing={expected-selected.keys()}, extra={selected.keys()-expected}')
    return selected
