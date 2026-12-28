"""Opt-in diagnostic for FlashQLA cache identity; never enabled by recipes.

Counts read the pinned cache's own closure, without copying/synchronizing device
contents or changing cache keys/results. Diagnostic wall time is *not* a benchmark.
"""
from collections import Counter
from contextlib import ExitStack
from functools import wraps
import json
import os
from pathlib import Path
import time
from unittest.mock import patch
import weakref

_PROBE = None


def _entries_cell(fn):
    cells = dict(zip(fn.__code__.co_freevars, fn.__closure__ or (), strict=True))
    if "cache_entries" not in cells or not isinstance(cells["cache_entries"].cell_contents, list):
        raise RuntimeError("Unrecognized FlashQLA tensor_cache closure")
    return cells["cache_entries"]


def _cache_hit(entries, args, kwargs, same):
    for last_args, last_kwargs, _value, _static in entries:
        if (len(args) == len(last_args) and len(kwargs) == len(last_kwargs)
            and all(same(a, b) for a, b in zip(args, last_args))
            and all(k in last_kwargs and same(v, last_kwargs[k]) for k, v in kwargs.items())):
            return True
    return False


class MetadataProbe:
    def __init__(self, index, rank, out, is_recompute):
        self.rank = rank
        self.is_recompute = is_recompute
        self.out = Path(out) / f"rank-{rank}.jsonl"
        self.stream = self.out.open("x", buffering=1)
        self.stack = ExitStack()
        self.step = None
        self.records = None
        self.by_id = None
        self.unmatched_gdn = self.unmatched_cache = 0
        names = ("_fallback_prepare_chunk_indices", "_fallback_prepare_chunk_offsets")
        # Validate all closures before changing either function.
        try:
            originals = [(name, getattr(index, name), _entries_cell(getattr(index, name))) for name in names]
        except Exception:
            self.stream.close()
            raise
        for name, original, cell in originals:
            @wraps(original)
            def observe(*args, _name=name, _original=original, _cell=cell, **kwargs):
                hit = _cache_hit(_cell.cell_contents, args, kwargs, index._same_key)
                started = time.perf_counter_ns()
                try:
                    return _original(*args, **kwargs)
                finally:
                    elapsed = time.perf_counter_ns() - started
                    offsets = args[0] if args else kwargs.get("cu_seqlens")
                    self.cache_call(_name, offsets, hit, elapsed)
            self.stack.enter_context(patch.object(index, name, observe))

    def begin_step(self, step):
        if self.step is not None:
            raise RuntimeError("Metadata probe step overlap")
        self.step, self.records, self.by_id = step, [], {}
        self.unmatched_gdn = self.unmatched_cache = 0

    def begin_microbatch(self, packed):
        if self.step is None:
            raise RuntimeError("Metadata probe called outside a step")
        expected = [t for t in (packed.cu_seqlens_q, packed.cu_seqlens_kv,
                    packed.cu_seqlens_q_padded, packed.cu_seqlens_kv_padded) if t is not None]
        unique = []
        for t in expected:
            if not any(t is u for u in unique):
                unique.append(t)
        record = {"microbatch": len(self.records), "expected_offset_objects": len(unique),
                  "gdn_forward": 0, "gdn_recompute": 0, "gdn_unknown": 0,
                  "version_mismatch": 0, "prepared_seen": 0, "cache": {}}
        self.records.append(record)
        for t in unique:
            self.by_id[id(t)] = (weakref.ref(t), getattr(t, "_version", None), record)

    def _record(self, tensor):
        item = self.by_id.get(id(tensor)) if self.by_id is not None else None
        if item is None or item[0]() is not tensor:
            return None
        if getattr(tensor, "_version", None) != item[1]:
            item[2]["version_mismatch"] += 1
        return item[2]

    def gdn(self, offsets):
        record = self._record(offsets)
        if record is None:
            if self.step is not None:
                self.unmatched_gdn += 1
            if self.records:
                self.records[-1]["gdn_unknown"] += 1
            return
        record["prepared_seen"] += int(hasattr(offsets, "_flash_qla_prepared_varlen"))
        record["gdn_recompute" if self.is_recompute() else "gdn_forward"] += 1

    def cache_call(self, name, offsets, hit, elapsed):
        record = self._record(offsets)
        if record is None:
            # Count separately; never claim this unknown object belongs to a pack.
            if self.step is not None:
                self.unmatched_cache += 1
            if self.records:
                self.records[-1]["cache"].setdefault("unmatched", 0)
                self.records[-1]["cache"]["unmatched"] += 1
            return
        key = f"{name}:{'hit' if hit else 'miss'}"
        item = record["cache"].setdefault(key, {"calls": 0, "cpu_wall_ns": 0})
        item["calls"] += 1
        item["cpu_wall_ns"] += elapsed

    def end_step(self, step):
        if step != self.step:
            raise RuntimeError("Metadata probe step mismatch")
        totals = Counter()
        for record in self.records:
            for name, value in record["cache"].items():
                if isinstance(value, dict):
                    totals[name] += value["calls"]
        print(json.dumps({"rank": self.rank, "step": step, "microbatches": self.records,
                          "unmatched_gdn": self.unmatched_gdn, "unmatched_cache": self.unmatched_cache,
                          "cache_call_totals": dict(totals)}, sort_keys=True), file=self.stream)
        self.step = self.records = self.by_id = None

    def close(self):
        self.stack.close()
        self.stream.close()


def install():
    global _PROBE
    out = os.environ.get("QWEN35_FLASHQLA_METADATA_TRACE_DIR")
    if not out:
        return
    if _PROBE is not None:
        raise RuntimeError("Metadata probe already installed")
    from flash_qla.utils import index
    from megatron.core.activation_policy.recompute.checkpointing import is_activation_recomputing
    _PROBE = MetadataProbe(index, int(os.environ["RANK"]), out, is_activation_recomputing)


def get_probe():
    if _PROBE is None:
        raise RuntimeError("Metadata probe requested but not installed")
    return _PROBE
