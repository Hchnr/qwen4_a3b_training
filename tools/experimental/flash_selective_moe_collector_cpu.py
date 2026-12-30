"""Run pinned collector source against a tiny synthetic unit ownership tree.

This checks the real collector's Python implementation, not real Megatron model
types, distributed FSDP hooks, memory residency, or GPU execution.
"""
import ast
from collections.abc import Iterator, Sequence
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple
import sys

from torch import nn


if len(sys.argv) != 2:
    raise SystemExit('usage: flash_selective_moe_collector_cpu.py PATH_TO_PINNED_COLLECTOR.py')
source = Path(sys.argv[1]).read_bytes()
tree = ast.parse(source)
names = {'_SelectiveRecompute', '_SELECTIVE_RECOMPUTES', 'FsdpUnitCollector', '_rerun_submodules'}
selected = []
for node in tree.body:
    if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names:
        selected.append(node)
    if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in node.targets):
        selected.append(node)
assert len(selected) == 4


class TransformerLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(recompute_granularity='full')
        self.is_moe_layer = True
        self.mlp = nn.Module()
        self.mlp.config = SimpleNamespace(recompute_granularity='full')
        self.mlp.moe_layer_recompute = False
        self.mlp.router = nn.Linear(2, 2)
        self.mlp.experts = nn.Linear(2, 2)


class TransformerBlock(nn.Module): pass
class HybridStack(nn.Module): pass
class HyperConnectionHybridLayer(nn.Module): pass
class ShortcutMoEBlock(nn.Module): pass
class MambaLayer(nn.Module): pass
class MultiTokenPredictionLayer(nn.Module): pass


scope = globals().copy()
exec(compile(ast.Module(body=selected, type_ignores=[]), sys.argv[1], 'exec'), scope)
Collector = scope['FsdpUnitCollector']
root = nn.Module()
root.layers = nn.ModuleList([TransformerLayer(), TransformerLayer()])
collector = Collector()
units = collector.collect(root)
assert all(layer in units and layer.mlp.experts in units for layer in root.layers)
assert all(not collector.is_partially_recomputed(layer) for layer in root.layers)
chosen = root.layers[0]
chosen.mlp.config = SimpleNamespace(recompute_granularity='selective')
chosen.mlp.moe_layer_recompute = True
units = collector.collect(root)
assert chosen.mlp.experts in units and root.layers[1].mlp.experts in units
assert collector.is_partially_recomputed(chosen)
assert not collector.is_partially_recomputed(root.layers[1])
assert not collector.is_partially_recomputed(chosen.mlp.experts)
print('PASS: pinned collector Python, synthetic layer ownership; sha256=' + sha256(source).hexdigest())
