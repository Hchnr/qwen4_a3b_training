"""Opt-in full row and vision diagnostics; never use for performance measurement."""
from pathlib import Path
from dataclasses import replace

import torch


class PairedPackCapture:
    def __init__(self, root, rank, steps, paired, *, perturb=False):
        if not Path(root).is_absolute() or type(rank) is not int or not 0 <= rank < 8 or not 1 <= steps <= 3:
            raise ValueError("invalid pair capture scope")
        self.directory = Path(root) / f"pack-rank-{rank:05d}"
        self.directory.mkdir(parents=True, exist_ok=False)
        if type(perturb) is not bool or perturb and not paired:
            raise ValueError("document perturbation requires paired diagnostics")
        self.steps, self.paired, self.perturb_enabled, self.calls = steps, paired, perturb, 0
        self.vision_output = None

    def perturb_batch(self, batch):
        if not self.perturb_enabled:
            return batch
        if batch.input_ids.device.type != "cpu" or not batch.segment_lengths:
            raise ValueError("document perturbation needs CPU packed input")
        first_length = (batch.logical_segment_lengths or batch.segment_lengths)[0]
        ids = batch.input_ids.clone()
        candidates = torch.nonzero((ids[0, :first_length] > 10) & (ids[0, :first_length] < 200000), as_tuple=True)[0]
        if not candidates.numel():
            raise ValueError("first document lacks a non-special text token for isolation")
        index = int(candidates[0])
        ids[0, index] = 1 if ids[0, index] != 1 else 2
        return replace(batch, input_ids=ids)

    def vision_hook(self, _module, _args, output):
        if self.vision_output is not None:
            raise RuntimeError("expected exactly one vision model forward per physical call")
        if (not isinstance(output, tuple) or len(output) != 2 or not isinstance(output[0], torch.Tensor)
                or not isinstance(output[1], list) or any(not isinstance(x, torch.Tensor) for x in output[1])):
            raise RuntimeError("unexpected native vision model output")
        self.vision_output = (output[0], *output[1])

    def write(self, batch, output):
        n_parts = 2 if self.paired else 1
        calls_per_step = 4 // n_parts
        if self.calls >= self.steps * calls_per_step or self.vision_output is None:
            raise RuntimeError("unexpected diagnostic call or missing vision output")
        rows = output[0] if isinstance(output, tuple) else output
        if not isinstance(rows, torch.Tensor) or rows.shape != batch.labels.shape or rows.ndim != 2 or rows.shape[0] != 1:
            raise RuntimeError("expected all-row native CE output")
        if rows.shape[1] % n_parts:
            raise RuntimeError("unequal pack widths")
        width = rows.shape[1] // n_parts
        image_tokens = batch.paired_vision_tokens if self.paired else (batch.lengths.image,)
        if len(image_tokens) != n_parts or any(type(x) is not int or x < 0 for x in image_tokens):
            raise RuntimeError("missing per-pack vision geometry")
        if any(x.shape[0] != sum(image_tokens) for x in self.vision_output):
            raise RuntimeError("native vision output does not match the pack token split")
        grid = batch.image_grid_thw.detach().cpu()
        grid_tokens = (grid.prod(dim=1) // 4).tolist()
        cut_grid = [0]
        for n in image_tokens:
            subtotal = 0
            idx = cut_grid[-1]
            while subtotal < n and idx < len(grid_tokens):
                subtotal += grid_tokens[idx]
                idx += 1
            if subtotal != n:
                raise RuntimeError("vision image grids cross a pack boundary")
            cut_grid.append(idx)
        if cut_grid[-1] != len(grid_tokens):
            raise RuntimeError("unassigned vision images")
        segments = batch.segment_lengths
        logical = batch.logical_segment_lengths
        span_ends = [0]
        for width_i in segments:
            span_ends.append(span_ends[-1] + width_i)
        if span_ends[-1] != width * n_parts or any(width * i not in span_ends for i in range(n_parts + 1)):
            raise RuntimeError("document spans cross the original pack boundary")
        boundaries = [span_ends.index(width * i) for i in range(n_parts + 1)]
        vision_offset = 0
        for part in range(n_parts):
            slot = (self.calls % calls_per_step) * n_parts + part
            step = self.calls // calls_per_step + 1
            sl = slice(width * part, width * (part + 1))
            begin, end = boundaries[part:part+2]
            fields = {name: getattr(batch, name)[:, sl].detach().cpu().clone()
                      for name in ("input_ids", "labels", "loss_mask")}
            fields.update(ce_rows=rows[:, sl].detach().float().cpu().clone(),
                          positions=(batch.position_ids[..., sl].detach().cpu().clone()
                                     if batch.position_ids is not None else None),
                          image_grid=grid[cut_grid[part]:cut_grid[part+1]].clone(),
                          segment_lengths=segments[begin:end],
                          logical_segment_lengths=logical[begin:end] if logical else (),
                          vision=[tensor[vision_offset:vision_offset+image_tokens[part]].detach().cpu().clone()
                                  for tensor in self.vision_output])
            path = self.directory / f"step-{step:03d}-slot-{slot:02d}.pt"
            with path.open("xb") as stream:
                torch.save(fields, stream)
            vision_offset += image_tokens[part]
        self.vision_output = None
        self.calls += 1

    def close(self):
        if self.vision_output is not None or self.calls != self.steps * (2 if self.paired else 4):
            raise RuntimeError("incomplete per-pack diagnostic capture")
        with (self.directory / "complete.txt").open("x") as stream:
            stream.write(f"steps={self.steps} original_slots=4 physical_calls={self.calls}\n")
