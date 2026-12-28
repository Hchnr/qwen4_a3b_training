"""Temporary tensor-boundary snapshots for a failing attention gate only.

Clones can change allocator/scheduling behavior; absence of a discrepancy in
this diagnostic does not turn a failed uninstrumented gate into a pass.
"""

import torch


class BoundaryCapture:
    def __init__(self):
        self.enabled = False
        self.snapshots = {}
        self.handles = []

    def attach(self, lane, module, label):
        def hook(_module, _args, result):
            if not self.enabled:
                return
            output = result[0] if isinstance(result, tuple) else result
            if not isinstance(output, torch.Tensor):
                raise TypeError(f"{lane} {label} did not return a tensor")
            # Ignore no-grad initial passes; save checkpoint's differentiable replay.
            if not output.requires_grad:
                return
            key = (lane, label, "forward")
            if key in self.snapshots:
                raise RuntimeError(f"duplicate differentiable forward: {key}")
            self.snapshots[key] = output.detach().clone()

            def save_grad(gradient):
                key = (lane, label, "backward")
                if key in self.snapshots:
                    raise RuntimeError(f"duplicate backward: {key}")
                self.snapshots[key] = gradient.detach().clone()

            output.register_hook(save_grad)

        self.handles.append(module.register_forward_hook(hook))

    def difference(self, lane, label, phase):
        actual = self.snapshots.get((lane, label, phase))
        reference = self.snapshots.get(("baseline_a", label, phase))
        if actual is None or reference is None:
            return {"missing": [key for key, value in (("actual", actual), ("reference", reference)) if value is None]}
        if actual.shape != reference.shape or actual.dtype != reference.dtype:
            return {"shape_or_dtype_mismatch": True, "actual_shape": list(actual.shape),
                    "reference_shape": list(reference.shape)}
        af, bf = actual.float(), reference.float()
        error = af - bf
        denominator = torch.linalg.vector_norm(bf)
        return {"elements": actual.numel(), "different": int(torch.count_nonzero(actual != reference)),
                "max_abs": float(error.abs().max()),
                "relative_l2": float(torch.linalg.vector_norm(error) / denominator.clamp_min(1e-30))}

    def clear(self):
        self.snapshots.clear()

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.clear()
