"""Diagnostic graph replay with explicit optimizer-generation invalidation."""

from rng_capture import RNGCapturedLayer


class GuardedRNGCapturedLayer(RNGCapturedLayer):
    def __init__(self, layer, native, hidden, kwargs, *, clock, **options):
        self.generation_lease = clock.lease(layer.named_parameters())
        super().__init__(layer, native, hidden, kwargs, **options)

    def replay(self, hidden, kwargs, offsets):
        # The generation check runs before reading any parameter storage or
        # issuing graph replay; stale handles must not reach the CUDA driver.
        self.generation_lease.verify(self.layer.named_parameters())
        return super().replay(hidden, kwargs, offsets)
