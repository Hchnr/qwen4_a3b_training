"""Conservative optimizer-generation invalidation for diagnostic graph leases."""

from preflight import ParameterLease


class GenerationClock:
    """Owned by one disposable diagnostic; advance before every optimizer step.

    This is not safe if an external optimizer can update behind the clock.
    FSDP storage ownership and stream completion need independent checks.
    """

    def __init__(self):
        self.generation = 0

    def lease(self, named_parameters):
        return GenerationLease(self, named_parameters)

    def before_optimizer_step(self):
        self.generation += 1


class GenerationLease:
    def __init__(self, clock, named_parameters):
        self._clock = clock
        self._generation = clock.generation
        self._parameters = ParameterLease(named_parameters)

    def verify(self, named_parameters):
        if self._clock.generation != self._generation:
            raise RuntimeError("captured graph lease was invalidated before optimizer update")
        self._parameters.verify(named_parameters)
