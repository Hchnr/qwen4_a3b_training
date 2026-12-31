"""Research-only physical split for the 48-layer Flash-Next decoder."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PP2Layout:
    stage: int
    start: int
    stop: int
    qsa_global_indices: tuple[int, ...]
    qsa_local_indices: tuple[int, ...]
    owns_vision_embedding: bool
    owns_mtp_head: bool


def make_pp2_layout(*, stage, num_layers, linear_attention_freq, ple_layer_ids):
    """Resolve physical layer numbers without touching process globals.

    Exactly the current 48-layer, 12-trunk-QSA architecture is supported.
    PLE must remain wholly on the first stage until a cross-stage lookup is
    implemented.  The separate MTP QSA lives on the final stage.
    """
    if stage not in (0, 1) or type(stage) is not int or num_layers != 48:
        raise ValueError('PP2 layout requires stage 0 or 1 and 48 decoder layers')
    if isinstance(linear_attention_freq, int) and not isinstance(linear_attention_freq, bool):
        if linear_attention_freq < 1:
            raise ValueError('invalid attention frequency')
        freq = tuple(int((i + 1) % linear_attention_freq != 0) for i in range(num_layers))
    else:
        freq = tuple(linear_attention_freq)
    if len(freq) != num_layers or any(type(v) is not int or v not in (0, 1) for v in freq):
        raise ValueError('invalid attention schedule')
    qsa = tuple(i for i, v in enumerate(freq) if v == 0)
    if len(qsa) != 12 or sum(i < 24 for i in qsa) != 6:
        raise ValueError('PP2 requires six QSA layers per trunk stage')
    ple = tuple(ple_layer_ids or ())
    if any(type(i) is not int or i < 1 or i > 24 for i in ple):
        raise ValueError('PP2 requires all one-based PLE layers in stage 0')
    start, stop = 24 * stage, 24 * (stage + 1)
    selected = tuple(i for i in qsa if start <= i < stop)
    return PP2Layout(stage, start, stop, selected, tuple(i - start for i in selected),
                     stage == 0, stage == 1)


def check_pp2_local_layers(layers, *, layout, qsa_layer_type):
    """Validate real Core layer numbers and QSA placement after construction."""
    layers = tuple(layers)
    if len(layers) != layout.stop - layout.start:
        raise ValueError('PP2 model built the wrong number of local layers')
    if tuple(getattr(layer, 'layer_number', None) for layer in layers) != tuple(
            range(layout.start + 1, layout.stop + 1)):
        raise ValueError('PP2 local layers have incorrect global checkpoint numbers')
    observed = tuple(i for i, layer in enumerate(layers) if isinstance(layer, qsa_layer_type))
    if observed != layout.qsa_local_indices:
        raise ValueError('PP2 local QSA placement differs from the global architecture')
    return observed
