"""WORLD-wide pre-wrap agreement for Flash-Next execution modes."""

def verify_world_modes(dist, frozen_engram, dedicated_lookup_group, qsa_precast):
    local = (frozen_engram, dedicated_lookup_group, qsa_precast)
    if any(type(value) is not bool for value in local):
        raise ValueError('Flash-Next WORLD modes must be boolean')
    modes = [None] * dist.get_world_size()
    dist.all_gather_object(modes, local)
    if any(mode != modes[0] for mode in modes):
        raise ValueError('Flash-Next frozen Engram, lookup group, or QSA precast mode differs across WORLD ranks')
