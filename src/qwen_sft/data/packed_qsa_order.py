"""Per-update pack ordering for the pinned 128-rank Qwen4 dialogue workload.

The caller opens the original authenticated BFDPlan once. The order maps each
logical (GA microbatch, DP rank) to the original physical pack number. It can
be regenerated independently on any rank, including at a resume boundary.
"""
from functools import lru_cache
from pathlib import Path
from weakref import WeakValueDictionary

import numpy as np

PLAN_SHA256 = "2fdbde16c633a12e51b795da60cf045025fffd6a97208150340e8ae94ec629ad"
ORDER_VERSION = "qwen4-balanced-ep8-v1"
_DP = 128
_GA = 7
_EP = 8
_GROUPS = _DP // _EP
_WIDTH = _DP * _GA
_BUDGET = 33792
_MAX_EP_PADDING = 33782
_GA_ORDER = (3, 0, 5, 6, 2, 1, 4)

# Action then VQA. Each anchor contains (sum of lengths, sum of merged
# image tokens, observation count). These are immutable workload estimates
# from source-wise length quantiles of the first four a05 updates. No image
# content, example IDs, model predictions or external files are needed.
_VISION_ANCHORS = (
    (
        (59087, 26176, 65), (97950, 47056, 65), (157565, 77264, 65),
        (209016, 108496, 65), (232976, 121648, 65), (259928, 138572, 65),
        (289103, 152696, 65), (321833, 176104, 65), (364508, 199228, 65),
        (391085, 216240, 65), (423674, 234520, 65), (455508, 252384, 65),
        (488894, 283644, 65), (510328, 284232, 65), (539214, 315868, 65),
        (563034, 316704, 65), (585206, 327324, 65), (611362, 307972, 65),
        (633936, 301740, 65), (651367, 304696, 65), (668180, 332528, 65),
        (693097, 382312, 65), (702312, 382408, 64), (721521, 397168, 64),
        (750167, 377592, 64), (777985, 432120, 64), (805157, 439480, 64),
        (825421, 436780, 64), (843470, 402116, 64), (858736, 453968, 64),
        (871897, 478744, 64), (881434, 472668, 64), (892576, 487280, 64),
        (907787, 486616, 64), (922131, 473220, 64), (937134, 499932, 64),
        (949677, 507600, 64), (957312, 522500, 64), (964929, 521652, 64),
        (970456, 521704, 64), (976024, 533776, 64), (981461, 528436, 64),
        (987716, 520264, 64), (993974, 539264, 64), (999638, 533020, 64),
        (1007026, 536900, 64), (1014371, 522384, 64), (1020431, 534040, 64),
        (1025581, 538744, 64), (1029803, 538612, 64), (1036333, 527332, 64),
        (1043092, 544284, 64), (1048952, 562340, 64), (1057346, 564756, 64),
        (1068247, 560924, 64), (1085707, 517908, 64), (1105529, 551872, 64),
        (1121515, 547084, 64), (1136723, 563744, 64), (1150565, 544800, 64),
        (1161340, 622524, 64), (1169091, 612384, 64), (1176164, 621048, 64),
        (1183158, 609232, 64), (1190700, 598680, 64), (1197228, 594064, 64),
        (1205790, 567244, 64), (1216995, 571228, 64), (1229017, 562832, 64),
        (1240872, 576680, 64), (1253017, 547828, 64), (1267002, 504624, 64),
        (1281544, 549956, 64), (1297519, 532764, 64), (1320798, 563784, 64),
        (1346935, 593156, 64), (1369860, 601436, 64), (1388279, 632924, 64),
        (1405174, 651656, 64), (1420472, 604864, 64), (1440591, 591648, 64),
        (1460947, 559976, 64), (1487361, 552292, 64), (1511646, 558932, 64),
        (1538073, 581964, 64), (1566807, 585076, 64), (1592199, 561336, 64),
        (1613243, 583452, 64), (1640561, 623724, 64), (1676434, 550384, 64),
        (1724988, 589828, 64), (1770298, 619332, 64), (1810876, 623476, 64),
        (1868604, 553348, 64), (1916763, 554840, 64), (1974813, 569836, 64),
        (2033481, 541004, 64), (2077296, 626776, 64), (2082411, 603368, 64),
        (2085410, 583292, 64), (2087391, 602616, 64), (2089328, 603872, 64),
        (2090772, 585388, 64), (2092291, 592212, 64), (2093685, 591648, 64),
        (2095471, 580964, 64),
    ),
    (
        (8447, 1227, 66), (15074, 4045, 66), (17913, 7713, 66),
        (20843, 9369, 66), (24327, 12580, 66), (28306, 16745, 66),
        (31254, 17809, 66), (34626, 19526, 66), (36275, 21185, 65),
        (38331, 22489, 65), (41379, 24805, 65), (44100, 29783, 65),
        (47905, 24339, 65), (52827, 23232, 65), (58475, 25583, 65),
        (64534, 23089, 65), (70957, 26877, 65), (76279, 27215, 65),
        (82382, 24212, 65), (90018, 28591, 65), (102535, 25660, 65),
        (119613, 35643, 65), (144688, 41842, 65), (191280, 77148, 65),
        (240517, 94116, 65), (321261, 217284, 65), (537384, 442129, 65),
    ),
)


def _nearest(num, den):
    value, rem = np.divmod(num, den)
    return value + ((2 * rem > den) | ((2 * rem == den) & ((value & 1) != 0)))


def _interpolate(anchors):
    """Exact integer interpolation of rational means, ties to even."""
    knots = np.asarray(anchors, dtype=np.int64)
    sx, _, count = knots.T
    length = np.arange(32769, dtype=np.int64)
    right = np.searchsorted((sx + count - 1) // count, length, side="right")
    inside = right.clip(1, len(knots) - 1)
    lx, ly, ln = knots[inside - 1].T
    rx, ry, rn = knots[inside].T
    result = _nearest(ly * (rx - length * rn) + ry * (length * ln - lx), rx * ln - lx * rn)
    result[right == 0] = _nearest(knots[0, 1], knots[0, 2])
    result[right == len(knots)] = _nearest(knots[-1, 1], knots[-1, 2])
    return result


@lru_cache(maxsize=1)
def _vision_table():
    table = np.stack([_interpolate(x) for x in _VISION_ANCHORS])
    table.flags.writeable = False
    return table


def _inverse(order):
    result = np.empty_like(order)
    np.put_along_axis(result, order, np.arange(order.shape[-1]), axis=-1)
    return result


def _microbatches(areas, action_only):
    """Group similar QSA work with 1–6 VQA-bearing packs per EP8 group."""
    counts = (~action_only[np.argsort(areas, kind="stable")]).reshape(_GA, _DP).sum(1)
    target = counts.cumsum()
    total = int(target[-1])
    lower, upper = _GROUPS, 6 * _GROUPS
    if not _GA * lower <= total <= _GA * upper:
        raise ValueError("Insufficient source diversity for the EP8 pack quotas")
    for slot in range(_GA - 2, -1, -1):
        target[slot] = min(target[slot], target[slot + 1] - lower)
    previous = 0
    for slot in range(_GA):
        remaining = _GA - slot - 1
        target[slot] = min(max(target[slot], previous + lower, total - remaining * upper), previous + upper)
        previous = target[slot]
    quotas = np.diff(target, prepend=0)
    slots = (np.arange(_DP) >= quotas[:, None]).reshape(-1)
    by_type = np.lexsort((areas, action_only))
    return by_type[_inverse(np.argsort(slots, kind="stable"))].reshape(_GA, _DP)


def _assign_groups(packs, action_only, feature):
    """Spread each stripe across EP8 groups, lightest group gets most work."""
    stream = np.lexsort((-feature[packs], action_only[packs]), axis=1)
    stream = np.take_along_axis(packs, stream, axis=1)
    running = np.zeros((len(packs), _GROUPS), dtype=np.int64)
    result = np.empty((len(packs), _GROUPS, _EP), dtype=np.int64)
    for lane in range(_EP):
        stripe = stream[:, lane * _GROUPS:(lane + 1) * _GROUPS]
        descending = np.argsort(-feature[stripe], axis=1, kind="stable")
        by_load = _inverse(np.argsort(running, axis=1, kind="stable"))
        slots = np.take_along_axis(descending, by_load, axis=1)
        assigned = np.take_along_axis(stripe, slots, axis=1)
        result[:, :, lane] = assigned
        running += feature[assigned]
    return result


def _validate(plan):
    meta = plan.meta
    if (plan.sha256 != PLAN_SHA256 or meta["dp_size"] != _DP or meta["accumulation"] != _GA
            or meta["budget"] != _BUDGET or meta["updates"] != 3801 or meta["segment_alignment"] != 1):
        raise ValueError("Pack ordering requires the verified balanced 128-rank GA7 plan")


def pack_order(plan, iteration: int) -> tuple[int, ...]:
    """Return 896 absolute original pack IDs for a 1-based optimizer step."""
    _validate(plan)
    if type(iteration) is not int or not 1 <= iteration <= plan.meta["updates"]:
        raise ValueError("Invalid 1-based BFD update")
    first = (iteration - 1) * _WIDTH
    offsets = plan.offsets[first:first + _WIDTH + 1]
    rows = np.asarray(plan.docs[offsets[0]:offsets[-1]])
    starts = np.asarray(offsets[:-1]) - offsets[0]
    source, _, lengths, images = rows.T
    action_only = np.add.reduceat(source, starts) == 0
    areas = np.add.reduceat(lengths * lengths, starts)
    padding = _BUDGET - np.add.reduceat(lengths, starts)
    vision = np.add.reduceat(_vision_table()[source, lengths] * images, starts)
    groups = _assign_groups(_microbatches(areas, action_only), action_only, vision)
    excess = padding[groups].sum(2).max(1) > _MAX_EP_PADDING
    if excess.any():
        groups[excess] = _assign_groups(groups[excess].reshape(-1, _DP), action_only, padding)
        if padding[groups].sum(2).max() > _MAX_EP_PADDING:
            raise ValueError("EP8 group exceeds the verified padding bound")

    # Distribute work across lanes without changing any EP8 group membership.
    running = np.zeros((_GROUPS, _EP), dtype=np.int64)
    out = groups[list(_GA_ORDER)]
    for bucket in out:
        descending = np.argsort(-areas[bucket], axis=1, kind="stable")
        by_load = _inverse(np.argsort(running, axis=1, kind="stable"))
        slots = np.take_along_axis(descending, by_load, axis=1)
        bucket[:] = np.take_along_axis(bucket, slots, axis=1)
        running += areas[bucket]
    return tuple((out.ravel() + first).tolist())


def make_pack_index(plan, *, cache_steps=8):
    """Build a small per-loader cache. Use this for prefetch, trace and cursor checks."""
    _validate(plan)

    @lru_cache(maxsize=cache_steps)
    def order(step):
        # Rank-major offline replay can retain all 3,801 orders in 13 MiB.
        return np.asarray(pack_order(plan, step), dtype=np.int32)

    def index(slot: int, rank: int) -> int:
        """Resolve an absolute zero-based loader slot and ordinary DP rank."""
        if (type(slot) is not int or type(rank) is not int or slot < 0 or not 0 <= rank < _DP):
            raise ValueError("Invalid BFD slot or rank")
        step, micro = divmod(slot, _GA)
        return int(order(step + 1)[micro * _DP + rank])

    return index


# Online telemetry shares the active loader's small cache. Weak references
# release the index and its memory maps when the loader goes away.
_ACTIVE = WeakValueDictionary()


def register_pack_index(path, plan):
    index = make_pack_index(plan)
    _ACTIVE[(Path(path).absolute(), plan.sha256)] = index
    return index


@lru_cache(maxsize=1)
def _replay_pack_index(path, digest):
    from .bfd import open_bfd_plan, read_bfd_plan_manifest

    meta, _ = read_bfd_plan_manifest(path, expected_sha256=digest)
    plan = open_bfd_plan(
        path, identity=meta["identity"], dp_size=_DP, accumulation=_GA,
        budget=_BUDGET, segment_alignment=1, expected_sha256=digest,
    )
    return make_pack_index(plan, cache_steps=plan.updates)


def trace_pack_index(path, digest, world, accumulation):
    """Resolve the pinned physical order for online counting or offline replay."""
    if digest != PLAN_SHA256 or world != _DP or accumulation != _GA:
        raise ValueError("Unexpected plan or topology for Qwen4 balanced pack replay")
    key = (Path(path).absolute(), digest)
    return _ACTIVE.get(key) or _replay_pack_index(*key)
