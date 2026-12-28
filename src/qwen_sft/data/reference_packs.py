"""Execute whole packs from fixed, topology-independent Action58 data streams."""

from dataclasses import replace


def reference_pack_coordinates(dp_rank, pack_slot, dp_size, reference_dp):
    """Physical ranks visit global packs in microbatch-major order on each update."""
    if not reference_dp:
        return dp_rank, pack_slot
    if reference_dp < dp_size or reference_dp % dp_size:
        raise ValueError("ordinary DP must divide the fixed pack reference DP")
    ref_slot, ref_rank = divmod(pack_slot * dp_size + dp_rank, reference_dp)
    return ref_rank, ref_slot


def validate_pack_coordinates(record, dp_rank, pack_slot, dp_size, reference_dp):
    rank, slot = reference_pack_coordinates(dp_rank, pack_slot, dp_size, reference_dp)
    fields = ("reference_dp_rank", "reference_global_id")
    if reference_dp:
        if any(type(record.get(key)) is not int or record[key] != expected
               for key, expected in zip(fields, (rank, slot), strict=True)):
            raise ValueError("pack does not match its fixed reference stream and slot")
    elif any(key in record for key in fields):
        raise ValueError("unexpected reference coordinates on an ordinary pack")
    return rank, slot


class FixedReferencePackLoader:
    """Delegate admission, lookahead and saved cursors to one loader per reference stream."""

    def __init__(self, lanes, *, dp_rank, dp_size):
        self.lanes = tuple(lanes)
        self.dp_rank, self.dp_size = dp_rank, dp_size
        reference_dp = len(self.lanes) * dp_size
        if not self.lanes or any(lane.dp_rank != dp_rank + k * dp_size or lane.dp_size != reference_dp
                                 or lane.grad_accumulation != self.lanes[0].grad_accumulation
                                 for k, lane in enumerate(self.lanes)):
            raise ValueError("invalid fixed pack reference stream layout")
        self.grad_accumulation = self.lanes[0].grad_accumulation * len(self.lanes)
        self._delivered = 0

    def __iter__(self):
        return self

    @property
    def iteration(self):
        return self.lanes[0].iteration

    def __next__(self):
        if self._delivered == self.grad_accumulation:
            raise RuntimeError("optimizer update is awaiting commit")
        lane = self.lanes[self._delivered % len(self.lanes)]
        try:
            batch = next(lane)
        except BaseException:
            self.abort()
            raise
        self._delivered += 1
        return batch

    def _records(self, per_lane, iteration, count):
        result = []
        for mb in range(count):
            slot, lane = divmod(mb, len(self.lanes))
            record = per_lane[lane][slot]
            trace = dict(record.trace, reference_dp_rank=record.rank, reference_global_id=record.global_id)
            result.append(replace(record, rank=self.dp_rank, trace=trace, candidate=replace(
                record.candidate, global_id=iteration * self.grad_accumulation + mb)))
        return tuple(result)

    @property
    def pending(self):
        return self._records([lane.pending for lane in self.lanes], self.iteration, self._delivered)

    def commit_update(self, iteration):
        if self._delivered != self.grad_accumulation or iteration != self.iteration + 1:
            raise RuntimeError("fixed pack reference streams require one complete optimizer update")
        try:
            records = [lane.commit_update(iteration) for lane in self.lanes]
        except BaseException:
            self.abort()
            raise
        self._delivered = 0
        return self._records(records, iteration - 1, self.grad_accumulation)

    def save_state(self):
        return {"fixed_pack_reference_schema": 1, "dp_rank": self.dp_rank, "dp_size": self.dp_size,
                "iteration": self.iteration, "streams": [lane.save_state() for lane in self.lanes]}

    def restore_state(self, state):
        if (not isinstance(state, dict) or state.get("fixed_pack_reference_schema") != 1
                or state.get("dp_rank") != self.dp_rank or state.get("dp_size") != self.dp_size
                or type(state.get("iteration")) is not int or state["iteration"] < 0
                or not isinstance(state.get("streams"), list) or len(state["streams"]) != len(self.lanes)
                or any(not isinstance(s, dict) or s.get("iteration") != state["iteration"] for s in state["streams"])):
            raise ValueError("invalid fixed pack reference checkpoint")
        try:
            for lane, saved in zip(self.lanes, state["streams"], strict=True):
                lane.restore_state(saved)
        except BaseException:
            self.abort()
            raise

    def close(self):
        for lane in self.lanes:
            lane.close()

    def abort(self):
        for lane in self.lanes:
            lane.abort()
