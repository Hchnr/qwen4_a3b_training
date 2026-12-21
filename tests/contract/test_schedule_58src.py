import hashlib
import os
import tomllib
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from qwen4_train.data.schedule import SourceSchedule


_DEFAULT = (
    "/share-mixed/project/eai_pwm/home/hcr/repos/cosmos-framework-pwm/examples/toml/sft_config/"
    "action128_pretrain_state_h1_58src_192gpu.toml"
)


def test_weighted_and_coverage_schedules_match_58src_manifest():
    path = Path(os.environ.get("ACTION128_MANIFEST_TOML", _DEFAULT))
    if not path.is_file():
        pytest.skip("58src contract fixture unavailable")
    with path.open("rb") as stream:
        config = tomllib.load(stream)["dataloader_train"]
    weights = [dataset["ratio"] for dataset in config["datasets"]]
    expected_counts = dict(enumerate(weights))
    baseline = [source for source, count in expected_counts.items() for _ in range(count)]
    assert len(weights) == 58 and len(baseline) == 100_000
    assert config["seed"] == 42
    schedule = SourceSchedule(weights, config["seed"])
    assert schedule.period == 100_000
    prefix = schedule.cycle_order(0)
    assert prefix[:16] == (39, 55, 36, 33, 12, 44, 31, 55, 53, 53, 31, 0, 55, 12, 11, 51)
    assert hashlib.sha256(bytes(prefix)).hexdigest() == "72bb548be0239105d0eb60ef8edc87060fd3facd31383213232b11ab3efa60bd"
    assert len(set(prefix[:100])) == 35 and sum(source >= 52 for source in prefix[:100]) == 36
    assert len(set(prefix[:300])) == 48 and sum(source >= 52 for source in prefix[:300]) == 115

    for cycle in (0, 1, 21_947):
        reference = baseline.copy()
        digest = hashlib.blake2b(f"microbatch\0{42}\0{cycle}".encode(), digest_size=8, person=b"cosmosdl")
        seed = int.from_bytes(digest.digest(), "big") % 2**32
        np.random.RandomState(seed).shuffle(reference)
        assert tuple(reference) == schedule.cycle_order(cycle)
        assert Counter(schedule.cycle_order(cycle)) == expected_counts
        for slot in (0, 1, 978, 54_321, 99_999):
            assert schedule.source_at(cycle * schedule.period + slot) == reference[slot]

    coverage = SourceSchedule(weights, config["seed"], mode="coverage")
    assert [coverage.source_at(slot) for slot in range(58)] == list(range(58))
    with pytest.raises(StopIteration):
        coverage.source_at(58)
