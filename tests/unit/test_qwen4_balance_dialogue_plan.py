import json

import numpy as np
import pytest

from qwen_sft.assets import QWEN4_HF_REVISION, sha256_file
from tools import qwen4_balance_dialogue_plan as ep8


def fixture_plan(path):
    path.mkdir()
    rows, offsets = [], [0]
    for step in range(3):
        for slot in range(7):
            for rank in range(16):
                # The first update hits exactly 10%, the second has one
                # overloaded EP group, and the third cannot improve.
                padding = 0
                if rank < 8:
                    if step == 0 and slot == 4:
                        padding = 10
                    if step == 1 and slot == 3:
                        padding = 80 + rank
                    if step == 2:
                        padding = 40
                parts = [100 - padding] if slot == 3 else [5, 95 - padding]
                for length in parts:
                    rows.append([0, len(rows), length, 1])
                offsets.append(len(rows))
    files = {}
    for name, array in (("dialogs", rows), ("offsets", offsets)):
        dest = path / f"{name}.npy"
        np.save(dest, np.asarray(array, dtype=np.int64), allow_pickle=False)
        files[name] = sha256_file(dest)
    meta = dict(schema="qwen-sft-external-bfd-v1", identity=dict(model_revision=QWEN4_HF_REVISION),
                dp_size=16, accumulation=7, budget=100, segment_alignment=1,
                updates=3, epochs=[3], ratios=[1], require_vision=True,
                source_lengths=[len(rows)], counts_per_epoch=[len(rows)], files=files)
    (path / "plan.json").write_text(json.dumps(meta))
    return sha256_file(path / "plan.json")


def test_move_only_intact_same_rank_same_update_packs(tmp_path):
    source, out, audit = tmp_path / "plan", tmp_path / "balanced", tmp_path / "audit.json"
    digest = fixture_plan(source)
    report = ep8.balance(source, digest, out, audit)
    assert json.loads(audit.read_text()) == report
    assert [entry["update"] for entry in report["changes"]] == [2]
    assert report["swaps"] == 6
    assert report["before"]["total_padding"] == report["after"]["total_padding"]
    change = report["changes"][0]
    assert change["after"]["peak_ep8_padding"] < change["before"]["peak_ep8_padding"]
    assert report["plan_sha256"] != digest
    old, new = ep8.verified(source, digest), ep8.verified(out, report["plan_sha256"])
    for step in range(3):
        for rank in range(16):
            before = [old.pack(7 * step + slot, rank).tobytes() for slot in range(7)]
            after = [new.pack(7 * step + slot, rank).tobytes() for slot in range(7)]
            assert sorted(before) == sorted(after)
            if step != 1 or rank >= 8:
                assert before == after
    with pytest.raises(FileExistsError):
        ep8.balance(source, digest, out, audit)


@pytest.mark.parametrize("file", ["plan.json", "offsets.npy", "dialogs.npy"])
def test_verify_input_before_publish(tmp_path, file):
    source = tmp_path / "source"
    digest = fixture_plan(source)
    with (source / file).open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError, match="SHA256"):
        ep8.balance(source, digest, tmp_path / "balanced", tmp_path / "audit")
    assert not (tmp_path / "balanced").exists()
    assert not (tmp_path / "audit").exists()


def test_forbid_writing_under_original_plan(tmp_path):
    source = tmp_path / "source"
    digest = fixture_plan(source)
    with pytest.raises(ValueError, match="outside"):
        ep8.balance(source, digest, source / "out", tmp_path / "audit")
