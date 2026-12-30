"""Pinned-Megatron contract: existing callback requires a durable loader state."""
from types import SimpleNamespace

import pytest

from qwen_sft.megatron.callbacks import ActionTrainCallback
from tools.flash_next_stage4_no_save_replay import NoSaveReplayLoader, NoSaveReplaySession


def test_existing_callback_rejects_no_save_replay_without_adapter():
    loader = NoSaveReplayLoader(SimpleNamespace(close=lambda: None), rank=0, dp_size=1,
                                variant='A', fetch=lambda _: None, collate=lambda *_: None)
    session = NoSaveReplaySession(loader)
    callback = object.__new__(ActionTrainCallback)
    callback.native_fault_diagnostics = False
    callback.flash_mfu_interval = 0
    callback.resume_iteration = None
    callback.runtime = SimpleNamespace(loader=loader, update_buffer=session.buffer)
    context = SimpleNamespace(train_state=SimpleNamespace(iteration=0))
    with pytest.raises(RuntimeError, match='research replay cannot checkpoint'):
        callback.on_train_start(context)
    # The isolated adapter only checks initial iteration; it returns no state.
    assert session.check_no_save_start(0, no_save=True) == 0
    session.close()
