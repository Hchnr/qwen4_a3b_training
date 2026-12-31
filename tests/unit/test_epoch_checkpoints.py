import sys
from types import ModuleType, SimpleNamespace

from qwen_sft.megatron.epoch_checkpoints import epoch_boundary_checkpoints


def test_intermediate_epoch_saves_without_changing_native_checkpoint_decisions(monkeypatch):
    events = []
    checkpoint = SimpleNamespace(save="checkpoint-dir", save_interval=100)

    def native(model, optimizer, scheduler, iteration, flops, context, loader, callback_manager=None):
        events.append(("native", iteration))
        return iteration == 2151

    def save(iteration, model, optimizer, scheduler, flops, context, **kwargs):
        assert kwargs == {"train_data_iterator": "cursor", "callback_manager": "callbacks"}
        events.append(("save", iteration))

    megatron = ModuleType("megatron")
    megatron_training = ModuleType("megatron.training")
    native_training = ModuleType("megatron.training.training")
    megatron.training = megatron_training
    megatron_training.training = native_training
    native_training.checkpoint_and_decide_exit = native
    native_training.save_checkpoint_and_time = save
    native_training.get_run_config = lambda: SimpleNamespace(checkpoint=checkpoint)
    monkeypatch.setitem(sys.modules, "megatron", megatron)
    monkeypatch.setitem(sys.modules, "megatron.training", megatron_training)
    monkeypatch.setitem(sys.modules, "megatron.training.training", native_training)

    with epoch_boundary_checkpoints([1000, 1070, 2151]):
        def decide(step):
            return native_training.checkpoint_and_decide_exit(None, None, None, step, 0, None, "cursor", "callbacks")

        assert not decide(1000)
        assert not decide(1069)
        assert not decide(1070)
        assert decide(2151)
        assert not decide(3221)
        checkpoint.save = None
        assert not decide(1070)

    assert native_training.checkpoint_and_decide_exit is native
    assert events == [
        ("native", 1000), ("native", 1069), ("native", 1070), ("save", 1070), ("native", 2151),
        ("native", 3221), ("native", 1070),
    ]
