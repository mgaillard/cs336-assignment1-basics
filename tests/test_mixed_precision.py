import copy

import pytest
import torch

from cs336_basics.config_utils import resolve_dtype
from cs336_basics.trainer import Trainer
from tests.common import make_tiny_cpu_trainer_config


def _param_snapshot(trainer: Trainer) -> list[torch.Tensor]:
    return [p.detach().clone() for p in trainer.model.parameters()]


def test_resolve_dtype_supports_float16():
    assert resolve_dtype("float16") == torch.float16


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_grad_scaler_is_disabled_without_float16(tmp_path, dtype):
    trainer = Trainer(make_tiny_cpu_trainer_config(tmp_path, batch_size=8, micro_batch_size=4, dtype=dtype))

    metrics = trainer.train_step()

    assert not trainer.scaler.is_enabled()
    assert "amp_loss_scale" not in metrics
    assert torch.isfinite(metrics["grad_norm"])


def test_float16_train_step_scales_loss_and_updates_weights(tmp_path):
    trainer = Trainer(make_tiny_cpu_trainer_config(tmp_path, batch_size=16, micro_batch_size=4, dtype="float16"))
    assert trainer.scaler.is_enabled()
    initial_scale = trainer.scaler.get_scale()

    # The first steps may be skipped while the dynamic loss scale backs off from its large initial value
    before = _param_snapshot(trainer)
    for _ in range(20):
        metrics = trainer.train_step()
    after = _param_snapshot(trainer)

    assert metrics["amp_loss_scale"] <= initial_scale
    assert any(not torch.equal(b, a) for b, a in zip(before, after))
    assert all(torch.isfinite(a).all() for a in after)
    # The reported (unscaled) norm is on the scale of the true gradient, not multiplied by the loss scale
    assert metrics["grad_norm"] < 1e3


def test_overflowing_gradients_skip_the_step_and_reduce_the_scale(tmp_path):
    trainer = Trainer(make_tiny_cpu_trainer_config(tmp_path, batch_size=16, micro_batch_size=4, dtype="float16"))
    state = trainer.scaler.state_dict()
    state["scale"] = 3e38  # scaled gradients overflow float32
    trainer.scaler.load_state_dict(state)
    before = _param_snapshot(trainer)

    trainer.train_step()

    assert all(torch.equal(b, a) for b, a in zip(before, _param_snapshot(trainer)))
    assert trainer.scaler.get_scale() < 3e38


def test_grad_scaler_state_survives_checkpoint_resume(tmp_path):
    config = make_tiny_cpu_trainer_config(tmp_path, batch_size=8, micro_batch_size=4, dtype="float16")
    trainer = Trainer(config)
    state = trainer.scaler.state_dict()
    state["scale"] = 128.0
    trainer.scaler.load_state_dict(state)
    checkpoint = tmp_path / "ckpt" / "resume.pt"
    checkpoint.parent.mkdir()
    trainer.save_state(checkpoint, iteration=0)

    # Reuse the data files: re-creating them would fail on Windows while the first trainer memory-maps them
    resume_config = copy.deepcopy(config)
    resume_config.trainer.load_from = str(checkpoint)
    resumed = Trainer(resume_config)

    assert resumed.scaler.get_scale() == 128.0
