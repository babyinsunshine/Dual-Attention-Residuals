from __future__ import annotations

import pytest
import torch

import train


def _progress():
    return {
        "consumed_samples": 640,
        "validation_samples": 32,
        "start_token": 12,
        "sample_order": {"micro_batch_size": 2, "num_workers": 3, "dp_size": 2},
    }


class _StateModule(torch.nn.Module):
    def __init__(self, events: list[str]) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([1.0]))
        self.events = events

    def state_dict(self, *args, **kwargs):
        self.events.append("state_dict")
        return super().state_dict(*args, **kwargs)


class _OverlapDDP:
    use_forward_hook = True

    def __init__(self, events: list[str]) -> None:
        self.events = events

    def disable_forward_pre_hook(self, param_sync: bool = True) -> None:
        assert param_sync
        self.events.append("disable_and_sync")

    def enable_forward_pre_hook(self) -> None:
        self.events.append("enable")


class _Proxy:
    def __init__(self, module: torch.nn.Module, ddp: _OverlapDDP) -> None:
        self.module = module
        self.ddp = ddp


class _Optimizer:
    def state_dict(self):
        return {}


class _DistributedOptimizer(_Optimizer):
    def __init__(self, events: list[str]) -> None:
        self.events = events

    def save_parameter_state(self, filename: str) -> None:
        self.events.append("optimizer_parameters")
        torch.save({"weight": 1}, filename)

    def load_state_dict(self, state) -> None:
        del state
        self.events.append("optimizer_state")

    def load_parameter_state(self, filename: str) -> None:
        self.events.append(f"load_optimizer_parameters:{filename}")


def test_checkpoint_materializes_overlap_parameters_before_reading_state(
    tmp_path, monkeypatch
) -> None:
    events: list[str] = []
    model = _Proxy(_StateModule(events), _OverlapDDP(events))

    def record_save(payload, path) -> None:
        del payload, path
        events.append("save")

    monkeypatch.setattr(torch, "save", record_save)

    train.maybe_save_checkpoint(
        tmp_path, model, _Optimizer(), None, step=10, train_data_state=_progress()
    )

    assert events == ["disable_and_sync", "state_dict", "save", "enable"]


def test_checkpoint_saves_distributed_optimizer_parameter_state(tmp_path) -> None:
    events: list[str] = []
    model = _Proxy(_StateModule(events), _OverlapDDP(events))

    train.maybe_save_checkpoint(
        tmp_path,
        model,
        _DistributedOptimizer(events),
        None,
        step=10,
        train_data_state=_progress(),
    )

    expected = tmp_path / "iter_0000010" / "optimizer_parameter_state_rank_00000.pt"
    assert torch.load(expected, weights_only=True) == {"weight": 1}


def test_checkpoint_loads_distributed_optimizer_parameter_state(
    tmp_path, monkeypatch
) -> None:
    events: list[str] = []
    module = _StateModule(events)
    optimizer = _DistributedOptimizer(events)
    checkpoint_file = tmp_path / "iter_0000010" / "rank_00000.pt"
    checkpoint_file.parent.mkdir()
    checkpoint_file.touch()
    payload = {
        "model": module.state_dict(),
        "optimizer": {},
        "lr_scheduler": None,
        "step": 10,
        "train_data": _progress(),
        "rank": 0,
        "world_size": 1,
        "rng_state": None,
        "cuda_rng_state": None,
    }
    events.clear()
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: payload)
    monkeypatch.setattr(train, "cleanup_after_checkpoint_load", lambda: None)

    train_data = {}
    loaded_step = train.load_checkpoint(
        str(checkpoint_file),
        module,
        optimizer,
        None,
        train_data_state=train_data,
    )

    expected = checkpoint_file.parent / "optimizer_parameter_state_rank_00000.pt"
    assert loaded_step == 10
    assert train_data == _progress()
    assert f"load_optimizer_parameters:{expected}" in events


def test_checkpoint_round_trips_training_state(tmp_path):
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.9)
    model(torch.randn(3, 2)).sum().backward()
    optimizer.step()
    scheduler.step()
    progress = _progress()
    train.maybe_save_checkpoint(tmp_path, model, optimizer, scheduler, step=10, train_data_state=progress)
    next_random = torch.rand(3)
    new_model = torch.nn.Linear(2, 2)
    new_optimizer = torch.optim.AdamW(new_model.parameters())
    new_scheduler = torch.optim.lr_scheduler.ExponentialLR(new_optimizer, gamma=0.9)
    restored = {}
    step = train.load_checkpoint(
        str(tmp_path), new_model, new_optimizer, new_scheduler, train_data_state=restored
    )
    assert step == 10
    assert restored == progress
    assert torch.equal(torch.rand(3), next_random)
    assert new_scheduler.state_dict() == scheduler.state_dict()
    torch.testing.assert_close(new_model.state_dict(), model.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(new_optimizer.state_dict(), optimizer.state_dict(), rtol=0, atol=0)


def test_incomplete_directory_and_its_shards_are_not_loadable(tmp_path):
    staging = tmp_path / ".iter_0000001.incomplete"
    staging.mkdir()
    shard = staging / "rank_00000.pt"
    shard.touch()
    for path in (staging, shard):
        with pytest.raises(RuntimeError, match="incomplete"):
            train.resolve_checkpoint_file(str(path))


@pytest.mark.parametrize("missing", ["train_data", "validation_samples", "consumed_samples", "sample_order"])
def test_resume_rejects_missing_progress_before_changing_weights(tmp_path, missing):
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    payload = {
        "rank": 0, "world_size": 1, "step": 10, "train_data": _progress(),
        "model": {"weight": torch.ones(1, 1), "bias": torch.ones(1)},
    }
    if missing == "train_data":
        del payload[missing]
    else:
        del payload["train_data"][missing]
    path = tmp_path / "rank_00000.pt"
    torch.save(payload, path)
    before = model.weight.detach().clone()
    with pytest.raises(RuntimeError, match="train_data"):
        train.load_checkpoint(str(path), model, optimizer, None, train_data_state={})
    assert torch.equal(model.weight, before)


def test_repeated_save_does_not_replace_a_published_step(tmp_path):
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    train.maybe_save_checkpoint(tmp_path, model, optimizer, None, step=1, train_data_state=_progress())
    path = train.resolve_checkpoint_file(str(tmp_path))
    original = path.read_bytes()
    with torch.no_grad():
        model.weight.add_(1)
    with pytest.raises(FileExistsError):
        train.maybe_save_checkpoint(tmp_path, model, optimizer, None, step=1, train_data_state=_progress())
    assert path.read_bytes() == original


def test_skipping_optimizer_state_refreshes_master_weights(tmp_path, monkeypatch):
    model = torch.nn.Linear(1, 1)
    with torch.no_grad():
        model.weight.fill_(3.0)
    train.maybe_save_checkpoint(tmp_path, model, _Optimizer(), None, step=1, train_data_state=_progress())
    with torch.no_grad():
        model.weight.zero_()

    class MixedPrecisionOptimizer:
        def reload_model_params(self):
            self.main_weight = model.weight.detach().float().clone()

    optimizer = MixedPrecisionOptimizer()
    monkeypatch.setenv("MEGATRON_LOAD_OPTIMIZER", "0")
    train.load_checkpoint(str(tmp_path), model, optimizer, None)
    assert optimizer.main_weight.item() == 3.0
