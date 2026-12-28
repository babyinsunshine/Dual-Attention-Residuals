from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, BrokenBarrierError, local

import pytest
import torch

import train


def test_publish_only_after_all_checkpoint_shards_are_saved(tmp_path, monkeypatch):
    # Use CPU threads as ranks, with a real rendezvous and no process group.
    worker = local()
    latest = tmp_path / "latest"
    snapshots = []
    progress = {
        "consumed_samples": 128,
        "start_token": 0,
        "sample_order": {"micro_batch_size": 2, "num_workers": 2, "dp_size": 2},
        "validation_samples": 0,
    }

    def observe_barrier():
        marker = latest.read_text().strip() if latest.exists() else None
        shards = {f.name for f in tmp_path.rglob("*.pt") if f.stat().st_size}
        snapshots.append((marker, (tmp_path / "iter_0000001").is_dir(), shards))

    replace = Path.replace

    def check_publisher(path, target):
        if target == latest:
            assert worker.rank == 0
            assert (tmp_path / path.read_text().strip()).is_dir()
        return replace(path, target)

    barrier = Barrier(2, action=observe_barrier, timeout=5)
    monkeypatch.setattr(Path, "replace", check_publisher)
    monkeypatch.delenv("MEGATRON_DISABLE_SAVE", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: worker.rank)
    monkeypatch.setattr(torch.distributed, "barrier", barrier.wait)

    class Optimizer:
        def state_dict(self):
            return {}

        def save_parameter_state(self, filename):
            if worker.rank == 1 and worker.step == 2:
                raise OSError("optimizer write failed")
            torch.save({}, filename)

    def save(rank, step):
        worker.rank, worker.step = rank, step
        try:
            train.maybe_save_checkpoint(
                tmp_path, torch.nn.Linear(1, 1), Optimizer(), None, step, train_data_state=progress
            )
        except Exception:
            barrier.abort()  # Simulate a process group stopping when a peer fails.
            raise

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = [pool.submit(save, rank, 1) for rank in range(2)]
        for result in first:
            result.result()
        files = {
            f"{prefix}rank_{rank:05d}.pt"
            for prefix in ("", "optimizer_parameter_state_")
            for rank in range(2)
        }
        assert snapshots == [(None, False, files), ("iter_0000001", True, files)]

        primary, peer = [pool.submit(save, rank, 2) for rank in range(2)]
        with pytest.raises(OSError, match="optimizer write failed"):
            peer.result()
        with pytest.raises(BrokenBarrierError):
            primary.result()
        assert latest.read_text().strip() == "iter_0000001"
        assert not (tmp_path / "iter_0000002").exists()
