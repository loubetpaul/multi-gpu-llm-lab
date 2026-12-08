import pytest
import torch
from torch.nn.parallel import DistributedDataParallel

from multi_gpu_llm_lab.configs import RuntimeConfig, build_model_config
from multi_gpu_llm_lab.distributed import (
    Distributed,
    init_distributed,
    mean_across_ranks,
    replicate,
    resolve_distributed,
    shutdown_distributed,
    unwrap,
)
from multi_gpu_llm_lab.model import GPT


@pytest.fixture
def two_ranks(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("LOCAL_RANK", "1")


def test_init_distributed_without_ddp_returns_a_single_process_group():
    runtime = RuntimeConfig(device="cpu")

    distributed = init_distributed(runtime, device="cpu")

    assert distributed == Distributed(rank=0, local_rank=0, world_size=1)


def test_init_distributed_with_ddp_on_a_non_cuda_device_names_the_device_in_the_error():
    runtime = RuntimeConfig(device="auto", ddp=True)

    with pytest.raises(ValueError, match="mps"):
        init_distributed(runtime, device="mps")


def test_init_distributed_with_ddp_outside_torchrun_points_at_torchrun(monkeypatch):
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    runtime = RuntimeConfig(device="cuda", ddp=True)

    with pytest.raises(ValueError, match="torchrun"):
        init_distributed(runtime, device="cuda")


def test_init_distributed_with_a_world_size_torchrun_contradicts_raises_error(two_ranks):
    runtime = RuntimeConfig(device="cuda", ddp=True, world_size=4)

    with pytest.raises(ValueError, match="world_size"):
        init_distributed(runtime, device="cuda")


def test_resolve_distributed_with_ddp_adopts_the_ranks_torchrun_assigned(two_ranks):
    runtime = RuntimeConfig(device="cuda", ddp=True)

    distributed = resolve_distributed(runtime, device="cuda")

    assert distributed == Distributed(rank=1, local_rank=1, world_size=2, ddp=True)


@pytest.fixture
def one_rank(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_RANK", "0")


def test_resolve_distributed_under_a_single_rank_launcher_still_reports_ddp(one_rank):
    runtime = RuntimeConfig(device="cuda", ddp=True)

    distributed = resolve_distributed(runtime, device="cuda")

    assert distributed.ddp


def test_resolve_distributed_without_ddp_reports_no_ddp():
    runtime = RuntimeConfig(device="cpu")

    distributed = resolve_distributed(runtime, device="cpu")

    assert not distributed.ddp


@pytest.fixture
def model():
    return GPT(build_model_config("tiny"))


def test_unwrap_on_a_bare_model_returns_the_model_itself(model):
    assert unwrap(model) is model


def test_unwrap_on_a_ddp_wrapped_model_returns_the_model_it_replicates(gloo_group, model):
    wrapped = DistributedDataParallel(model)

    assert unwrap(wrapped) is model


def test_unwrap_on_a_compiled_ddp_wrapped_model_reaches_the_model_config(gloo_group, model):
    wrapped = torch.compile(DistributedDataParallel(model))

    assert unwrap(wrapped).config is model.config


def test_shutdown_distributed_leaves_the_process_group(gloo_group):
    shutdown_distributed()

    assert not torch.distributed.is_initialized()


def test_shutdown_distributed_without_a_group_does_nothing():
    shutdown_distributed()

    assert not torch.distributed.is_initialized()


def test_replicate_without_bucket_views_keeps_ddp_copying_the_gradients(gloo_group, model):
    wrapped = replicate(model, RuntimeConfig(device="cpu"), device="cpu")

    assert wrapped.gradient_as_bucket_view is False


def test_replicate_with_bucket_views_lets_the_gradients_live_in_the_buckets(gloo_group, model):
    runtime = RuntimeConfig(device="cpu", gradient_as_bucket_view=True)

    wrapped = replicate(model, runtime, device="cpu")

    assert wrapped.gradient_as_bucket_view is True


def report_mean_loss(rank, store, out_dir):
    torch.distributed.init_process_group(backend="gloo", init_method=f"file://{store}", rank=rank, world_size=2)
    distributed = Distributed(rank=rank, local_rank=rank, world_size=2, ddp=True)

    mean = mean_across_ranks(torch.tensor(float(rank * 2)), distributed)

    (out_dir / f"rank{rank}").write_text(str(mean.item()))
    shutdown_distributed()


def test_mean_across_ranks_gives_every_rank_the_mean_of_their_losses(tmp_path):
    torch.multiprocessing.spawn(report_mean_loss, args=(tmp_path / "store", tmp_path), nprocs=2)

    means = {float((tmp_path / f"rank{rank}").read_text()) for rank in range(2)}

    assert means == {1.0}


def test_mean_across_ranks_outside_ddp_returns_the_local_loss():
    loss = torch.tensor(2.5)

    mean = mean_across_ranks(loss, Distributed())

    assert mean is loss
