import pytest
import torch

from multi_gpu_llm_lab.distributed import shutdown_distributed


@pytest.fixture
def gloo_group(tmp_path):
    # A one-rank gloo group over a file store: the only way to build a real DDP wrapper without CUDA.
    torch.distributed.init_process_group(
        backend="gloo",
        init_method=f"file://{tmp_path / 'store'}",
        rank=0,
        world_size=1,
    )

    yield

    shutdown_distributed()
