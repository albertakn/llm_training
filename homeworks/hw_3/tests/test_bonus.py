"""Check the dedicated trainer and rollout pools before reserving GPUs."""

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

pytestmark = pytest.mark.bonus
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def config():
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None):
        return compose("separate", overrides=[f"hydra.searchpath=[file://{ROOT}/verl/trainer/config]"])


def test_separate_trainer(config):
    v1 = config.trainer.v1
    assert v1.trainer_mode == "separate_async"
    assert v1.separate_async.hybrid_rollout.enable_switch is False
    assert v1.sampler.custom_sampler.name == "TokenReplayBuffer"
    assert v1.sampler.sampler_kwargs.max_stale_fraction is None


def test_gpu_allocation(config):
    model = config.actor_rollout_ref
    assert config.trainer.nnodes == config.trainer.n_gpus_per_node == 1
    assert model.actor.fsdp_config.fsdp_size == model.ref.fsdp_config.fsdp_size == 1
    assert model.rollout.nnodes == model.rollout.n_gpus_per_node == 1
    assert model.rollout.tensor_model_parallel_size == 1


def test_weight_transfer(config):
    assert config.actor_rollout_ref.rollout.checkpoint_engine.backend == "nccl"
    assert config.trainer.v1.separate_async.parameter_sync_step == 1
    assert config.data.train_batch_size == config.actor_rollout_ref.actor.ppo_mini_batch_size == 8
    assert config.actor_rollout_ref.rollout.n == 4
