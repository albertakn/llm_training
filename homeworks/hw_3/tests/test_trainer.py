"""Run the real trainer hooks with a recorder in place of the GPU workers."""

from unittest.mock import Mock, call

import pytest

from verl.trainer.ppo.v1 import get_trainer_cls
from verl.workers.rollout.llm_server import FullyAsyncLLMServerClient


@pytest.fixture
def trainer():
    obj = object.__new__(get_trainer_cls("colocate_async"))
    obj.config = Mock()
    obj.checkpoint_manager = Mock()
    obj.llm_server_manager = Mock()
    obj._add_async_warmup_batches = Mock()
    obj._stop_rollout_profiling = Mock()
    obj.curr_step_profile = False
    obj.global_steps = 7
    obj.timing_raw = {}
    return obj


def test_partial_rollout_client(trainer):
    client = trainer.get_llm_client()
    trainer.llm_server_manager.get_client.assert_called_once_with(client_cls=FullyAsyncLLMServerClient)
    assert client is trainer.llm_server_manager.get_client.return_value


@pytest.mark.parametrize("warmup", [0, 1.5])
def test_prefetch_window(trainer, warmup):
    trainer.config.trainer.v1.colocate_async.num_warmup_batches = warmup
    trainer.on_train_begin()
    trainer._add_async_warmup_batches.assert_called_once_with(warmup)


def test_two_consecutive_updates(trainer):
    trainer.on_init_end()
    for step in (8, 9):
        trainer.global_steps = step
        trainer.on_sample_end()
        assert trainer.checkpoint_manager.method_calls[-2:] == [call.abort_replicas(), call.sleep_replicas()]
        trainer.on_step_end()

    assert trainer.checkpoint_manager.method_calls == [
        call.update_weights(7),
        call.abort_replicas(),
        call.sleep_replicas(),
        call.update_weights(8),
        call.resume_generation_replicas(),
        call.abort_replicas(),
        call.sleep_replicas(),
        call.update_weights(9),
        call.resume_generation_replicas(),
    ]
    trainer._stop_rollout_profiling.assert_not_called()


def test_profiling_hook(trainer):
    trainer.curr_step_profile = True
    trainer.on_sample_end()
    trainer._stop_rollout_profiling.assert_called_once_with()
