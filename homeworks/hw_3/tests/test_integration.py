"""Run the real V1 sampling loop with deterministic TransferQueue reads and writes."""

import pytest
import transfer_queue as tq

from verl.utils.import_utils import load_extern_object


def add_group(rows, uid, version, step, n=2, status="finished"):
    rows[uid] = {"is_prompt": True, "status": status, "global_steps": step}
    for i in range(n):
        rows[f"{uid}_{i}_0"] = {"status": "success", "version_lengths": [(version, 3)], "response_len": 3}


@pytest.fixture
def queue(monkeypatch):
    partitions = {"train": {}, "val": {}}

    def clear(partition_id, keys):
        for key in keys:
            del partitions[partition_id][key]

    monkeypatch.setattr(tq, "kv_list", lambda: partitions)
    monkeypatch.setattr(tq, "kv_clear", clear)
    return partitions


def sampler(refill, limit):
    cls = load_extern_object("pkg://exercises.sampler", "TokenReplayBuffer")
    buffer = cls(
        trainer_mode="colocate_async",
        trainer_config={},
        max_off_policy_threshold=2,
        max_off_policy_strategy="drop",
        sampler_kwargs={"group_size": 2, "max_stale_fraction": limit},
        refill_fn=refill,
    )
    buffer._wait_for_next_poll = lambda *_: pytest.fail("A full batch should already be available")
    return buffer


def test_reject_refill_and_sample(queue):
    train = queue["train"]
    add_group(train, "pending", version=0, step=1, n=1, status="running")
    add_group(train, "old", version=0, step=1)  # Both age and token limits.
    add_group(train, "failed", version=2, step=3, status="failure")
    add_group(train, "incomplete", version=2, step=3, n=1)
    add_group(train, "keep", version=2, step=2)
    train["keep_0_0"]["version_lengths"] = [(1, 2), (2, 1)]
    calls = []

    def refill(n):
        calls.append(n)
        assert calls in ([3], [3, 1])
        if len(calls) == 1:
            add_group(train, "stale", version=1, step=3)  # Only the token limit.
            add_group(train, "B", version=2, step=3)
            add_group(train, "A", version=2, step=3)
        else:
            add_group(train, "C", version=2, step=3)
        return n

    buffer = sampler(refill, limit=0.5)
    batch, metrics = buffer.sample(global_steps=3, partition_id="train", batch_size=2)
    assert set(batch.keys) == {"keep_0_0", "keep_1_0", "A_0_0", "A_1_0"}
    assert calls == [3, 1]
    assert metrics["hw/dropped_groups"] == 4
    assert metrics["hw/groups"] == 2
    assert metrics["hw/stale_tokens"] == 2
    assert metrics["hw/response_tokens"] == 12
    assert "pending" in train
    assert "old_0_0" not in train

    batch, metrics = buffer.sample(global_steps=3, partition_id="train", batch_size=2)
    assert set(batch.keys) == {"B_0_0", "B_1_0", "C_0_0", "C_1_0"}
    assert metrics["hw/dropped_groups"] == 0


def test_disabled_token_filter_keeps_the_prompt_age_limit(queue):
    add_group(queue["train"], "delayed", version=2, step=1)
    add_group(queue["train"], "old", version=1, step=2)
    batch, metrics = sampler(None, None).sample(global_steps=3, partition_id="train", batch_size=1)
    assert set(batch.keys) == {"old_0_0", "old_1_0"}
    assert metrics["hw/dropped_groups"] == 1
    assert metrics["hw/stale_tokens"] == metrics["hw/response_tokens"] == 6


def test_validation_keeps_its_own_group_size_and_ignores_versions(queue):
    add_group(queue["val"], "v", version=0, step=1, n=1)
    del queue["val"]["v_0_0"]["version_lengths"]
    batch, metrics = sampler(None, 0).sample(global_steps=4, partition_id="val", batch_size=1)
    assert list(batch.keys) == ["v_0_0"]
    assert not metrics


@pytest.mark.asyncio
async def test_client_resumes_without_counting_prefix(monkeypatch):
    from unittest.mock import AsyncMock

    from omegaconf import OmegaConf

    from verl.workers.rollout import llm_server
    from verl.workers.rollout.replica import TokenOutput

    generate = AsyncMock(
        side_effect=[
            TokenOutput(
                token_ids=[3, 4], log_probs=[-1.0, -2.0], stop_reason="aborted", extra_fields={"global_steps": 0}
            ),
            TokenOutput(token_ids=[5], log_probs=[-0.1], stop_reason="completed", extra_fields={"global_steps": 1}),
        ]
    )
    monkeypatch.setattr(llm_server.LLMServerClient, "generate", generate)
    monkeypatch.setattr(llm_server.asyncio, "sleep", AsyncMock())
    config = OmegaConf.create({"actor_rollout_ref": {"rollout": {"name": "vllm", "response_length": 8}}})
    client = llm_server.FullyAsyncLLMServerClient(config=config, load_balancer_handle=None)
    params = {"max_tokens": 4}
    result = await client.generate("req", prompt_ids=[1, 2], sampling_params=params)

    assert params == {"max_tokens": 4}
    assert generate.await_count == 2
    assert generate.await_args.kwargs["prompt_ids"] == [1, 2, 3, 4]
    assert generate.await_args.kwargs["sampling_params"]["max_tokens"] == 2
    assert result.token_ids == [3, 4, 5]
    assert result.log_probs == [-1.0, -2.0, -0.1]
    assert result.extra_fields["version_lengths"] == [(0, 2), (1, 1)]
