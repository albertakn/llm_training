"""Observe upstream calls without changing rollout, reward, or optimization logic."""

import fcntl
from functools import wraps
from importlib.abc import Loader, MetaPathFinder
from importlib.machinery import PathFinder
import inspect
import json
import os
from pathlib import Path
import sys
import time

_installed = False


def append(name, record):
    path = Path(os.environ["WEEK06_ARTIFACT_DIR"]) / name
    def encode(value):
        if hasattr(value, "tolist"):
            return value.tolist()
        if hasattr(value, "item"):
            return value.item()
        raise TypeError(type(value).__name__)
    line = json.dumps(record, default=encode, ensure_ascii=False) + "\n"
    with path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.write(line)
        stream.flush()
        fcntl.flock(stream, fcntl.LOCK_UN)


def record_interval(phase, start, end, *, resource="controller", step=None, **extra):
    append("events.jsonl", {
        "phase": phase, "start_s": start, "end_s": end,
        "resource": resource, "step": step, "pid": os.getpid(), **extra,
    })


def timed(cls, name, phase):
    original = getattr(cls, name)
    if inspect.iscoroutinefunction(original):
        @wraps(original)
        async def async_wrapped(self, *args, **kwargs):
            start = time.time()
            step = getattr(self, "global_steps", kwargs.get("global_steps"))
            try:
                return await original(self, *args, **kwargs)
            finally:
                record_interval(phase, start, time.time(), step=step)
        setattr(cls, name, async_wrapped)
        return

    @wraps(original)
    def wrapped(self, *args, **kwargs):
        start = time.time()
        step = getattr(self, "global_steps", kwargs.get("global_steps"))
        result = original(self, *args, **kwargs)
        if inspect.isawaitable(result):
            async def finish():
                try:
                    return await result
                finally:
                    record_interval(phase, start, time.time(), step=step)
            return finish()
        record_interval(phase, start, time.time(), step=step)
        return result
    setattr(cls, name, wrapped)


def capture_batch(trainer, batch):
    import numpy as np
    import transfer_queue as tq

    fields = ["uid", "prompts", "responses", "response_mask", "rm_scores",
              "advantages", "rollout_log_probs", "old_log_probs", "extra_fields"]
    data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=fields)
    def padded(name, padding=0):
        value = data[name]
        if value.is_nested:
            value = value.to_padded_tensor(padding=padding)
        return value.detach().cpu()
    mask = padded("response_mask").bool()
    arrays = {
        name: padded(name).float().numpy()
        for name in ("rollout_log_probs", "old_log_probs")
    }
    arrays.update(response_mask=mask.numpy(), responses=padded("responses").numpy(),
                  step=np.array(trainer.global_steps))
    np.savez_compressed(Path(os.environ["WEEK06_ARTIFACT_DIR"]) / "stability.npz", **arrays)
    prompts = data["prompts"].unbind()
    responses = data["responses"].unbind()
    rewards, advantages = padded("rm_scores"), padded("advantages")
    uids = list(data["uid"])
    metadata = list(data["extra_fields"])
    for index in range(len(batch)):
        valid = mask[index]
        extra = metadata[index] or {}
        append("samples.jsonl", {
            "step": trainer.global_steps, "prompt_id": uids[index],
            "trajectory_id": batch.keys[index],
            "prompt": trainer.tokenizer.decode(prompts[index], skip_special_tokens=True),
            "response": trainer.tokenizer.decode(responses[index], skip_special_tokens=True),
            "reward": rewards[index].sum().item(),
            "advantage": advantages[index][valid].mean().item() if valid.any() else 0.0,
            "policy_version_min": extra.get("min_global_steps"),
            "policy_version_max": extra.get("max_global_steps"),
        })


def patch_trainer(module):
    PPOTrainer = module.PPOTrainer
    for method, phase in (
        ("_sample_replay", "sample_wait"), ("_compute_old_log_prob", "old_log_prob"),
        ("_compute_ref_log_prob", "reference_log_prob"), ("_compute_advantage", "advantage"),
        ("_update_actor", "actor_update"),
    ):
        timed(PPOTrainer, method, phase)
    compute_advantage = PPOTrainer._compute_advantage
    @wraps(compute_advantage)
    def with_capture(self, batch, metrics):
        result = compute_advantage(self, batch, metrics)
        capture_batch(self, result)
        return result
    PPOTrainer._compute_advantage = with_capture


def patch_checkpoint(module):
    from verl.utils.distributed.ray_utils import auto_await

    for method, phase in (
        ("update_weights", "weight_sync"), ("abort_replicas", "abort"),
        ("resume_generation_replicas", "resume"),
    ):
        # auto_await inspects its caller's frame, so it must remain the outer wrapper.
        original = getattr(module.CheckpointEngineManager, method)
        setattr(module.CheckpointEngineManager, method, original.__wrapped__)
        timed(module.CheckpointEngineManager, method, phase)
        observed = getattr(module.CheckpointEngineManager, method)
        setattr(module.CheckpointEngineManager, method, auto_await(observed))


def patch_tracking(module):
    Tracking = module.Tracking
    log = Tracking.log
    @wraps(log)
    def with_metrics(self, data, step, backend=None):
        append("metrics.jsonl", {"step": step, "metrics": data})
        return log(self, data, step, backend=backend)
    Tracking.log = with_metrics


def patch_client(module):
    LLMServerClient = module.LLMServerClient
    generate = LLMServerClient.generate
    @wraps(generate)
    async def with_segments(self, request_id, **kwargs):
        start = time.time()
        result = await generate(self, request_id, **kwargs)
        end = time.time()
        progress = getattr(self, "_seminar_progress", None)
        if progress is None:
            progress = self._seminar_progress = {}
        segment, token_start = progress.get(request_id, (0, 0))
        token_end = token_start + len(result.token_ids)
        version = result.extra_fields.get("global_steps")
        append("partial_rollouts.jsonl", {
            "request_id": request_id, "segment_index": segment,
            "token_start": token_start, "token_end": token_end,
            "policy_version": version, "stop_reason": result.stop_reason,
            "start_s": start, "end_s": end,
            "token_ids": result.token_ids,
        })
        record_interval("rollout_request", start, end, resource=f"rollout_client:{os.getpid()}",
                        step=version, request_id=request_id, segment_index=segment)
        if result.stop_reason in ("aborted", "abort"):
            progress[request_id] = (segment + 1, token_end)
        else:
            progress.pop(request_id, None)
        return result
    LLMServerClient.generate = with_segments


PATCHES = {
    "verl.trainer.ppo.v1.trainer_base": patch_trainer,
    "verl.checkpoint_engine.base": patch_checkpoint,
    "verl.utils.logger.tracking": patch_tracking,
    "verl.workers.rollout.llm_server": patch_client,
}


class ObservedLoader(Loader):
    """Run one observer patch after the module's normal import has completed."""

    def __init__(self, loader, patch):
        self.loader, self.patch = loader, patch

    def create_module(self, spec):
        return self.loader.create_module(spec)

    def exec_module(self, module):
        self.loader.exec_module(module)
        self.patch(module)

    def __getattr__(self, name):
        return getattr(self.loader, name)


class ObservationFinder(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname not in PATCHES:
            return None
        spec = PathFinder.find_spec(fullname, path, target)
        if spec is not None and spec.loader is not None:
            spec.loader = ObservedLoader(spec.loader, PATCHES[fullname])
        return spec


def install():
    """Register observers without importing Torch/verl before Ray binds GPU visibility."""
    global _installed
    if _installed or "WEEK06_ARTIFACT_DIR" not in os.environ:
        return
    _installed = True
    # A worker setup hook runs before its actor constructor. Eager trainer imports
    # can initialize CUDA while every worker still sees the same first GPU.
    sys.meta_path.insert(0, ObservationFinder())
    for name, patch in PATCHES.items():
        if name in sys.modules:
            patch(sys.modules[name])
