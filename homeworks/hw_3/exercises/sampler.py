"""Filter GRPO groups by the fraction of tokens generated with older weights."""

from exercises.replay_buffer import complete_groups, select_prompts
from verl.trainer.ppo.v1.replay_buffer import ReplayBufferAsync


def count_tokens(responses: list[dict], current_version: int) -> tuple[int, int]:
    """Return (stale_tokens, total_tokens) across all responses. Exclude prompts.

    Each response stores (version, token_count) pairs in version_lengths.
    A token is stale if its version is below current_version. For example,
    a single response with [(0, 2), (1, 3)] gives (2, 5) at version 1 and
    (5, 5) at version 2.

    Validate each response separately. Versions must be integers in
    [0, current_version]. Counts must be positive integers that sum to
    response_len. An empty response has version_lengths=[]. Raise ValueError
    for missing or invalid metadata.
    """
    raise NotImplementedError("count_tokens")


def stale_groups(groups: dict[str, list[dict]], current_version: int, max_stale_fraction: float | None) -> set[str]:
    """Return the set of prompt IDs whose stale token fraction exceeds the limit.

    Count tokens across all responses in each group. If one response has
    1 stale token out of 1 and another has 0 out of 9, the group is 10% stale.
    Keep it at a limit of 0.10 and reject it at 0.09.

    Keep groups with zero tokens. Return an empty set if max_stale_fraction
    is None. Raise ValueError for a limit outside [0, 1].
    """
    raise NotImplementedError("stale_groups")


class TokenReplayBuffer(ReplayBufferAsync):
    def __init__(self, *, sampler_kwargs, **kwargs):
        super().__init__(sampler_kwargs=sampler_kwargs, **kwargs)
        self.group_size = sampler_kwargs["group_size"]
        self.limit = sampler_kwargs.get("max_stale_fraction")
        self.poll_interval = sampler_kwargs.get("poll_interval", self.poll_interval)
        self.dropped = 0

    def _terminal_eviction_reasons(self, global_steps, partition_id):
        """Tell verl which training prompts to discard before sampling a batch.

        Keep the base class decisions, including the prompt age limit.
        For training only, add finished prompts without a complete group to
        failed. Running prompts can still receive responses, so leave them alone.
        Add the IDs returned by stale_groups to stale. Use global_steps - 1 as
        the current weight version and self.limit as the stale token threshold.

        Leave filtered and counts unchanged. The caller handles replacements.
        """
        stale, filtered, failed, counts = super()._terminal_eviction_reasons(global_steps, partition_id)
        if partition_id == "train":
            finished = self.finished_keys[partition_id]
            groups = complete_groups(finished, self.partitions[partition_id], self.group_size)  # noqa: F841
            raise NotImplementedError("TokenReplayBuffer._terminal_eviction_reasons")
        return stale, filtered, failed, counts

    def _evict_terminal_groups(self, global_steps, partition_id, eviction_reasons):
        result = super()._evict_terminal_groups(global_steps, partition_id, eviction_reasons)
        if partition_id == "train":
            self.dropped += len(result[0])
        return result

    def _select_prompt_uids(self, partition_id, sampleable_keys, batch_size):
        if partition_id != "train":
            return super()._select_prompt_uids(partition_id, sampleable_keys, batch_size)
        steps = self.prompt_global_steps[partition_id]
        selected = select_prompts(sampleable_keys, steps, batch_size)
        return selected, dict(self.partitions[partition_id]), dict(steps)

    def sample(self, global_steps, partition_id, batch_size):
        batch, metrics = super().sample(global_steps, partition_id, batch_size)
        if partition_id == "train":
            stale, total = count_tokens(batch.tags, global_steps - 1)
            metrics["hw/stale_tokens"] = stale
            metrics["hw/response_tokens"] = total
            metrics["hw/groups"] = len(batch.keys) // self.group_size
            metrics["hw/dropped_groups"] = self.dropped
            self.dropped = 0
        return batch, metrics
