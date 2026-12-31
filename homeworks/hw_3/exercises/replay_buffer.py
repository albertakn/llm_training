"""Single-turn GRPO sampling from TransferQueue metadata."""


def complete_groups(finished: set[str], tags: dict[str, dict], group_size: int) -> dict[str, list[dict]]:
    """Return a mapping from prompt ID to response tags in session order.

    Only consider IDs in finished. Each prompt needs exactly one tag per
    session from 0 to group_size - 1, keyed by "{uid}_{session_id}_0".
    Every tag must have status "success". Skip the entire group if any
    response is missing, failed or unexpected.

    For group_size=2, prompt A needs A_0_0 and A_1_0. A_0_1 is a second
    output from session 0 and cannot replace A_1_0. Leave tags unchanged.
    """
    if group_size < 1:
        raise ValueError("group_size must be positive")
    raise NotImplementedError("complete_groups")


def select_prompts(ready: set[str], prompt_steps: dict[str, int], batch_size: int) -> list[str]:
    """Choose batch_size prompt IDs from ready without changing the inputs.

    prompt_steps[uid] is the step when the prompt was sent for generation.
    Take the earliest submissions first. For the same step, take IDs in
    ascending order. Return [] if there are too few ready prompts for a full batch.
    """
    raise NotImplementedError("select_prompts")
