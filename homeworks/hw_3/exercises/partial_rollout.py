"""One response, possibly split across several generation calls."""


class PartialRollout:
    def __init__(self, prompt_ids: list[int], max_tokens: int | None):
        self.prompt_ids = prompt_ids
        self.max_tokens = max_tokens
        self.token_ids: list[int] = []
        self.log_probs: list[float] = []
        self.version_lengths: list[tuple[int, int]] | None = []
        self.stop_reason: str | None = None

    def next_request(self) -> tuple[list[int], int | None]:
        """Return (prefix_ids, remaining_tokens) for the next generation call.

        The prefix includes the original prompt and everything generated so far.
        Only generated tokens count toward max_tokens. If max_tokens is None,
        return None for the remaining limit. Leave the original prompt unchanged.

        With prompt [10, 11], a limit of 5 and two generated tokens [21, 22],
        the next request is ([10, 11, 21, 22], 3).
        """
        raise NotImplementedError("PartialRollout.next_request")

    def append(
        self,
        token_ids: list[int],
        log_probs: list[float] | None,
        version: int | None,
        stop_reason: str | None,
    ) -> bool:
        """Save one fragment and return True if generation should resume.

        The server sends only the new tokens. Append them and their log_probs
        (if provided) in order, even when the request was interrupted.

        Record one (version, token_count) pair per nonempty fragment in
        version_lengths. If a nonempty fragment has no version, set
        version_lengths to None for the rest of this response.

        At the token limit, set self.stop_reason to "length" and return False.
        Otherwise, save the server's stop_reason and return True only for
        "abort" or "aborted", even if no tokens arrived.
        """
        if self.max_tokens is not None and len(self.token_ids) + len(token_ids) > self.max_tokens:
            raise ValueError("The server exceeded the response budget")
        if log_probs is not None and len(log_probs) != len(token_ids):
            raise ValueError("Expected one log probability per token")
        if token_ids and self.token_ids and bool(self.log_probs) != (log_probs is not None):
            raise ValueError("Log probabilities must be enabled for all fragments or none")

        raise NotImplementedError("PartialRollout.append")
