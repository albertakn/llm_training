from copy import deepcopy

import pytest

from exercises.replay_buffer import complete_groups, select_prompts


def sessions(uid, ids):
    return {f"{uid}_{i}_0": {"status": "success", "session": i} for i in ids}


def test_only_finished_prompts_and_complete_groups():
    tags = sessions("A", [3, 0, 2, 1]) | sessions("B", [0, 1]) | sessions("C", range(4))
    tags.update(sessions("running", range(4)))
    before = deepcopy(tags)
    groups = complete_groups({"A", "B", "C"}, tags, 4)
    assert set(groups) == {"A", "C"}
    assert [row["session"] for row in groups["A"]] == [0, 1, 2, 3]
    assert tags == before


@pytest.mark.parametrize("ids", [[0], [1, 2], [0, 1, 2]])
def test_require_exact_session_ids(ids):
    assert complete_groups({"a"}, sessions("a", ids), 2) == {}


def test_repeated_output_cannot_replace_missing_session():
    tags = sessions("a", [0])
    tags["a_0_1"] = {"status": "success"}
    assert complete_groups({"a"}, tags, 2) == {}


def test_failed_response_invalidates_whole_group():
    tags = sessions("a", range(2)) | sessions("b", range(2))
    tags["a_1_0"]["status"] = "failure"
    assert set(complete_groups({"a", "b"}, tags, 2)) == {"b"}


def test_selection_is_oldest_first_then_uid():
    steps = {"A": 9, "C": 1, "B": 1, "D": 0}
    ready = {"A", "B", "C"}
    assert select_prompts(ready, steps, 2) == ["B", "C"]
    assert ready == {"A", "B", "C"}


def test_no_partial_batch():
    assert select_prompts({"A"}, {"A": 0}, 2) == []
