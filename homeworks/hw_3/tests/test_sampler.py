import pytest

from exercises.sampler import count_tokens, stale_groups


def response(*chunks):
    return {"response_len": sum(n for _, n in chunks), "version_lengths": list(chunks)}


def test_same_version_range_different_token_counts():
    a = response((0, 2), (1, 3))
    b = response((0, 4), (1, 1))
    assert count_tokens([a], 1) == (2, 5)
    assert count_tokens([b], 1) == (4, 5)
    assert stale_groups({"A": [a], "B": [b]}, 1, 0.5) == {"B"}


def test_weight_by_token_count_and_keep_boundary():
    group = {"A": [response((1, 1)), response((2, 9))]}
    assert stale_groups(group, 2, 0.10) == set()
    assert stale_groups(group, 2, 0.09) == {"A"}


def test_waiting_can_make_every_token_stale():
    rows = [response((0, 2), (1, 1), (2, 2)), response((2, 5))]
    assert count_tokens(rows, 2) == (3, 10)
    assert count_tokens(rows, 3) == (10, 10)
    assert stale_groups({"A": rows}, 3, 1.0) == set()
    assert stale_groups({"A": rows}, 3, None) == set()


def test_zero_limit_and_empty_response():
    groups = {"A": [response((1, 2))], "B": [response()], "C": [response((0, 1))]}
    assert stale_groups(groups, 1, 0.0) == {"C"}


@pytest.mark.parametrize("limit", [-0.01, 1.01])
def test_bad_limit(limit):
    with pytest.raises(ValueError):
        stale_groups({}, 1, limit)


@pytest.mark.parametrize(
    "row",
    [
        {"response_len": 5},
        response((0, -1)),
        response((0, 0)),
        response((-1, 1)),
        response((2, 1)),
        {"version_lengths": [(0, 1)], "response_len": 2},
    ],
)
def test_invalid_metadata(row):
    with pytest.raises(ValueError):
        count_tokens([row], 1)


def test_validate_lengths_per_response():
    a = {"version_lengths": [(1, 2)], "response_len": 3}
    b = {"version_lengths": [(1, 3)], "response_len": 2}
    with pytest.raises(ValueError):
        count_tokens([a, b], 1)
