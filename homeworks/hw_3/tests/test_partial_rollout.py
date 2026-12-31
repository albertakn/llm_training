import pytest

from exercises.partial_rollout import PartialRollout


@pytest.mark.parametrize("cut", [2, 4])
def test_resume_after_partial_response(cut):
    prompt = [10, 11]
    tokens = [21, 22, 23, 24, 25]
    scores = [-0.1, -0.2, -0.3, -0.4, -0.5]
    response = PartialRollout(prompt, max_tokens=8)

    assert response.next_request() == ([10, 11], 8)
    assert response.append(tokens[:cut], scores[:cut], 0, "aborted")
    assert response.next_request() == (prompt + tokens[:cut], 8 - cut)
    assert not response.append(tokens[cut:], scores[cut:], 1, "completed")

    assert response.version_lengths == [(0, cut), (1, 5 - cut)]
    assert response.token_ids == tokens
    assert response.log_probs == scores
    assert response.stop_reason == "completed"
    assert prompt == [10, 11]


def test_empty_abort_preserves_prefix_and_budget():
    response = PartialRollout([9], max_tokens=4)
    assert response.append([10], [-0.1], 0, "abort")
    assert response.append([], None, 1, "aborted")
    assert response.next_request() == ([9, 10], 3)
    assert not response.append([11, 12], [-0.2, -0.3], 2, "completed")
    assert response.version_lengths == [(0, 1), (2, 2)]
    assert response.log_probs == [-0.1, -0.2, -0.3]


def test_abort_at_limit_does_not_send_another_request():
    response = PartialRollout([8], max_tokens=4)
    assert response.append([12, 13], None, 3, "abort")
    assert response.append([14], None, 4, "aborted")
    assert response.next_request() == ([8, 12, 13, 14], 1)
    assert not response.append([15], None, 5, "abort")
    assert response.stop_reason == "length"
    assert response.version_lengths == [(3, 2), (4, 1), (5, 1)]
    assert response.log_probs == []


def test_unversioned_server_does_not_invent_weight_versions():
    response = PartialRollout([8], max_tokens=None)
    assert response.append([4], None, None, "aborted")
    assert response.next_request() == ([8, 4], None)
    assert not response.append([5], None, 1, "length")
    assert response.version_lengths is None


def test_invalid_fragment_is_rejected_before_mutating_state():
    response = PartialRollout([8], max_tokens=2)
    assert response.append([4], [-0.1], 1, "abort")
    with pytest.raises(ValueError):
        response.append([5, 6], [-0.2, -0.3], 2, "completed")
    with pytest.raises(ValueError):
        response.append([5], [], 2, "completed")
    with pytest.raises(ValueError):
        response.append([5], None, 2, "completed")
    assert response.next_request() == ([8, 4], 1)
    assert response.log_probs == [-0.1]
    assert response.version_lengths == [(1, 1)]
