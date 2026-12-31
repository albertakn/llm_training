"""Small assertions shared by the correctness tests."""

import torch
from torch.distributed.tensor import DTensor, Shard


def full(tensor):
    tensor = tensor.detach()
    return tensor.full_tensor() if isinstance(tensor, DTensor) else tensor


def assert_close(actual, expected):
    torch.testing.assert_close(full(actual), full(expected), rtol=2e-4, atol=2e-5)


def assert_gradient_close(actual, expected):
    actual, expected = full(actual), full(expected)
    torch.testing.assert_close(actual, expected, rtol=5e-4, atol=1e-6)
    error = torch.linalg.vector_norm(actual - expected)
    tolerance = 5e-4 * torch.linalg.vector_norm(expected) + 1e-7
    assert error <= tolerance, f"Gradient error {error.item():.3g} exceeds {tolerance.item():.3g}."


def assert_parameters_match(actual, expected, *, gradients=False):
    actual_params = dict(actual.named_parameters())
    expected_params = dict(expected.named_parameters())
    assert actual_params.keys() == expected_params.keys()
    for name, reference in expected_params.items():
        parameter = actual_params[name]
        if gradients:
            assert parameter.grad is not None, f"Missing gradient: {name}"
            assert reference.grad is not None, f"Missing reference gradient: {name}"
            assert_gradient_close(parameter.grad, reference.grad)
        else:
            assert_close(parameter, reference)


def assert_weight_shard(parameter, dim, degree=2):
    assert isinstance(parameter, DTensor), "The weight must be a DTensor."
    assert parameter.placements == (Shard(dim),)
    expected = list(parameter.shape)
    expected[dim] //= degree
    assert tuple(parameter.to_local().shape) == tuple(expected)
