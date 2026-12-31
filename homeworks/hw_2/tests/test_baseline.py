import torch

from config import ModelConfig
from model import Transformer, make_batch


def test_baseline_is_causal():
    torch.manual_seed(17)
    config = ModelConfig()
    model = Transformer(config)
    tokens, targets = make_batch(config, 2, 12)
    changed = tokens.clone()
    changed[:, 7:] = (changed[:, 7:] + 1) % config.vocab_size
    with torch.no_grad():
        output = model(tokens)
        altered = model(changed)
    assert output.shape == (2, 12, config.vocab_size)
    torch.testing.assert_close(output[:, :7], altered[:, :7])
    torch.testing.assert_close(tokens[:, 1:], targets[:, :-1])


def test_batches_are_reproducible_and_change_between_steps():
    config = ModelConfig()
    first = make_batch(config, 2, 8, step=0)
    repeated = make_batch(config, 2, 8, step=0)
    following = make_batch(config, 2, 8, step=1)
    for left, right in zip(first, repeated):
        torch.testing.assert_close(left, right)
    assert not torch.equal(first[0], following[0])
