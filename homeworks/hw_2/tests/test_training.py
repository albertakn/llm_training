import copy

import pytest
import torch
import torch.nn.functional as F

from _checks import assert_close, assert_parameters_match
from config import ModelConfig
from model import Transformer, make_batch
from parallel import parallelize_transformer
from train import train_step


pytestmark = pytest.mark.distributed


@pytest.mark.parametrize("mode", ["tp", "tp_sp", "tp_sp_loss"])
def test_training_and_accumulation_match_single_gpu(mesh, mode):
    torch.manual_seed(83)
    config = ModelConfig()
    initial = Transformer(config).to(mesh.device_type)
    for accumulation in (1, 2):
        reference = copy.deepcopy(initial)
        model = parallelize_transformer(
            copy.deepcopy(initial), mesh,
            sequence_parallel=mode != "tp", parallel_loss=mode == "tp_sp_loss",
        )
        optimizer = torch.optim.SGD(model.parameters(), lr=0.03, momentum=0.9, foreach=False)
        reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.03, momentum=0.9)
        for step in range(3):
            tokens, targets = make_batch(config, 4, 16, step=step, device=mesh.device_type)
            reference_optimizer.zero_grad(set_to_none=True)
            expected = F.cross_entropy(reference(tokens).flatten(0, 1), targets.flatten())
            expected.backward()
            reference_optimizer.step()
            actual = train_step(
                model, optimizer, tokens, targets, mode=mode, mesh=mesh,
                accumulation_steps=accumulation,
            )
            assert_close(actual, expected)
            assert_parameters_match(model, reference)
