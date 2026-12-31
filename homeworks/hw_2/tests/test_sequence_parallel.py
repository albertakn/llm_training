import copy

import pytest
import torch
from torch.distributed.tensor import DTensor, Replicate, Shard

from _checks import assert_close
from config import ModelConfig
from model import Transformer, make_batch
from parallel import parallelize_transformer


pytestmark = pytest.mark.distributed


def test_sequence_shards_survive_between_blocks(mesh):
    torch.manual_seed(59)
    config = ModelConfig(n_layers=2)
    reference = Transformer(config).to(mesh.device_type)
    model = parallelize_transformer(copy.deepcopy(reference), mesh, sequence_parallel=True)
    tokens, _ = make_batch(config, 2, 16, device=mesh.device_type)
    observed = []

    def check_activation(module, args, output):
        assert isinstance(output, DTensor), "SP boundaries must retain DTensor layout metadata."
        assert output.placements == (Shard(1),)
        assert output.shape == (2, 16, config.d_model)
        assert output.to_local().shape == (2, 8, config.d_model)
        observed.append(module)

    watched = [model.norm]
    for block in model.blocks:
        watched.extend((block.norm1, block.norm2, block))
        for norm in (block.norm1, block.norm2):
            assert isinstance(norm.weight, DTensor)
            assert norm.weight.placements == (Replicate(),)
    handles = [module.register_forward_hook(check_activation) for module in watched]
    try:
        actual = model(tokens)
    finally:
        for handle in handles:
            handle.remove()
    assert len(observed) == len(watched)
    assert_close(actual, reference(tokens))
