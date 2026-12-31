import torch
from torch import nn
from torch.nn import functional as F
from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor
from torch.distributed.tensor.parallel import (
    ColwiseParallel,
    PrepareModuleInput,
    RowwiseParallel,
    SequenceParallel,
    loss_parallel,
    parallelize_module,
)

from model import FeedForward


class DTensorMLP(nn.Module):
    """Distribute a reference MLP without changing its weights or parameter names.

    The input is a replicated DTensor of logical shape [B, S, D]. Return a
    DTensor with output_layout: Replicate() or Shard(1). Keep the names
    gate_proj.weight, up_proj.weight and down_proj.weight for comparison.
    """

    def __init__(self, reference: FeedForward, mesh, output_layout=Replicate()):
        super().__init__()
        self.output_layout = output_layout
        # Task 1: copy the three projections and distribute their parameters.
        # Use DTensor operations here; do not call parallelize_module yet.
        raise NotImplementedError("Task 1: initialize the sharded MLP")

    def forward(self, x):
        # Task 1: compute the MLP and resolve its partial output.
        raise NotImplementedError("Task 1: implement the DTensor MLP forward")


def parallelize_transformer(model, mesh, *, sequence_parallel=False, parallel_loss=False):
    """Modify and return model, preserving its parameter names and initial values.

    Task 2: shard embeddings, attention, MLPs and the output projection with
    public TP styles. Update each attention module's local number of heads.

    Task 3: keep block boundaries and normalization activations sequence-sharded
    when sequence_parallel=True. Handle the positions argument to attention:
    it is a regular tensor of global positions, not a sharded activation.

    Task 4: when parallel_loss=True, return logits as a DTensor with logical
    shape [B, S, V] and placement Shard(2). Otherwise return a full local Tensor.
    Do not gather full weights during forward. Apply this function only once,
    before constructing the optimizer.
    """
    if mesh.ndim != 1 or mesh.size() != 2:
        raise ValueError("This homework uses a one-dimensional mesh of two devices.")

    # Task 2: choose parallel styles for the embedding and output projection.
    # Task 3 will also need their input/output layouts to match sequence shards.
    model_plan = {
        "tok_embeddings": ...,
        "lm_head": ...,
    }
    raise NotImplementedError("Task 2: fill model_plan and remove this line")

    if sequence_parallel:
        # Task 3: normalize sequence-sharded activations.
        model_plan["norm"] = ...

    if parallel_loss:
        # Task 4: keep vocabulary-sharded logits as a DTensor.
        model_plan["lm_head"] = ...

    parallelize_module(model, mesh, model_plan)

    for block in model.blocks:
        # Task 2: set the local number of heads and choose projection styles.
        block.attn.n_heads = ...
        block_plan = {
            "attn.q_proj": ...,
            "attn.k_proj": ...,
            "attn.v_proj": ...,
            "attn.out_proj": ...,
            "mlp.gate_proj": ...,
            "mlp.up_proj": ...,
            "mlp.down_proj": ...,
        }
        raise NotImplementedError("Task 2: fill n_heads and block_plan, then remove this line")

        if sequence_parallel:
            # Task 3: add normalization and input layout conversions.
            # Adjust the projection output layouts above to preserve SP residuals.
            block_plan.update({
                "norm1": ...,
                "norm2": ...,
                "attn": ...,
                "mlp": ...,
            })

        parallelize_module(block, mesh, block_plan)

    return model


def backward_loss(logits, targets, *, parallel_loss=False, scale=1.0):
    """Backpropagate scale * mean token loss; return the UNSCALED detached loss.

    Targets are already shifted, have shape [B, S], and contain valid token IDs.
    For parallel_loss=True, logits are vocabulary-sharded DTensors. Both the
    cross-entropy and backward must run inside the loss_parallel context.
    Return a regular scalar Tensor on the local device in either mode.
    """
    if parallel_loss:
        # Task 4: use loss_parallel without gathering vocabulary logits.
        raise NotImplementedError("Task 4: implement vocabulary-parallel loss and backward")
    loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
    (loss * scale).backward()
    return loss.detach()
