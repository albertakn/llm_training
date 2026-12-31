import argparse
from contextlib import nullcontext
from datetime import timedelta
import os

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.nn.parallel import DistributedDataParallel as DDP

from config import CONFIGS
from model import Transformer, make_batch
from parallel import backward_loss, parallelize_transformer
from ulysses import UlyssesAttention, split_sequence


MODES = ("single", "tp", "tp_sp", "tp_sp_loss", "ulysses")


def train_step(model, optimizer, tokens, targets, *, mode="tp", mesh=None, accumulation_steps=1):
    """Task 5: perform ONE optimizer update and return the detached mean loss.

    Both ranks receive the same complete logical batch. Split its batch axis
    into equal microbatches. Clear gradients once, scale each backward by the
    number of microbatches, and update the optimizer once. backward_loss returns
    the unscaled loss for logging. Do not count replicated TP tokens twice.

    Bonus B: for mode='ulysses', model is already wrapped in DDP. Split each
    microbatch along sequence with split_sequence and pass its global positions
    to model. Synchronize DDP gradients only on the final microbatch (no_sync
    must cover forward and backward), and return the mean loss over both ranks.
    All sequences have equal length and every target token is valid.
    """
    if accumulation_steps < 1 or tokens.shape[0] % accumulation_steps:
        raise ValueError("The batch size must be divisible by accumulation_steps.")
    raise NotImplementedError("Task 5: implement the distributed training step")


def reference_step(model, optimizer, tokens, targets, *, accumulation_steps=1):
    """Complete single-device baseline, including gradient accumulation."""
    if accumulation_steps < 1 or tokens.shape[0] % accumulation_steps:
        raise ValueError("The batch size must be divisible by accumulation_steps.")
    optimizer.zero_grad(set_to_none=True)
    total = torch.zeros((), device=tokens.device)
    for x, y in zip(tokens.chunk(accumulation_steps), targets.chunk(accumulation_steps)):
        total += backward_loss(model(x), y, scale=1 / accumulation_steps)
    optimizer.step()
    return total / accumulation_steps


def setup_runtime(mode, device_type):
    if device_type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use --device cpu only for correctness debugging.")
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device(device_type, local_rank) if device_type == "cuda" else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if mode == "single":
        if int(os.environ.get("WORLD_SIZE", 1)) != 1:
            raise ValueError("Run the single-device reference with python, not two torchrun workers.")
        return device, None
    if int(os.environ.get("WORLD_SIZE", 0)) != 2:
        raise ValueError("Use torchrun --standalone --nproc-per-node=2 for distributed modes.")
    dist.init_process_group(
        backend="nccl" if device.type == "cuda" else "gloo",
        timeout=timedelta(seconds=120),
    )
    return device, init_device_mesh(device.type, (2,))


def build_model(config, mode, device, mesh):
    torch.manual_seed(42)
    model = Transformer(config).to(device)
    if mode in ("tp", "tp_sp", "tp_sp_loss"):
        model = parallelize_transformer(
            model, mesh, sequence_parallel=mode != "tp", parallel_loss=mode == "tp_sp_loss"
        )
    elif mode == "ulysses":
        for block in model.blocks:
            block.attn = UlyssesAttention(block.attn, mesh)
        model = DDP(model, device_ids=[device.index] if device.type == "cuda" else None)
    return model


def precision_context(device, dtype):
    if dtype == "bf16":
        if device.type != "cuda":
            raise ValueError("Use fp32 for CPU correctness debugging.")
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, default="single")
    parser.add_argument("--config", choices=CONFIGS, default="correctness")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--batch-size", type=int, default=4, help="Logical batch shared by the two TP ranks")
    parser.add_argument("--seq-len", type=int, default=32, help="Global sequence length, before any sharding")
    parser.add_argument("--accumulation-steps", type=int, default=1)
    parser.add_argument("--steps", type=int, default=5)
    return parser


def main():
    args = argument_parser().parse_args()
    if args.steps < 1 or args.batch_size < 1 or args.accumulation_steps < 1:
        raise ValueError("steps, batch-size and accumulation-steps must be positive.")
    if args.mode != "single" and args.seq_len % 2:
        raise ValueError("Use an even sequence length for the two-device homework.")
    device, mesh = setup_runtime(args.mode, args.device)
    try:
        config = CONFIGS[args.config]
        model = build_model(config, args.mode, device, mesh)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, foreach=False)
        for step in range(args.steps):
            x, y = make_batch(config, args.batch_size, args.seq_len, step=step, device=device)
            with precision_context(device, args.dtype):
                if args.mode == "single":
                    loss = reference_step(model, optimizer, x, y, accumulation_steps=args.accumulation_steps)
                else:
                    loss = train_step(model, optimizer, x, y, mode=args.mode, mesh=mesh,
                                      accumulation_steps=args.accumulation_steps)
            if mesh is None or dist.get_rank() == 0:
                print(f"step={step + 1} loss={loss.item():.6f}", flush=True)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
