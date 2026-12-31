import json
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor

from config import CONFIGS
from model import make_batch
from train import (
    argument_parser, build_model, precision_context, reference_step,
    setup_runtime, train_step,
)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def local_bytes(tensors):
    total = 0
    for tensor in tensors:
        if isinstance(tensor, DTensor):
            tensor = tensor.to_local()
        total += tensor.numel() * tensor.element_size()
    return total


def export_trace(step, device, mode, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    if dist.is_initialized():
        dist.barrier()
    with torch.profiler.profile(activities=activities, record_shapes=True) as profile:
        with torch.profiler.record_function(mode):
            step()
        synchronize(device)
    profile.export_chrome_trace(str(path))


def main():
    parser = argument_parser()
    parser.description = __doc__
    parser.set_defaults(config="benchmark", batch_size=2, seq_len=1024, steps=10, dtype="bf16")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--output", type=Path, help="Save the result as JSON on rank 0")
    parser.add_argument("--trace-dir", type=Path, help="Export a separate Chrome trace for each rank")
    args = parser.parse_args()
    if args.steps < 1 or args.warmup < 1:
        raise ValueError("Use at least one warmup step and one measured step.")
    if args.batch_size < 1 or args.accumulation_steps < 1 or args.batch_size % args.accumulation_steps:
        raise ValueError("Use a positive batch divisible by accumulation-steps.")
    if args.mode != "single" and args.seq_len % 2:
        raise ValueError("Use an even global sequence length.")
    device, mesh = setup_runtime(args.mode, args.device)
    try:
        config = CONFIGS[args.config]
        model = build_model(config, args.mode, device, mesh)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, foreach=False)
        # Reuse one synthetic batch; construction and transfers are outside the timed region.
        batch = make_batch(config, args.batch_size, args.seq_len, device=device)

        def step():
            with precision_context(device, args.dtype):
                if args.mode == "single":
                    return reference_step(model, optimizer, *batch, accumulation_steps=args.accumulation_steps)
                return train_step(model, optimizer, *batch, mode=args.mode, mesh=mesh,
                                  accumulation_steps=args.accumulation_steps)

        for _ in range(args.warmup):
            step()
        synchronize(device)
        if mesh is not None:
            dist.barrier()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        started = perf_counter()
        for _ in range(args.steps):
            loss = step()
        synchronize(device)
        elapsed = perf_counter() - started
        peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        state_tensors = [v for state in optimizer.state.values() for v in state.values()
                         if isinstance(v, torch.Tensor)]
        local = {
            "rank": dist.get_rank() if mesh is not None else 0,
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "elapsed_seconds": elapsed,
            "peak_allocated_mib": peak / 2**20 if peak is not None else None,
            "parameter_mib": local_bytes(model.parameters()) / 2**20,
            "optimizer_state_mib": local_bytes(state_tensors) / 2**20,
        }
        ranks = [local]
        if mesh is not None:
            ranks = [None] * dist.get_world_size()
            dist.all_gather_object(ranks, local)
        # TP ranks cooperate on one batch; Ulysses ranks split one sequence.
        # Neither mode multiplies the number of unique tokens by world_size.
        elapsed = max(row["elapsed_seconds"] for row in ranks)
        result = {
            "mode": args.mode, "config": args.config, "dtype": args.dtype,
            "torch": torch.__version__, "steps": args.steps,
            "batch_size": args.batch_size, "sequence_length": args.seq_len,
            "accumulation_steps": args.accumulation_steps,
            "step_ms": 1000 * elapsed / args.steps,
            "tokens_per_second": args.batch_size * args.seq_len * args.steps / elapsed,
            "last_loss": loss.item(), "ranks": ranks,
        }
        if local["rank"] == 0:
            print(json.dumps(result, indent=2), flush=True)
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(result, indent=2) + "\n")

        if args.trace_dir:
            export_trace(step, device, args.mode, args.trace_dir / f"{args.mode}_rank{local['rank']}.json")
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
