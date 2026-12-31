"""Launch the archived seminar examples with torchrun."""

import argparse
import importlib
import os

import torch
import torch.distributed as dist

from common import (
    add_distributed_args,
    cleanup_distributed,
    ordered_print,
    rank,
    setup_distributed,
    world_size,
)


PARTS = {
    "part1": "part1_fsdp",
    "part2": "part2_collectives",
    "part3": "part3_naive_all_gather",
    "part4": "part4_ring_all_gather",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="part", required=True)
    for name, module_name in PARTS.items():
        subparser = subparsers.add_parser(name)
        add_distributed_args(subparser)
        module = importlib.import_module(module_name)
        module.add_args(subparser)
        subparser.set_defaults(module=module)
    return parser


def validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    missing = [key for key in ("RANK", "WORLD_SIZE", "LOCAL_RANK") if key not in os.environ]
    if missing:
        parser.error("Use torchrun --standalone --nproc-per-node=2 run_seminar.py ...")
    if args.backend not in ("nccl", "gloo"):
        parser.error("Supported backends: nccl (GPU), gloo (CPU).")
    if args.part == "part1":
        if args.backend != "nccl":
            parser.error("part1 uses CUDA FSDP2 and requires --backend nccl.")
        positive = ("steps", "repeat", "batch_size", "vocab_size", "hidden_size", "layers")
        if any(getattr(args, name) <= 0 for name in positive):
            parser.error("Steps, repeat, batch size and model dimensions must be positive.")
        if args.seq_len < 2 or args.warmup_steps < 0:
            parser.error("Sequence length must be >= 2; warmup steps must be >= 0.")
    if args.part == "part2" and args.collectives_demo != "collective":
        if int(os.environ["WORLD_SIZE"]) < 2:
            parser.error("The point-to-point demo requires at least two processes.")
    if args.part == "part4" and args.ring_impl == "student":
        parser.error("The archive contains only the ring solution, no student implementation.")
    if args.backend == "nccl":
        if not torch.cuda.is_available():
            parser.error("CUDA is unavailable. Parts 2-4 can use --backend gloo on CPU.")
        local_rank = int(os.environ["LOCAL_RANK"])
        if not 0 <= local_rank < torch.cuda.device_count():
            parser.error("--nproc-per-node must not exceed the number of visible GPUs.")
        if args.part == "part1":
            with torch.cuda.device(local_rank):
                if not torch.cuda.is_bf16_supported(including_emulation=False):
                    parser.error("part1 requires a GPU with native BF16 support.")


def run_ring(module, device: torch.device) -> None:
    """Supply the demonstration entry point missing from the ring archive file."""
    module.explain_ring_all_gather()
    x = torch.arange(4, device=device, dtype=torch.int64) + 10 * rank()
    expected = [torch.empty_like(x) for _ in range(world_size())]
    dist.all_gather(expected, x)
    actual = module.ring_all_gather_solution(x)
    torch.testing.assert_close(torch.cat(actual), torch.cat(expected), rtol=0, atol=0)
    ordered_print(
        f"local x={x.tolist()} | builtin={torch.cat(expected).tolist()} | "
        f"ring={torch.cat(actual).tolist()} | match=True"
    )


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_args(parser, args)
    try:
        device = setup_distributed(args)
        if args.part == "part4":
            run_ring(args.module, device)
        else:
            args.module.run(args, device)
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
