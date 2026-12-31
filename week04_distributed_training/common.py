import argparse
import os
from datetime import datetime

import torch
import torch.distributed as dist


def add_distributed_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--backend", type=str, default="nccl")
    parser.add_argument("--seed", type=int, default=1234)


def setup_distributed(args: argparse.Namespace) -> torch.device:
    local_rank = int(os.environ.get("LOCAL_RANK"))

    if args.backend == "nccl":
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        dist.init_process_group(backend=args.backend, device_id=local_rank)
    else:
        device = torch.device("cpu")
        dist.init_process_group(backend=args.backend)

    torch.manual_seed(args.seed + dist.get_rank())
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed + dist.get_rank())
    return device


def cleanup_distributed() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


def rank() -> int:
    return dist.get_rank()


def world_size() -> int:
    return dist.get_world_size()


def _print_with_rank(msg: str, rank_value: int) -> None:
    timestamp = datetime.now().strftime("%H:%M:%S")
    print(f"[{timestamp}][rank {rank_value}] {msg}", flush=True)


def ordered_print(msg: str) -> None:
    _print_with_rank(msg, rank())


def rank0_print(msg: str) -> None:
    if rank() == 0:
        _print_with_rank(msg, 0)


def bytes_to_gib(num_bytes: int) -> float:
    return num_bytes / (1024 ** 3)
