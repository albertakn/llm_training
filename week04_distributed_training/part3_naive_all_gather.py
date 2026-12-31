import argparse

import torch
import torch.distributed as dist

from common import ordered_print, rank, world_size


def add_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--naive-impl", type=str, default="solution", choices=["solution", "student"])


def naive_all_gather_solution(x: torch.Tensor) -> list[torch.Tensor]:
    r = rank()
    w = world_size()

    outputs = [torch.empty_like(x) for _ in range(w)]
    outputs[r].copy_(x)

    for src in range(w):
        if r == src:
            for dst in range(w):
                if dst != src:
                    dist.send(x, dst=dst)
        else:
            dist.recv(outputs[src], src=src)
        # dist.barrier()

    return outputs


def naive_all_gather_student(x: torch.Tensor) -> list[torch.Tensor]:
    """
    Student TODO:
    1) Create outputs with one tensor per rank.
    2) Store local x into outputs[rank].
    3) For each src in [0..world_size-1]:
       - if rank == src: send x to all other ranks
       - else: recv from src into outputs[src]
    4) Add a barrier after each src round.
    """
    _ = x
    raise NotImplementedError("Students should implement naive_all_gather_student().")


def run(args: argparse.Namespace, device: torch.device) -> None:
    r = rank()
    x = torch.arange(4, device=device, dtype=torch.int64) + 10 * r
    builtin_outputs = [torch.empty_like(x) for _ in range(world_size())]
    dist.all_gather(builtin_outputs, x)

    if args.naive_impl == "solution":
        custom_outputs = naive_all_gather_solution(x)
    else:
        custom_outputs = naive_all_gather_student(x)

    builtin_cat = torch.cat(builtin_outputs)
    custom_cat = torch.cat(custom_outputs)
    ok = torch.equal(builtin_cat, custom_cat)

    ordered_print(
        f"local x={x.tolist()} | builtin={builtin_cat.tolist()} | "
        f"naive={custom_cat.tolist()} | match={ok}"
    )
