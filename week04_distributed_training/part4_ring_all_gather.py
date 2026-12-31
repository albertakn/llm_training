import argparse

import torch
import torch.distributed as dist

from common import ordered_print, rank, rank0_print, world_size


def add_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--ring-impl", type=str, default="solution", choices=["solution", "student"])


def explain_ring_all_gather() -> None:
    rank0_print(
        "Ring all-gather idea: each rank keeps a list of chunks. In round k, "
        "rank r sends one known chunk to (r+1)%W and receives one new chunk from "
        "(r-1+W)%W. After W-1 rounds every rank has all chunks."
    )


def ring_all_gather_solution(x: torch.Tensor) -> list[torch.Tensor]:
    r = rank()
    w = world_size()
    next_rank = (r + 1) % w
    prev_rank = (r - 1 + w) % w

    outputs = [torch.empty_like(x) for _ in range(w)]
    outputs[r].copy_(x)

    for step in range(w - 1):
        send_chunk_idx = (r - step + w) % w
        recv_chunk_idx = (r - step - 1 + w) % w
        send_req = dist.isend(outputs[send_chunk_idx].contiguous(), dst=next_rank)
        recv_req = dist.irecv(outputs[recv_chunk_idx], src=prev_rank)
        send_req.wait()
        recv_req.wait()
        dist.barrier()
    return outputs
