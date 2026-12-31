import argparse

import torch
import torch.distributed as dist

from common import ordered_print, rank, rank0_print, world_size


def add_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--collectives-demo",
        type=str,
        default="both",
        choices=["p2p", "collective", "both"],
    )


def demo_p2p(device: torch.device) -> None:
    r = rank()
    w = world_size()
    next_rank = (r + 1) % w
    prev_rank = (r - 1 + w) % w

    send_tensor = torch.tensor([r], device=device, dtype=torch.int64)
    recv_tensor = torch.empty(1, device=device, dtype=torch.int64)

    if r % 2 == 0:
        dist.send(send_tensor, dst=next_rank)
        dist.recv(recv_tensor, src=prev_rank)
    else:
        dist.recv(recv_tensor, src=prev_rank)
        dist.send(send_tensor, dst=next_rank)

    ordered_print(
        f"blocking send/recv: sent {send_tensor.item()} to rank {next_rank}, "
        f"received {recv_tensor.item()} from rank {prev_rank}"
    )
    dist.barrier()

    send_tensor_async = torch.tensor([1000 + r], device=device, dtype=torch.int64)
    recv_tensor_async = torch.empty(1, device=device, dtype=torch.int64)
    send_req = dist.isend(send_tensor_async, dst=next_rank)
    recv_req = dist.irecv(recv_tensor_async, src=prev_rank)
    send_req.wait()
    recv_req.wait()

    ordered_print(
        f"async isend/irecv: sent {send_tensor_async.item()} to rank {next_rank}, "
        f"received {recv_tensor_async.item()} from rank {prev_rank}"
    )


def demo_collectives(device: torch.device) -> None:
    r = rank()
    w = world_size()

    x = torch.tensor([r + 1], device=device, dtype=torch.float32)

    gathered = [torch.empty_like(x) for _ in range(w)]
    dist.all_gather(gathered, x)
    gathered_values = [int(t.item()) for t in gathered]

    y = x.clone()
    dist.all_reduce(y, op=dist.ReduceOp.SUM)

    ordered_print(
        f"local x={x.item():.0f}; all_gather={gathered_values}; all_reduce(sum)={y.item():.0f}"
    )


def print_runtime_notes(args: argparse.Namespace) -> None:
    rank0_print(
        "backend="
        f"{args.backend}: nccl is GPU-fast, gloo is simple CPU fallback. "
        "torchrun starts one process per GPU (or per --nproc-per-node), sets "
        "RANK/WORLD_SIZE/LOCAL_RANK, then every process joins the same process group."
    )


def run(args: argparse.Namespace, device: torch.device) -> None:
    print_runtime_notes(args)
    if args.collectives_demo in ("p2p", "both"):
        demo_p2p(device)
    if args.collectives_demo in ("collective", "both"):
        demo_collectives(device)
