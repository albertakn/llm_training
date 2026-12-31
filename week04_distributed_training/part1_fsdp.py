import argparse
import gc
import os
import time
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.nn.parallel import DistributedDataParallel as DDP

from common import (
    bytes_to_gib,
    rank,
    rank0_print,
    world_size,
)


@dataclass
class ToyLMConfig:
    vocab_size: int = 16384
    hidden_size: int = 4096
    n_layers: int = 16
    max_seq_len: int = 512


@dataclass
class RegimeStats:
    regime: str
    final_loss: float
    peak_mem_gib: float
    duration_s: float


class ToyBlock(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.ln = nn.LayerNorm(hidden_size)
        self.fc1 = nn.Linear(hidden_size, 4 * hidden_size)
        self.fc2 = nn.Linear(4 * hidden_size, hidden_size)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.ln(x)
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        return residual + x


class ToyLM(nn.Module):
    def __init__(self, cfg: ToyLMConfig):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.pos_emb = nn.Parameter(torch.zeros(1, cfg.max_seq_len, cfg.hidden_size))
        self.layers = nn.ModuleList([ToyBlock(cfg.hidden_size) for _ in range(cfg.n_layers)])
        self.norm = nn.LayerNorm(cfg.hidden_size)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.pos_emb, mean=0.0, std=0.01)
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        _, seq_len = input_ids.shape
        x = self.tok_emb(input_ids) + self.pos_emb[:, :seq_len]
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)
        return self.lm_head(x)


def add_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--warmup-steps", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--vocab-size", type=int, default=16384)
    parser.add_argument("--hidden-size", type=int, default=4096)
    parser.add_argument("--layers", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--memory-snapshot-dir", type=str, default="")
    parser.add_argument(
        "--regime",
        type=str,
        default="zero3",
        choices=["ddp", "zero3"],
    )
    parser.add_argument("--compare-regimes", action="store_true")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def dist_mean_scalar(x: torch.Tensor) -> float:
    y = x.detach().float().clone()
    dist.all_reduce(y, op=dist.ReduceOp.SUM)
    y /= world_size()
    return y.item()


def dist_max_float(x: float, device: torch.device) -> float:
    t = torch.tensor([x], device=device, dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return t.item()


def start_memory_snapshot(args: argparse.Namespace, regime: str) -> str:
    if not args.memory_snapshot_dir:
        return ""

    out_dir = os.path.join(args.memory_snapshot_dir, regime)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"rank{rank()}.pickle")

    torch.cuda.memory._record_memory_history(clear_history=True)
    return path


def stop_memory_snapshot(path: str) -> None:
    if not path:
        return
    torch.cuda.memory._dump_snapshot(path)


def build_model(args: argparse.Namespace, cfg: ToyLMConfig, device: torch.device, mesh):
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    model = ToyLM(cfg)

    if args.regime == "ddp":
        model = model.to(device)
        model = DDP(model, device_ids=[device.index], gradient_as_bucket_view=True)
        return model

    mp_policy = MixedPrecisionPolicy(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.float32,
    )

    for layer in model.layers:
        fully_shard(
            layer,
            mesh=mesh,
            mp_policy=mp_policy,
            reshard_after_forward=True,
        )

    fully_shard(
        model,
        mesh=mesh,
        mp_policy=mp_policy,
        reshard_after_forward=True,
    )
    return model


def train_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    input_ids: torch.Tensor,
    vocab_size: int,
    use_autocast: bool,
) -> torch.Tensor:
    optimizer.zero_grad(set_to_none=True)

    if use_autocast:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(input_ids)[:, :-1, :]
    else:
        logits = model(input_ids)[:, :-1, :]

    targets = input_ids[:, 1:]
    loss = F.cross_entropy(
        logits.reshape(-1, vocab_size).float(),
        targets.reshape(-1),
    )
    loss.backward()
    optimizer.step()
    return loss


def run_one_regime(
    args: argparse.Namespace,
    cfg: ToyLMConfig,
    device: torch.device,
    mesh,
    regime: str,
) -> RegimeStats:
    dist.barrier()

    run_args = argparse.Namespace(**vars(args))
    run_args.regime = regime

    model = build_model(run_args, cfg, device, mesh)
    optimizer = torch.optim.AdamW(model.parameters(), lr=run_args.lr, foreach=False)

    data_gen = torch.Generator(device="cpu")
    data_gen.manual_seed(args.seed + 10_000 + rank())

    use_autocast = (regime == "ddp")
    model.train()

    for _ in range(run_args.warmup_steps):
        input_ids = torch.randint(
            low=0,
            high=run_args.vocab_size,
            size=(run_args.batch_size, run_args.seq_len),
            dtype=torch.int64,
            generator=data_gen,
        ).to(device, non_blocking=True)
        _ = train_step(model, optimizer, input_ids, run_args.vocab_size, use_autocast)

    duration_list = []
    peak_mem_list = []
    final_loss = 0.0

    snapshot_path = start_memory_snapshot(run_args, regime)

    for rep in range(run_args.repeat):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        dist.barrier()

        start = time.perf_counter()

        for _ in range(run_args.steps):
            input_ids = torch.randint(
                low=0,
                high=run_args.vocab_size,
                size=(run_args.batch_size, run_args.seq_len),
                dtype=torch.int64,
                generator=data_gen,
            ).to(device, non_blocking=True)
            loss = train_step(model, optimizer, input_ids, run_args.vocab_size, use_autocast)
            final_loss = dist_mean_scalar(loss)

        torch.cuda.synchronize(device)
        duration_s = time.perf_counter() - start
        peak_mem_gib = bytes_to_gib(torch.cuda.max_memory_allocated(device))

        duration_s = dist_max_float(duration_s, device)
        peak_mem_gib = dist_max_float(peak_mem_gib, device)

        duration_list.append(duration_s)
        peak_mem_list.append(peak_mem_gib)

        if rank() == 0:
            rank0_print(
                f"{regime}: rep={rep} loss={final_loss:.4f} "
                f"peak_mem={peak_mem_gib:.2f} GiB duration={duration_s:.2f}s"
            )

    torch.cuda.synchronize(device)
    stop_memory_snapshot(snapshot_path)

    del model
    del optimizer
    gc.collect()
    torch.cuda.empty_cache()

    dist.barrier()
    return RegimeStats(
        regime=regime,
        final_loss=final_loss,
        peak_mem_gib=sum(peak_mem_list) / len(peak_mem_list),
        duration_s=sum(duration_list) / len(duration_list),
    )


def run(args: argparse.Namespace, device: torch.device) -> None:
    mesh = init_device_mesh("cuda", (world_size(),))
    cfg = ToyLMConfig(
        vocab_size=args.vocab_size,
        hidden_size=args.hidden_size,
        n_layers=args.layers,
        max_seq_len=args.seq_len,
    )

    if rank() == 0:
        ref_model = ToyLM(cfg)
        rank0_print(f"full params = {count_parameters(ref_model):,}")
        del ref_model

    regimes = ["ddp", "zero3"] if args.compare_regimes else [args.regime]
    results = [run_one_regime(args, cfg, device, mesh, regime) for regime in regimes]

    if rank() == 0:
        print()
        rank0_print("summary")
        rank0_print("regime      final_loss    peak_mem_gib    duration_s")
        for r in results:
            rank0_print(
                f"{r.regime:<10}{r.final_loss:>12.4f}{r.peak_mem_gib:>16.2f}{r.duration_s:>14.2f}"
            )
        if args.memory_snapshot_dir:
            rank0_print(f"memory snapshots written to {args.memory_snapshot_dir}")

# N 4*N + 2*N + 2*N + 4*N + 4*N = 35 B
