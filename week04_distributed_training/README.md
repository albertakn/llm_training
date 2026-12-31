# Week 04 · Distributed Training

- [Lecture](lecture.pdf) — strategies for distributing LLM training across GPUs.
- [Seminar](run_seminar.py) — compare DDP and FSDP2, explore collective communication, and implement all-gather in two ways.
- [HW2. Tensor and Sequence Parallelism](../homeworks/hw_2/README.md) and [report template](../homeworks/hw_2/report.md).
- [SSH access and job submission with Slurm](../homeworks/hw_2/ssh-slurm.pdf).

## Setup

Run these commands from this directory. The example uses PyTorch for CUDA 12.8. For the CPU exercises, replace `cu128` with `cpu`.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt --index https://download.pytorch.org/whl/cu128
```

### DDP and FSDP2

Run the [training benchmark](part1_fsdp.py) on a node with two GPUs that support BF16. The output labels DDP as `ddp` and FSDP2 as `zero3`. Compare peak memory use and the time for ten training steps. The script takes the maximum across the two GPUs and averages the results over two runs.

```bash
torchrun --standalone --nproc-per-node=2 run_seminar.py part1 \
  --compare-regimes --hidden-size 512 --layers 4 --memory-snapshot-dir memory_snapshots
```

Open the snapshots from `memory_snapshots/` in [PyTorch Memory Viz](https://pytorch.org/memory_viz). Repeat the benchmark with twice the `--hidden-size` and compare the results.

### Collective communication

Each command starts two CPU processes. To run on two GPUs, replace `gloo` with `nccl`.

```bash
torchrun --standalone --nproc-per-node=2 run_seminar.py part2 --backend gloo
torchrun --standalone --nproc-per-node=2 run_seminar.py part3 --backend gloo
torchrun --standalone --nproc-per-node=2 run_seminar.py part4 --backend gloo
```

- [Part 2](part2_collectives.py) shows which tensors each process receives after `send/recv`, `all_gather`, and `all_reduce`.
- [Part 3](part3_naive_all_gather.py) and [Part 4](part4_ring_all_gather.py) compare direct and ring implementations of all-gather with `torch.distributed.all_gather`. Both processes print `match=True` if the results agree.

Repeat the last command with `--nproc-per-node=4`. Count the transfers each process needs to collect all four chunks.

## Further reading

- [The Ultra-Scale Playbook: Training LLMs on GPU Clusters](https://nanotron-ultrascale-playbook.static.hf.space/index.html)
- [Inside TPU and GPU Clusters: The Anatomy of Collective Communication](https://www.aleksagordic.com/blog/collective-operations)
- [PyTorch Distributed Overview](https://docs.pytorch.org/tutorials/beginner/dist_overview.html)

[Back to the course program](../README.md#course-program)
