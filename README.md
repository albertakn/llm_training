# LLM Training

This repository contains lecture slides, seminar notebooks, code, and homework assignments for the LLM Training course taught at [Central University](https://cu.ru/).

## Course Program

| Week | Topic | Key topics | Lecture | Seminar | Homework |
| :--: | --- | --- | --- | --- | :--: |
| [01](week01_data_scaling_and_architecture/) | Data, Scaling & Architecture | **Lecture** — Attention, KV caching, RoPE, MoE, data deduplication, Chinchilla scaling laws<br>**Seminar** — Top-k routing, dense vs. sparse models, data mixing laws | [Slides](week01_data_scaling_and_architecture/lecture.pdf) | [MoE routing and data mixing](week01_data_scaling_and_architecture/seminar.ipynb) |  |
| [02](week02_pretraining_and_optimizers/) | Pretraining & Optimizers | **Lecture** — SGD, momentum, AdamW, weight decay, Muon, learning rate schedules, batch size<br>**Seminar** — Newton–Schulz iterations, training loss, singular values of weight updates | [Slides](week02_pretraining_and_optimizers/lecture.pdf) | [Muon vs. AdamW](week02_pretraining_and_optimizers/seminar.ipynb) | [HW1](homeworks/hw_1/START_HERE.md) |
| [03](week03_gpu_precision_and_fast_kernels/) | GPU, Precision & Fast Kernels | **Lecture** — GPU memory hierarchy, tiled GEMM, roofline model, kernel fusion, FlashAttention, FP16/BF16/FP8<br>**Seminar** — CUDA timing, MFU, transfer overlap, PyTorch Profiler, Perfetto | [Slides](week03_gpu_precision_and_fast_kernels/lecture.pdf) | [Profiling PyTorch on GPUs](week03_gpu_precision_and_fast_kernels/seminar.ipynb) |  |
| [04](week04_distributed_training/) | Distributed Training | **Lecture** — Data, tensor, sequence, and pipeline parallelism, ZeRO, FSDP, activation checkpointing<br>**Seminar** — DDP vs. FSDP2, peak memory, step time, direct and ring all-gather | [Slides](week04_distributed_training/lecture.pdf) | [DDP, FSDP2, and all-gather](week04_distributed_training/README.md) | [HW2](homeworks/hw_2/README.md) |
| [05](week05_rl_post_training/) | RL Post-training | **Lecture** — Policy gradients, advantage estimation, PPO, reward modeling, RLHF, DPO, GRPO<br>**Seminar** — Countdown rewards, GRPO from scratch, pass@1 and pass@k | [Slides](week05_rl_post_training/lecture.pdf) | [GRPO for Countdown](week05_rl_post_training/rl_countdown_lesson.ipynb) |  |
| [06](week06_reasoning_and_async_grpo/) | Reasoning & Async GRPO | **Lecture** — RLVR, outcome and process rewards, reward hacking, DAPO, GSPO, on-policy distillation<br>**Seminar** — Sync vs. async GRPO in verl, Ray workers, partial rollouts, policy staleness | [Slides](week06_reasoning_and_async_grpo/lecture.pdf) | [Async GRPO in verl](week06_reasoning_and_async_grpo/seminar.ipynb) |  |
| [07](week07_efficient_inference/) | Efficient Inference | **Lecture** — Prefill and decoding, KV cache, PagedAttention, continuous batching, speculative decoding<br>**Seminar** — SGLang, Radix Cache, CUDA Graphs, time to first token, throughput | [Slides](week07_efficient_inference/lecture.pdf) | [SGLang demo](week07_efficient_inference/demo.ipynb) | [HW3](homeworks/hw_3/README.md) |

## Blitz Seminars

Each student gives one **30-minute presentation** summarizing a research paper. Use the [blitz seminar spreadsheet](https://docs.google.com/spreadsheets/d/1ny16SsGU-vokNuZve_3hDmk87caWprQD-C6kBof87UY/edit?gid=1833505531#gid=1833505531) to sign up and choose a paper from the list. You may present a different paper with prior approval from the graders.

## Grading

The three homework assignments account for **60%** of the final grade (20% each). The blitz seminar presentation accounts for **40%**.

**Final grade** = 0.2 × HW1 + 0.2 × HW2 + 0.2 × HW3 + 0.4 × presentation

## Acknowledgments

In designing the course program, we drew inspiration from [Efficient Deep Learning Systems](https://github.com/mryab/efficient-dl-systems), [The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook), [Machine Learning Engineering Open Book](https://github.com/stas00/ml-engineering), and [LLM Scaling Week](https://llmscaling.yandex.com/en/).

Many technical blog posts also shaped the course. You’ll find links to them in the **Further reading** section of each week’s README.
