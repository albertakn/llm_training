# Week 03 · GPU, Precision & Fast Kernels

- [Lecture](lecture.pdf) — numerical precision and GPU kernel optimization.
- [Seminar](seminar.ipynb) — measure step time and model FLOPs utilization (MFU), then profile asynchronous CUDA operations and host-to-device transfers in PyTorch.
- [Traces, memory snapshots, and benchmark results](artifacts/20261113T081305_991222Z/).

## Setup

Running the experiments requires a CUDA-capable GPU. Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run the following commands from this directory.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
jupyter lab seminar.ipynb
```

### Inspecting the recorded runs

Open the [serial](artifacts/20261113T081305_991222Z/pipeline_serial.json) and [overlapped](artifacts/20261113T081305_991222Z/pipeline_overlap.json) traces in [Perfetto](https://ui.perfetto.dev/). Compare when the next batch starts moving to the GPU relative to the current training step.

Use [PyTorch Memory Viz](https://pytorch.org/memory_viz) to inspect the [training memory snapshot](artifacts/20261113T081305_991222Z/memory_training.pickle).

## Further reading

- [Modal GPU Glossary](https://modal.com/gpu-glossary)
- [Inside NVIDIA GPUs: Anatomy of high performance matmul kernels](https://www.aleksagordic.com/blog/matmul)
- [Making Deep Learning go Brrrr From First Principles](https://horace.io/brrr_intro.html)
- [ELI5: FlashAttention](https://gordicaleksa.medium.com/eli5-flash-attention-5c44017022ad)
- [PyTorch · Automatic Mixed Precision examples](https://docs.pytorch.org/docs/2.15/notes/amp_examples.html)
- [GPU MODE · YouTube](https://www.youtube.com/@GPUMODE)
- [Umar Jamil · YouTube](https://www.youtube.com/@umarjamilai/videos)

[Back to the course program](../README.md#course-program)
