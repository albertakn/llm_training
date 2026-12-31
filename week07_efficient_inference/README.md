# Week 07 · Efficient Inference

- [Lecture](lecture.pdf) — techniques for accelerating LLM inference.
- [SGLang demo](demo.ipynb) — start a server, batch requests, and measure throughput.
- [Extended notebook](extended.ipynb) — measure time to first token, test Radix Cache and speculative decoding, and compare tensor parallelism with two model replicas.
- [HW3. Asynchronous GRPO in verl](../homeworks/hw_3/README.md).

## Setup

Run these commands from this directory on a Linux machine with a GPU.

```bash
uv sync --frozen --python 3.10
source .venv/bin/activate
python -m ipykernel install --user --name sglang-showcase --display-name "SGLang"
```

Open either notebook in Jupyter and select the **SGLang** kernel. The environment uses CUDA 12.9. Most experiments require one GPU. Comparing tensor parallelism with two replicas requires two GPUs.

### Demo

In a separate terminal, start the server from the same directory. Once it is ready, run the request cells in the notebook.

```bash
.venv/bin/python -m sglang.launch_server \
  --host 127.0.0.1 --port 30000 --model-path Qwen/Qwen2.5-7B-Instruct
```

Before each new benchmark, stop the server with `Ctrl+C` and restart it with the settings from the next section of the notebook. The EAGLE example requires a compatible draft model. The extended notebook also shows how to use a standard Qwen model for drafting.

### Extended notebook

Stop the demo server to free GPU memory. The notebook starts its own server on port `30080` and changes the settings between experiments. To use local model files, set `SGLANG_DEMO_MODEL` and `SGLANG_DEMO_DRAFT_MODEL` in the kernel environment.

This seminar builds on [sglang-showcase](https://github.com/perkyfever/sglang-showcase).

## Further reading

- [Continuous batching from first principles](https://huggingface.co/blog/continuous_batching)
- [Inside vLLM: Anatomy of a High-Throughput LLM Inference System](https://www.aleksagordic.com/blog/vllm)
- [sgl-project/SpecForge](https://github.com/sgl-project/SpecForge)

[Back to the course program](../README.md#course-program)
