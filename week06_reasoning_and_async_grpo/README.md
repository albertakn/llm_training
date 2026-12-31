# Week 06 · Reasoning & Async GRPO

- [Lecture](lecture.pdf) — reinforcement learning with verifiable rewards (RLVR) for reasoning tasks.
- [Seminar](seminar.ipynb) — use Ray and verl to compare synchronous and asynchronous GRPO and examine partial rollouts.
- [Training script](run_grpo.py), [configuration](configs/grpo.yaml), and [experiment logs](artifacts/).

## Setup

From this directory, use [uv](https://docs.astral.sh/uv/getting-started/installation/) to install the dependencies and start Jupyter.

```bash
uv sync --frozen --python 3.12
uv run --no-sync jupyter lab seminar.ipynb
```

By default, the notebook loads results from three runs — [sync](artifacts/sync/), [colocate_async](artifacts/colocate_async/), and [separate_async](artifacts/separate_async/).

The Ray examples require one GPU. To rerun GRPO, use four GPUs and set `RERUN_GRPO = True`.

## Further reading

- [Reinforcement Learning from Verifiable Rewards](https://rlvrbook.com/)
- [Deep (Learning) Focus · Cameron R. Wolfe](https://cameronrwolfe.substack.com/archive?sort=new)
- [Blog and Notes · Sebastian Raschka](https://sebastianraschka.com/blog/)

[Back to the course program](../README.md#course-program)
