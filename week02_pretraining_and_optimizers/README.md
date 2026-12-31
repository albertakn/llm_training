# Week 02 · Pretraining & Optimizers

- [Lecture](lecture.pdf) — optimization algorithms from gradient descent to Muon.
- [Seminar](seminar.ipynb) — implement Muon and compare it with AdamW using the same initial weights and training batches.
- [Model](sem2_model.py) and [implementation checks](sem2_checks.py).
- [HW1. Kestrel](../homeworks/hw_1/START_HERE.md) and [technical report template](../homeworks/hw_1/TECH_REPORT.md).

## Setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run the following commands from this directory.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
jupyter lab seminar.ipynb
```

## Further reading

- [Muon: An optimizer for hidden layers in neural networks](https://kellerjordan.github.io/posts/muon/)
- [Matrix Differentiation](http://www.machinelearning.ru/wiki/images/0/07/MOMO18_Extra2.pdf)
- [Benchmarking Optimizers for Large Language Model Pretraining](https://arxiv.org/pdf/2509.01440)
- [Modern LLM Notebook](https://walkinglabs.github.io/modern-llm-notebook/?lang=en)

[Back to the course program](../README.md#course-program)
