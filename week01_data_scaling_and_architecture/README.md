# Week 01 · Data, Scaling & Architecture

- [Lecture](lecture.pdf) — transformer architectures, pretraining data, and scaling laws.
- [Seminar](seminar.ipynb) — route tokens to experts in a mixture-of-experts model and vary the proportions of data sources during training.
- [MoE implementation](moe_utils.py) and [data mixing experiments](mixing_lab.py).

## Setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run the following commands from this directory.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
jupyter lab seminar.ipynb
```

## Further reading

- [A Comparison of LLM Architectures](https://habr.com/ru/articles/958880/)
- [Inside the Transformer: The Life of a Token](https://www.aleksagordic.com/blog/transformer)
- [Positional Encoding Methods for Transformers](https://habr.com/ru/articles/780116/)
- [A Visual Guide to Mixture of Experts (MoE)](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-mixture-of-experts)
- [Collecting Data for LLM Pretraining · T-Bank](https://www.youtube.com/watch?v=J1BAXMGNREE)
- [The LLM Stack: From Silicon to Agents](https://prakashkagitha.github.io/llm-stack-book/index.html)

[Back to the course program](../README.md#course-program)
