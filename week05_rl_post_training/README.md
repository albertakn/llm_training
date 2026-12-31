# Week 05 · RL Post-training

- [Lecture](lecture.pdf) — policy gradients, RLHF, DPO, and GRPO.
- [Seminar](rl_countdown_lesson.ipynb) — train a language model to solve Countdown arithmetic puzzles with GRPO.
- [Game rules and reward function](rl_lesson/countdown.py) and [tests](tests/test_rl_lesson.py).

## Setup

Run the [setup script](setup_env.sh) from this directory. It creates a virtual environment, installs the dependencies, and downloads Qwen3-0.6B.

```bash
bash setup_env.sh
.venv/bin/jupyter lab rl_countdown_lesson.ipynb
```

The default setting, `MODE = "lesson"`, runs 30 training steps. The notebook includes plots from a 300-step run. To reproduce them, set `MODE = "full"`. The repository does not include the trained checkpoint.

## Further reading

- [Generative Reward Modeling (a.k.a. LLM-as-a-judge)](https://rlhfbook.com/c/05-reward-models#generative-reward-modeling-a.k.a.-llm-as-a-judge)
- [Let’s Verify Step by Step](https://cdn.openai.com/improving-mathematical-reasoning-with-process-supervision/Lets_Verify_Step_by_Step.pdf)
- [Reinforcement Learning Textbook · Sergey Ivanov](https://arxiv.org/abs/2201.09746)

[Back to the course program](../README.md#course-program)
