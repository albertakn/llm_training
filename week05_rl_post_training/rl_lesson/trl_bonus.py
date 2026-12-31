"""Бонус: та же задача через GRPOTrainer из TRL — подготовка данных и конфига, запуск, логи."""
import inspect
import json
import random
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import torch

from . import models
from .utils import ROOT, lib_version


def installed():
    return lib_version("trl") is not None


def export_reward(reward_fn, answer_re, cfg, path="countdown_reward.py"):
    """Код функции награды из ноутбука -> модуль, который импортирует скрипт TRL (та же самая награда)."""
    src = "\n\n".join([
        '"""Функция награды Countdown (выгружена из rl_countdown_lesson.ipynb)."""',
        "import re\nfrom collections import Counter\n\n"
        "from rl_lesson.expression import ExprError, evaluate, numbers_in, parse_expression",
        f"class _Cfg:\n    reward_correct = {cfg.reward_correct}\n    reward_format = {cfg.reward_format}\n\n\ncfg = _Cfg()",
        f"ANSWER_RE = re.compile({answer_re.pattern!r}, re.DOTALL)",
        inspect.getsource(reward_fn),
    ])
    Path(path).write_text(src + "\n")


def prepare(cfg, reward_fn, answer_re, make_messages, train_pools):
    """Награда, данные (только задачи из 3 чисел: curriculum в TRL нет) и параметры в trl_runs/<run_name>/.

    Параметры подобраны так, чтобы шаг TRL видел столько же ответов, сколько наш шаг.
    Возвращает команду запуска.
    """
    export_reward(reward_fn, answer_re, cfg)
    trl_dir = ROOT / "trl_runs" / cfg.run_name
    trl_dir.mkdir(parents=True, exist_ok=True)
    n_gpus = torch.cuda.device_count()
    n_proc = max(1, n_gpus)
    per_device = max(1, cfg.prompts_per_step * cfg.group_size // (n_proc * 2 * cfg.num_minibatches))
    grad_acc = max(1, cfg.prompts_per_step * cfg.group_size // (n_proc * per_device * cfg.num_minibatches))
    steps = min(cfg.live_steps if cfg.mode != "full" else cfg.train_steps, cfg.trl_compare_steps) * cfg.num_minibatches

    rows = [{"prompt": make_messages(p), "numbers": list(p.numbers), "target": p.target}
            for lvl in cfg.curriculum_start for p in train_pools[lvl]]
    random.Random(cfg.seed).shuffle(rows)
    with open(trl_dir / "train.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    trl_config = dict(
        model_name=cfg.model_name, output_dir=str(trl_dir), data=str(trl_dir / "train.jsonl"), seed=cfg.seed,
        num_generations=cfg.group_size, per_device_train_batch_size=per_device, gradient_accumulation_steps=grad_acc,
        steps_per_generation=grad_acc * cfg.num_minibatches, max_steps=steps,
        learning_rate=cfg.lr, warmup_steps=cfg.warmup_steps * cfg.num_minibatches, max_grad_norm=cfg.grad_clip,
        epsilon=cfg.clip_eps, epsilon_high=cfg.clip_eps_high, beta=cfg.beta, loss_type=cfg.loss_agg,
        scale_rewards="group" if cfg.scale_adv_by_std else "none",
        max_completion_length=cfg.max_new_tokens, temperature=cfg.temperature, top_p=cfg.top_p,
        bf16=torch.cuda.is_available(),
    )
    config_path = trl_dir / "trl_config.json"
    json.dump(trl_config, open(config_path, "w"), indent=1)
    if n_gpus <= 1:
        return f"{sys.executable} train_trl.py {config_path}"
    # процессы обмениваются градиентами через NCCL, а он копирует GPU→GPU напрямую: на серверах,
    # где это портит данные (см. models.P2P_BAD), отключаем прямое копирование
    nccl = "NCCL_P2P_DISABLE=1 " if models.P2P_BAD else ""
    return f"{nccl}accelerate launch --num_processes {n_proc} train_trl.py {config_path}"


def run(cmd):
    proc = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    print(proc.stdout[-3000:])
    if proc.returncode != 0:
        print("Ошибка запуска TRL:\n", proc.stderr[-5000:])
    return proc.returncode


def merge_log_by_step(log):
    """TRL пишет метрики одного шага в несколько записей — склеиваем их."""
    merged = defaultdict(dict)
    for r in log:
        if "step" in r:
            merged[r["step"]].update(r)
    return [merged[s] for s in sorted(merged) if "reward" in merged[s]]


def load_log(cfg):
    """Лог TRL этого режима; на уроке — готовый лог запуска full, если он есть."""
    path = ROOT / "trl_runs" / cfg.run_name / "log_history.json"
    if not path.exists() and cfg.mode == "lesson":
        path = ROOT / "trl_runs" / cfg.lesson_checkpoint_run / "log_history.json"
    return merge_log_by_step(json.load(open(path))) if path.exists() else []
