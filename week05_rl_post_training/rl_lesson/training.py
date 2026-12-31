"""Сэмплер задач с curriculum, чекпоинты, начало и продолжение запуска, загрузка обученной модели."""
import json
import random
import shutil
from dataclasses import asdict

import numpy as np
import torch

from . import models
from .utils import RUNS_DIR, read_jsonl, write_jsonl


class ProblemSampler:
    """Задачи для шага обучения. Curriculum: сначала уровни curriculum_start (3 числа),
    а когда сглаженная точность на них превысит curriculum_threshold, подмешиваем остальные уровни
    с долей hard_fraction."""

    def __init__(self, pools, c, seed):
        self.pools, self.c = pools, c
        self.base_levels = [l for l in c.curriculum_start if l in pools]
        self.extra_levels = [l for l in pools if l not in self.base_levels]
        self.rng = random.Random(seed)
        self.stage, self.acc_ema = 0, None

    def sample(self, n):
        out = []
        for _ in range(n):
            if self.stage == 1 and self.extra_levels and self.rng.random() < self.c.hard_fraction:
                lvl = self.rng.choice(self.extra_levels)
            else:
                lvl = self.rng.choice(self.base_levels)
            out.append(self.rng.choice(self.pools[lvl]))
        return out

    def update(self, metrics):
        accs = [metrics["acc_by_level"][l] for l in self.base_levels if l in metrics.get("acc_by_level", {})]
        if not accs:
            return
        a = float(np.mean(accs))
        self.acc_ema = a if self.acc_ema is None else 0.9 * self.acc_ema + 0.1 * a
        if self.stage == 0 and self.acc_ema > self.c.curriculum_threshold:
            self.stage = 1
            print(f"Шаг {metrics['step']}: точность на 3-числовых задачах {self.acc_ema:.0%} — подмешиваем {self.extra_levels}")

    def state_dict(self):
        return dict(stage=self.stage, acc_ema=self.acc_ema, rng=self.rng.getstate())

    def load_state_dict(self, d):
        self.stage, self.acc_ema = d["stage"], d["acc_ema"]
        self.rng.setstate(d["rng"])


def _sync_copies(policy, gen_models):
    for m in gen_models:
        if m is not policy:
            models.copy_weights(policy, m)


def save_checkpoint(state, sampler, run_dir):
    """Веса, состояние оптимизатора, сэмплера и генераторов случайных чисел. Пишем во временную папку,
    потом переименовываем, чтобы прерванное сохранение не испортило прошлый чекпоинт."""
    tmp, final = run_dir / "checkpoint.tmp", run_dir / "checkpoint"
    shutil.rmtree(tmp, ignore_errors=True)
    state.policy.save_pretrained(tmp, safe_serialization=True)
    models.TOKENIZER.save_pretrained(tmp)
    torch.save(dict(optimizer=state.optimizer.state_dict(), step=state.step, sampler=sampler.state_dict(),
                    torch_rng=torch.get_rng_state(), py_rng=random.getstate()), tmp / "trainer_state.pt")
    shutil.rmtree(final, ignore_errors=True)
    tmp.rename(final)


def load_checkpoint(state, sampler, run_dir):
    ck = run_dir / "checkpoint"
    if not (ck / "trainer_state.pt").exists():
        return False
    models.load_policy_weights(state.policy, ck)
    ts = torch.load(ck / "trainer_state.pt", weights_only=False)
    state.optimizer.load_state_dict(ts["optimizer"])
    state.step = ts["step"]
    sampler.load_state_dict(ts["sampler"])
    torch.set_rng_state(ts["torch_rng"])
    random.setstate(ts["py_rng"])
    _sync_copies(state.policy, state.gen_models)
    return True


def start_run(state, sampler, c, run_dir, fresh):
    """Папка запуска: с нуля (fresh) или продолжение с последнего чекпоинта. Возвращает логи до чекпоинта."""
    if fresh:
        shutil.rmtree(run_dir, ignore_errors=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    if load_checkpoint(state, sampler, run_dir):
        print(f"Продолжаем с шага {state.step} (чекпоинт в {run_dir})")
    history = [h for h in read_jsonl(run_dir / "metrics.jsonl") if h["step"] < state.step]
    evals = [e for e in read_jsonl(run_dir / "eval.jsonl") if e["step"] <= state.step]
    write_jsonl(run_dir / "metrics.jsonl", history)        # отбрасываем «хвост» после чекпоинта
    write_jsonl(run_dir / "eval.jsonl", evals)
    with open(run_dir / "config.json", "w") as f:
        json.dump(asdict(c), f, ensure_ascii=False, indent=1, default=str)
    return history, evals


def load_trained(cfg, policy, gen_models, live_run_dir):
    """Обученная модель для анализа: в lesson — чекпоинт запуска full, иначе — только что обученная.

    Возвращает (папка запуска, история метрик, оценки, метка для ключей кеша).
    """
    run = RUNS_DIR / (cfg.lesson_checkpoint_run if cfg.mode == "lesson" else cfg.run_name)
    ck = run / "checkpoint"
    if not (ck / "trainer_state.pt").exists():
        print(f"Чекпоинт {ck} не найден. Заранее запустите ноутбук в режиме full. "
              "Пока анализируем модель после живого обучения.")
        run, ck = live_run_dir, live_run_dir / "checkpoint"
    models.load_policy_weights(policy, ck)
    _sync_copies(policy, gen_models)
    history, evals = read_jsonl(run / "metrics.jsonl"), read_jsonl(run / "eval.jsonl")
    tag = f"{run.name}_s{len(history)}_{int((ck / 'trainer_state.pt').stat().st_mtime)}"
    return run, history, evals, tag
