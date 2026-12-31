"""Конфиг урока: все гиперпараметры в одном dataclass и пресеты режимов."""
import copy
import os
from dataclasses import dataclass, field, fields, replace

import torch
from packaging.version import Version

from . import utils

LEVELS = {
    "easy":   dict(n=3, lo=1, hi=10, max_target=50,  title="3 числа, 1–10"),
    "medium": dict(n=3, lo=1, hi=30, max_target=100, title="3 числа, 1–30"),
    "hard":   dict(n=4, lo=1, hi=30, max_target=100, title="4 числа, 1–30"),
}


@dataclass
class Config:
    mode: str = "lesson"
    recompute: bool = False
    seed: int = 42

    # Модель и железо
    # У меня было несколько гпу, поэтому я использовал их все. При отсутствии выбирайте те, что доступны
    model_name: str = "Qwen/Qwen3-0.6B"
    policy_device: str = "cuda:0"
    rollout_devices: tuple = ("cuda:1",)  # две реплики в потоках генерировали медленнее одной (×0.58)
    ref_device: str = "cuda:3"

    # Задачи
    levels: dict = field(default_factory=lambda: copy.deepcopy(LEVELS))
    eval_per_level: int = 200
    train_pool_per_level: int = 5000

    # Награда
    reward_correct: float = 1.0
    reward_format: float = 0.01        # маленький бонус за формат: иначе первые шаги учат формат, а не решение

    # Генерация
    max_new_tokens: int = 320
    temperature: float = 1.0
    top_p: float = 1.0
    gen_batch_size: int = 128

    # Оценка базовой модели (этап 4) и итоговая (этап 10)
    baseline_per_level: int = 200
    eval_k: int = 8                    # для pass@k

    # Монте-Карло для V и Q (этап 6)
    mc_samples: int = 32
    mc_stride: int = 4
    mc_topk: int = 5

    # GRPO
    prompts_per_step: int = 32
    group_size: int = 8
    lr: float = 1e-6
    warmup_steps: int = 10
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    clip_eps: float = 0.2              # нижняя граница клипа: ρ ≥ 1 − clip_eps
    clip_eps_high: float = 0.28        # верхняя граница шире (clip-higher из DAPO): энтропия падает медленнее
    beta: float = 0.0                  # коэффициент KL-штрафа (0 => KL только как метрика)
    num_minibatches: int = 2
    micro_batch_size: int = 16
    loss_agg: str = "grpo"             # "grpo" | "dapo" | "dr_grpo"
    scale_adv_by_std: bool = False     # делить Â на std группы (исходный GRPO) или нет (Dr. GRPO)
    adv_eps: float = 1e-4
    filter_zero_adv: bool = True
    dynamic_sampling: bool = True      # добирать задачи, пока не наберётся prompts_per_step полезных групп (DAPO)
    max_gen_factor: int = 4            # но генерировать не больше max_gen_factor × prompts_per_step задач за шаг
    curriculum_start: tuple = ("easy", "medium")
    curriculum_threshold: float = 0.35     # точность на обучении (температура 1) выходит на плато ~40–45%
    hard_fraction: float = 0.3

    # Цикл обучения
    train_steps: int = 300             # для режима full
    live_steps: int = 30               # для демонстрации в lesson
    eval_every: int = 20
    eval_subset_per_level: int = 200   # 200 задач на уровень: погрешность точности около ±3.5 п.п.
    save_every: int = 20
    run_name: str = "full"
    lesson_checkpoint_run: str = "full"  # откуда брать готовый чекпоинт на уроке
    trl_compare_steps: int = 100       # сколько наших шагов повторить в TRL для сравнения (этап 11)

    def show(self):
        sections = {"mode": "Режим", "model_name": "Модель и железо", "levels": "Задачи",
                    "reward_correct": "Награда", "max_new_tokens": "Генерация",
                    "baseline_per_level": "Оценка модели", "mc_samples": "Монте-Карло (этап 6)",
                    "prompts_per_step": "GRPO",
                    "train_steps": "Цикл обучения"}
        for f in fields(self):
            if f.name in sections:
                print(f"\n── {sections[f.name]} " + "─" * (40 - len(sections[f.name])))
            v = getattr(self, f.name)
            if f.name == "levels":
                v = "; ".join(f"{k}: {s['title']}" for k, s in v.items())
            print(f"  {f.name:<24} = {v}")


MODE_PRESETS = {
    "rehearsal": dict(
        eval_per_level=200, train_pool_per_level=2000,
        max_new_tokens=256, baseline_per_level=24, eval_k=4,
        mc_samples=8, mc_stride=12, mc_topk=3,
        prompts_per_step=8, group_size=4, micro_batch_size=16, warmup_steps=2,
        train_steps=6, live_steps=6, eval_every=3, eval_subset_per_level=16, save_every=3,
        run_name="rehearsal", lesson_checkpoint_run="rehearsal",
    ),
    "lesson": dict(
        prompts_per_step=16, group_size=8, live_steps=30, eval_every=10,
        eval_subset_per_level=50, save_every=10, run_name="lesson_live",
    ),
    "full": dict(run_name="full"),
}


def resolve_devices(cfg, n_gpus):
    """Если видеокарт меньше четырёх, роли складываются на те, что есть."""
    if n_gpus >= 4:
        return cfg
    if n_gpus == 0:
        print("GPU нет: всё будет считаться на CPU.")
        return replace(cfg, policy_device="cpu", rollout_devices=("cpu",), ref_device="cpu")
    devs = [f"cuda:{i}" for i in range(n_gpus)]
    return replace(cfg, policy_device=devs[0], rollout_devices=(devs[min(1, n_gpus - 1)],), ref_device=devs[-1])


def make_config(mode, recompute=False):
    """Конфиг для режима: пресет режима, модель из RL_LESSON_MODEL (если задана), роли GPU.

    Переменная окружения RL_LESSON_MODE (для запуска через nbconvert) важнее режима из ячейки.
    """
    env_mode = os.environ.get("RL_LESSON_MODE")
    if env_mode and env_mode != mode:
        print(f"Внимание: режим {env_mode!r} задан переменной окружения RL_LESSON_MODE, "
              f"а не {mode!r} из ячейки. Чтобы работал режим из ячейки, удалите эту переменную.")
        mode = env_mode
    assert mode in MODE_PRESETS, f"неизвестный режим {mode!r}: {list(MODE_PRESETS)}"
    tv = utils.lib_version("transformers")
    if not tv or Version(tv) < Version("4.51"):
        raise RuntimeError(f"Для Qwen3 нужен transformers >= 4.51, установлен {tv}")
    cfg = Config(mode=mode, recompute=recompute, **MODE_PRESETS[mode])
    if os.environ.get("RL_LESSON_MODEL"):
        cfg.model_name = os.environ["RL_LESSON_MODEL"]
    utils.RECOMPUTE = recompute
    return resolve_devices(cfg, torch.cuda.device_count())
