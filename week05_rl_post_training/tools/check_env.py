#!/usr/bin/env python3
"""Проверка окружения для rl_countdown_lesson.ipynb.

    python tools/check_env.py               # версии библиотек, GPU, ядро Jupyter
    python tools/check_env.py --with-model  # плюс скачать Qwen/Qwen3-0.6B и сгенерировать пару токенов

Код выхода 1, если что-то критичное не так. Вывод удобно прислать целиком, если что-то не работает.
"""
import argparse
import importlib.metadata as md
import json
import os
import subprocess
import sys
import time

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

REQUIRED = ["torch", "transformers", "accelerate", "trl", "datasets", "huggingface_hub", "numpy", "pandas",
            "matplotlib", "networkx", "jupyterlab", "ipykernel", "nbconvert"]
OPTIONAL = ["flash-attn"]
TESTED = {"torch": "2.15", "transformers": "5.22", "trl": "1.17", "accelerate": "1.15"}
KERNEL = "countdown-grpo"
MODEL = os.environ.get("RL_LESSON_MODEL", "Qwen/Qwen3-0.6B")

problems = []


def ok(msg):
    print("  ✅", msg)


def warn(msg):
    print("  ⚠️ ", msg)


def fail(msg):
    problems.append(msg)
    print("  ❌", msg)


def version(name):
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


def check_packages():
    print(f"Python {sys.version.split()[0]} ({sys.executable})")
    if sys.version_info < (3, 10):
        fail("нужен Python >= 3.10")
    print("Библиотеки:")
    for name in REQUIRED:
        v = version(name)
        if v is None:
            fail(f"{name} не установлен")
            continue
        note = ""
        if name in TESTED and not v.startswith(TESTED[name]):
            note = f"  (ноутбук проверялся на {TESTED[name]}.x)"
        ok(f"{name} {v}{note}")
    for name in OPTIONAL:
        v = version(name)
        print(f"  ·  {name}: {v or 'нет (необязательно)'}")


def check_gpus(allow_cpu):
    import torch

    print(f"GPU (torch собран с CUDA {torch.version.cuda}):")
    if not torch.cuda.is_available():
        msg = ("torch не видит GPU. Проверьте nvidia-smi; если драйвер старый, поставьте сборку torch "
               "под его версию CUDA (TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126 bash setup_env.sh)")
        (warn if allow_cpu else fail)(msg)
        return
    n = torch.cuda.device_count()
    for i in range(n):
        props = torch.cuda.get_device_properties(i)
        try:
            x = torch.randn(1024, 1024, device=f"cuda:{i}", dtype=torch.bfloat16)
            (x @ x).sum().item()
            ok(f"cuda:{i} {props.name}, {props.total_memory / 2**30:.0f} ГБ, bf16 работает")
        except Exception as e:  # noqa: BLE001
            fail(f"cuda:{i} {props.name}: ошибка {type(e).__name__}: {e}")
    if n > 1:   # прямое копирование GPU→GPU (peer-to-peer) на некоторых серверах портит данные
        bad = []
        for i in range(n):
            x = torch.randn(1 << 22, device=f"cuda:{i}")
            bad += [f"{i}→{j}" for j in range(n) if j != i and not torch.equal(x.to(f"cuda:{j}").cpu(), x.cpu())]
        if bad:
            warn("прямое копирование между GPU портит данные: " + ", ".join(bad) + " (часто из-за IOMMU/ACS "
                 "в BIOS). Ноутбук копирует веса через CPU и запускает TRL с NCCL_P2P_DISABLE=1, поэтому "
                 "он работает, но другие программы для нескольких GPU могут давать NaN")
        else:
            ok("прямое копирование между GPU работает")
    if n < 4:
        warn(f"видно {n} GPU, ноутбук рассчитан на 4: роли сложатся на имеющиеся, обучение будет медленнее")
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        print(f"  ·  CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']}")


def check_kernel():
    print(f"Ядро Jupyter «{KERNEL}»:")
    try:
        out = subprocess.run([sys.executable, "-m", "jupyter", "kernelspec", "list", "--json"],
                             capture_output=True, text=True, check=True).stdout
        specs = json.loads(out)["kernelspecs"]
    except Exception as e:  # noqa: BLE001
        fail(f"не удалось получить список ядер: {e}")
        return
    if KERNEL not in specs:
        fail(f"ядро не зарегистрировано: python -m ipykernel install --user --name {KERNEL}")
        return
    spec = specs[KERNEL]["spec"]
    exe = spec["argv"][0]
    if os.path.realpath(exe) != os.path.realpath(sys.executable):
        warn(f"ядро смотрит на {exe}, а проверка запущена из {sys.executable}")
    else:
        ok(f"{specs[KERNEL]['resource_dir']} → {exe}")
    if spec.get("env"):
        print(f"  ·  переменные ядра: {spec['env']}")


def check_model():
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.utils import logging as hf_logging

    hf_logging.disable_progress_bar()
    print(f"Модель {MODEL}:")
    t0 = time.time()
    try:
        path = snapshot_download(MODEL)
    except Exception as e:  # noqa: BLE001
        fail(f"не удалось скачать: {type(e).__name__}: {e}. Нужен доступ к huggingface.co "
             "(или заранее скачанная модель в кеше HF_HOME)")
        return
    ok(f"в кеше: {path} ({time.time() - t0:.0f} с)")

    tok = AutoTokenizer.from_pretrained(MODEL)
    msgs = [{"role": "user", "content": "Using the numbers [2, 3, 5], make 13. Answer inside <answer></answer>."}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    if "<think>" in text:
        ok("chat template с enable_thinking=False работает")
    else:
        warn("в chat template нет пустого блока <think>: проверьте версию transformers")

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device != "cpu" else torch.float32
    from packaging.version import Version
    kw = {"dtype": dtype} if Version(version("transformers")) >= Version("4.56") else {"torch_dtype": dtype}
    model = AutoModelForCausalLM.from_pretrained(MODEL, **kw).to(device)
    ids = tok(text, return_tensors="pt").to(device)
    t0 = time.time()
    out = model.generate(**ids, max_new_tokens=32, do_sample=False)
    reply = tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
    ok(f"генерация на {device} за {time.time() - t0:.1f} с: {reply.strip()[:80]!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-model", action="store_true", help="скачать модель и проверить генерацию")
    ap.add_argument("--allow-cpu", action="store_true", help="не считать ошибкой отсутствие GPU")
    args = ap.parse_args()

    check_packages()
    if version("torch"):
        check_gpus(args.allow_cpu)
    check_kernel()
    if args.with_model and not problems:
        check_model()

    print()
    if problems:
        print(f"❌ Проблем: {len(problems)}")
        for p in problems:
            print("   -", p)
        sys.exit(1)
    print("✅ Окружение готово")


if __name__ == "__main__":
    main()
