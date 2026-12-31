"""Сиды, таймер, кеш на диск, jsonl-логи."""
import importlib.metadata as md
import json
import pickle
import random
import re
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

ROOT = Path.cwd()
CACHE_DIR = ROOT / "cache"
RUNS_DIR = ROOT / "runs"
RECOMPUTE = False          # make_config() выставляет его из конфига


def lib_version(name):
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cuda_sync():
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            torch.cuda.synchronize(i)


@contextmanager
def timed(name, store=None, verbose=True):
    """Замер времени блока. Если передан словарь store — время добавляется в store[name]."""
    cuda_sync()
    t0 = time.perf_counter()
    yield
    cuda_sync()
    dt = time.perf_counter() - t0
    if store is not None:
        store[name] = store.get(name, 0.0) + dt
    if verbose:
        print(f"{name}: {dt:.1f} c")


def cached(key, compute, recompute=None):
    """Результат compute() кешируется на диск в cache/<key>.pkl; при повторном запуске берётся оттуда."""
    CACHE_DIR.mkdir(exist_ok=True)
    path = CACHE_DIR / f"{key}.pkl"
    recompute = RECOMPUTE if recompute is None else recompute
    if path.exists() and not recompute:
        with open(path, "rb") as f:
            return pickle.load(f)
    result = compute()
    with open(path, "wb") as f:
        pickle.dump(result, f)
    return result


def model_tag(model_name):
    """Короткое имя модели для ключей кеша."""
    return re.sub(r"[^A-Za-z0-9]+", "-", model_name.rstrip("/").split("/")[-1])


def read_jsonl(path):
    if not Path(path).exists():
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path, record):
    with open(path, "a") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=float) + "\n")


def write_jsonl(path, records):
    with open(path, "w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, default=float) + "\n")
