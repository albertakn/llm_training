"""Загрузка моделей, генерация ответов, копирование весов между GPU, упаковка батчей.

Роли видеокарт (см. Config):
    policy      — обучаемая модель, fp32-веса, вычисления в bf16 (autocast);
    gen_models  — bf16-копии для генерации, веса синхронизируются после каждого шага;
    ref_model   — исходная модель (KL, эксперименты).
"""
import gc
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import numpy as np
import torch
from packaging.version import Version

from .utils import lib_version

# Заполняются в load_models(): токенизатор, токены конца ответа, паддинг и параметры генерации
TOKENIZER = None
EOS_IDS = []           # список меняется на месте, поэтому `from rl_lesson.models import EOS_IDS` безопасен
PAD_ID = None
GEN_CFG = None
P2P_BAD = []           # пары GPU, между которыми прямое копирование портит данные


def _dtype_kw():
    return "dtype" if Version(lib_version("transformers")) >= Version("4.56") else "torch_dtype"


def _attn_impl():
    return "flash_attention_2" if (lib_version("flash-attn") and torch.cuda.is_available()) else "sdpa"


def set_tokenizer(tokenizer, cfg):
    global TOKENIZER, PAD_ID, GEN_CFG
    TOKENIZER, PAD_ID, GEN_CFG = tokenizer, tokenizer.pad_token_id, cfg
    EOS_IDS[:] = sorted({tokenizer.convert_tokens_to_ids("<|im_end|>"), tokenizer.eos_token_id,
                         tokenizer.pad_token_id} - {None})


def gen_dtype(device):
    return torch.bfloat16 if str(device).startswith("cuda") else torch.float32


def load_model(path, device, dtype, trainable=False):
    from transformers import AutoModelForCausalLM
    from transformers.utils import logging as hf_logging

    hf_logging.disable_progress_bar()            # без индикаторов «Loading weights»
    model = AutoModelForCausalLM.from_pretrained(path, attn_implementation=_attn_impl(), **{_dtype_kw(): dtype})
    model.to(device)
    if trainable:
        model.train()
    else:
        model.eval()
        model.requires_grad_(False)
    return model


def load_models(cfg, tokenizer):
    """Политика (fp32), копии для генерации и референсная модель — по ролям из конфига."""
    set_tokenizer(tokenizer, cfg)
    policy = load_model(cfg.model_name, cfg.policy_device, torch.float32, trainable=True)
    gen_models = [policy if dev == cfg.policy_device else load_model(cfg.model_name, dev, gen_dtype(dev))
                  for dev in cfg.rollout_devices]
    ref_model = load_model(cfg.model_name, cfg.ref_device, gen_dtype(cfg.ref_device))
    n = torch.cuda.device_count()
    P2P_BAD[:] = [(i, j) for i in range(n) for j in range(n)
                  if i != j and not p2p_copy_ok(f"cuda:{i}", f"cuda:{j}")]
    return policy, gen_models, ref_model


@torch.no_grad()
def copy_weights(src, dst):
    """Копируем веса src -> dst через память CPU.

    Прямое копирование GPU→GPU (peer-to-peer) на некоторых серверах молча портит данные,
    а через CPU работает всегда. Веса заранее приводим к типу dst, чтобы передавать меньше.
    """
    dst_sd = dst.state_dict()
    for name, t in src.state_dict().items():
        dst_sd[name].copy_(t.to(dst_sd[name].dtype).cpu())


def p2p_copy_ok(src, dst):
    """Не портит ли данные прямое копирование между двумя GPU."""
    x = torch.randn(1 << 22, device=src)
    return torch.equal(x.to(dst).cpu(), x.cpu())


def load_policy_weights(model, ckpt_dir):
    """Загрузить веса из чекпоинта в уже существующую модель (через CPU)."""
    from transformers import AutoModelForCausalLM

    tmp = AutoModelForCausalLM.from_pretrained(ckpt_dir, **{_dtype_kw(): torch.float32})
    copy_weights(tmp, model)
    del tmp
    gc.collect()


def free_gpu_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def autocast_for(model):
    """Модель с fp32-весами на GPU (политика) считаем в bf16, как и копии для генерации."""
    p = next(model.parameters())
    if p.device.type == "cuda" and p.dtype == torch.float32:
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def decode(tokens):
    return TOKENIZER.decode(tokens, skip_special_tokens=True)


def is_truncated(tokens):
    """Ответ оборван на лимите длины (нет токена конца)."""
    return len(tokens) == 0 or tokens[-1] not in EOS_IDS


def _left_pad(seqs, device):
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), PAD_ID, dtype=torch.long)
    mask = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, L - len(s):] = torch.tensor(s, dtype=torch.long)
        mask[i, L - len(s):] = 1
    return ids.to(device), mask.to(device)


def _cut_after_eos(tokens):
    for i, t in enumerate(tokens):
        if t in EOS_IDS:
            return tokens[:i + 1]
    return tokens


@torch.no_grad()
def generate_on_model(model, inputs, max_new_tokens, greedy=False, temperature=None, top_p=None, batch_size=None):
    """inputs — список списков токенов (промпт или промпт+префикс). Возвращает списки токенов ответов.

    У Qwen3 по умолчанию temperature=0.6, top_k=20, top_p=0.95. Для RL нужно сэмплировать ровно из той политики,
    вероятности которой мы потом считаем, поэтому явно задаём temperature=1, top_p=1, top_k=0.
    """
    temperature = GEN_CFG.temperature if temperature is None else temperature
    top_p = GEN_CFG.top_p if top_p is None else top_p
    batch_size = batch_size or GEN_CFG.gen_batch_size
    was_training = model.training
    model.eval()
    order = sorted(range(len(inputs)), key=lambda i: len(inputs[i]))     # похожие длины — в один батч
    results = [None] * len(inputs)
    sampling = (dict(do_sample=False, temperature=None, top_p=None, top_k=None) if greedy else
                dict(do_sample=True, temperature=temperature, top_p=top_p, top_k=0))
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        ids, mask = _left_pad([inputs[i] for i in idx], model.device)
        with autocast_for(model):
            out = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=max_new_tokens,
                                 pad_token_id=PAD_ID, eos_token_id=EOS_IDS, use_cache=True, **sampling)
        for row, i in zip(out[:, ids.shape[1]:].tolist(), idx):
            results[i] = _cut_after_eos(row)
    if was_training:
        model.train()
    return results


def generate_parallel(models, inputs, max_new_tokens, **kw):
    """Генерация ответов; если моделей-копий несколько, входы делятся между ними (по потоку на GPU)."""
    if len(models) == 1 or len(inputs) < 2 * len(models):
        return generate_on_model(models[0], inputs, max_new_tokens, **kw)
    chunks = np.array_split(np.arange(len(inputs)), len(models))
    with ThreadPoolExecutor(max_workers=len(models)) as pool:
        futures = [pool.submit(generate_on_model, m, [inputs[i] for i in ch], max_new_tokens, **kw)
                   for m, ch in zip(models, chunks)]
        parts = [f.result() for f in futures]
    return [c for part in parts for c in part]


def pack_batch(prompts, completions, device="cpu"):
    """Списки токенов -> тензоры: промпты с паддингом слева, ответы с паддингом справа."""
    N = len(prompts)
    P = max(len(p) for p in prompts)
    Cmax = max(1, max(len(c) for c in completions))
    batch = dict(prompt_ids=torch.full((N, P), PAD_ID, dtype=torch.long),
                 prompt_mask=torch.zeros((N, P), dtype=torch.long),
                 completion_ids=torch.full((N, Cmax), PAD_ID, dtype=torch.long),
                 completion_mask=torch.zeros((N, Cmax), dtype=torch.long))
    for i, (p, c) in enumerate(zip(prompts, completions)):
        batch["prompt_ids"][i, P - len(p):] = torch.tensor(p)
        batch["prompt_mask"][i, P - len(p):] = 1
        if c:
            batch["completion_ids"][i, :len(c)] = torch.tensor(c)
            batch["completion_mask"][i, :len(c)] = 1
    return {k: v.to(device) for k, v in batch.items()}


def slice_batch(batch, idx):
    """Подбатч строк idx с обрезкой лишнего паддинга (ширина ответа — до максимума в подбатче)."""
    sub = {k: v[idx] for k, v in batch.items()}
    keep_p = sub["prompt_mask"].sum(0) > 0
    C = int(sub["completion_mask"].sum(1).max().clamp(min=1))
    sub["prompt_ids"], sub["prompt_mask"] = sub["prompt_ids"][:, keep_p], sub["prompt_mask"][:, keep_p]
    sub["completion_ids"], sub["completion_mask"] = sub["completion_ids"][:, :C], sub["completion_mask"][:, :C]
    return sub
