"""Данные семинара 2: WikiText-2, byte-level (токен = байт UTF-8, словарь 256)."""

import numpy as np
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class ByteData:
    """get_batch(split, batch, ctx) -> (x, y): случайные окна из train/val, y — x, сдвинутый на 1 байт."""

    def __init__(self, text: str, val_frac: float = 0.05):
        raw = torch.from_numpy(np.frombuffer(text.encode("utf-8"), dtype=np.uint8).copy())
        n_val = int(len(raw) * val_frac)
        self.splits = {"train": raw[:-n_val].to(DEVICE), "val": raw[-n_val:].to(DEVICE)}

    def get_batch(self, split, batch, ctx, generator=None):
        d = self.splits[split]
        starts = torch.randint(0, len(d) - ctx - 1, (batch,), generator=generator)
        idx = (starts[:, None] + torch.arange(ctx + 1)[None]).to(DEVICE)
        chunk = d[idx].long()
        return chunk[:, :-1], chunk[:, 1:]


def load_wikitext() -> ByteData:
    """Скачивает WikiText-2 (нужен пакет `datasets`; в Colab есть) и возвращает ByteData."""
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    text = "".join(ds["text"])
    data = ByteData(text)
    print(f"{len(text):,} символов, train/val байт: {len(data.splits['train']):,} / {len(data.splits['val']):,}")
    return data
