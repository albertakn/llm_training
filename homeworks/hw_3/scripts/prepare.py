"""Prepare the model and a fixed GSM8K subset before requesting GPUs."""

import argparse
import hashlib
import os
import subprocess
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]


def prepare_cuda():
    """Install the CUDA 13 compatibility library locally on the course's 570 driver."""
    driver = Path("/proc/driver/nvidia/version")
    if not driver.exists() or " 570." not in driver.read_text():
        return
    prefix = ROOT / ".venv"
    if (prefix / "usr/local/cuda-13.0/compat/libcuda.so.1").exists():
        return

    url = "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/"
    package = prefix / "cuda-compat.deb"
    filename = "cuda-compat-13-0_580.196.11-1ubuntu1_amd64.deb"
    checksum = "a5be2f03bd67550f7264e6b44863c5252d3e9be82bbfefe504a73ee389990aa2"
    subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", package, url + filename], check=True)
    with package.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != checksum:
            raise ValueError("Invalid CUDA compatibility package checksum")
    subprocess.run(["dpkg-deb", "-x", package, prefix], check=True)
    package.unlink()


def format_example(row, index):
    question = row["question"] + ' Think step by step and put the final answer after "#### ".'
    answer = row["answer"].split("#### ")[-1].strip().replace(",", "")
    return {
        "data_source": "openai/gsm8k",
        "prompt": [{"role": "user", "content": question}],
        "ability": "math",
        "reward_model": {"style": "rule", "ground_truth": answer},
        "extra_info": {"index": index},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-only", action="store_true", help="Use an existing model via MODEL_PATH")
    args = parser.parse_args()
    prepare_cuda()
    data_dir = Path(os.environ.get("DATA_DIR", ROOT / "data"))
    data_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset("openai/gsm8k", "main")
    for split, count in (("train", 512), ("test", 32)):
        rows = dataset[split].select(range(count))
        rows = rows.map(format_example, with_indices=True, remove_columns=rows.column_names)
        rows.to_parquet(data_dir / f"{split}.parquet")

    if not args.data_only:
        snapshot_download(
            "Qwen/Qwen2.5-0.5B-Instruct",
            local_dir=os.environ.get("MODEL_PATH", data_dir / "Qwen2.5-0.5B-Instruct"),
            allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"],
        )


if __name__ == "__main__":
    main()
