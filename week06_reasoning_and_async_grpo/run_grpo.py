"""Run the pinned upstream V1 trainer and save the seminar's observed artifacts."""

import argparse
from datetime import datetime, timezone
import json
from importlib.metadata import distribution
import os
from pathlib import Path
import random
import subprocess
import sys

UPSTREAM_COMMIT = "60b4816db71ea890d50886d07c77895456a3421a"
ROOT = Path(__file__).resolve().parent


def prepare_data(directory):
    """Generate arithmetic examples with known answers; no downloaded dataset is used."""
    import pandas as pd

    directory.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    rows = []
    for index in range(144):
        a, b, c = (rng.randint(12, 99) for _ in range(3))
        if index % 3 == 0:
            question, answer = f"What is {a} + {b} - {c}?", a + b - c
        elif index % 3 == 1:
            question, answer = f"What is {a} times {b}?", a * b
        else:
            question = f"A shop sells {a} boxes with {b} pencils in each and then sells {c} more pencils. How many pencils did it sell?"
            answer = a * b + c
        explanation = "Give a short answer." if index % 2 == 0 else "Explain the intermediate arithmetic step by step and check the result."
        prompt = f"{question} {explanation} End with '#### ' followed by the integer answer."
        rows.append({
            "data_source": "seminar_arithmetic",
            "prompt": [{"role": "user", "content": prompt}],
            "ability": "math",
            "reward_model": {"style": "rule", "ground_truth": str(answer)},
            "extra_info": {"index": index, "origin": "synthetic arithmetic"},
        })
    for name, records in (("train", rows[:128]), ("validation", rows[128:])):
        pd.DataFrame(records).to_parquet(directory / f"{name}.parquet", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("sync", "colocate_async", "separate_async"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--backend", choices=("vllm", "sglang"), default="vllm")
    parser.add_argument("--override", action="append", default=[], help="Additional Hydra key=value override")
    parser.add_argument("--dry-run", action="store_true", help="Compose and save the resolved config without starting Ray")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")

    from hydra import compose, initialize_config_module
    from omegaconf import OmegaConf, open_dict
    import torch
    import verl

    # This Slurm installation exports AMD visibility variables on NVIDIA nodes too.
    # Keep CUDA_VISIBLE_DEVICES intact so Ray respects the allocated GPUs.
    if torch.version.hip is None:
        os.environ.pop("ROCR_VISIBLE_DEVICES", None)
        os.environ.pop("HIP_VISIBLE_DEVICES", None)

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "metrics.jsonl").exists():
        parser.error("This output already contains a run. Choose a new --output directory.")
    prepare_data(output / "data")
    with initialize_config_module(config_module="verl.trainer.config", version_base=None):
        config = compose(config_name="ppo_trainer")
    with open_dict(config):
        config = OmegaConf.merge(config, OmegaConf.load(ROOT / "configs/grpo.yaml"))
    settings = {
        "data.train_files": str(output / "data/train.parquet"),
        "data.val_files": str(output / "data/validation.parquet"),
        "actor_rollout_ref.model.path": args.model,
        "actor_rollout_ref.rollout.name": args.backend,
        "trainer.total_training_steps": args.steps,
        "trainer.experiment_name": args.mode,
        "trainer.default_local_dir": str(output / "checkpoints"),
        "trainer.v1.trainer_mode": args.mode,
        "ray_kwargs.ray_init.num_cpus": int(os.environ.get("SLURM_CPUS_PER_TASK", "16")),
        "ray_kwargs.ray_init.runtime_env.worker_process_setup_hook": "seminar_hooks.install",
        "ray_kwargs.ray_init.runtime_env.env_vars.WEEK06_ARTIFACT_DIR": str(output),
        "ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH": str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""),
        "ray_kwargs.ray_init.runtime_env.env_vars.OMP_NUM_THREADS": "1",
    }
    if args.mode == "separate_async":
        settings.update({
            "trainer.n_gpus_per_node": 2,
            "actor_rollout_ref.rollout.nnodes": 1,
            "actor_rollout_ref.rollout.n_gpus_per_node": 2,
            "actor_rollout_ref.rollout.checkpoint_engine.backend": "nccl",
        })
    for key, value in settings.items():
        OmegaConf.update(config, key, value, force_add=True)
    config = OmegaConf.merge(config, OmegaConf.from_dotlist(args.override))
    OmegaConf.resolve(config)
    OmegaConf.save(config, output / "resolved_config.yaml")
    if args.dry_run:
        print(output / "resolved_config.yaml")
        return
    if torch.cuda.device_count() < 4:
        raise RuntimeError("The comparison uses four visible GPUs: four shared or two trainer plus two rollout.")

    actual_revision = None
    checkout = Path(verl.__file__).resolve().parent.parent
    revision_source = None
    if (checkout / ".git").exists():
        actual_revision = subprocess.check_output(
            ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
        ).strip()
        revision_source = "checkout"
    else:
        direct_url = distribution("verl").read_text("direct_url.json")
        if direct_url:
            actual_revision = json.loads(direct_url).get("vcs_info", {}).get("commit_id")
            revision_source = "installed_package_direct_url" if actual_revision else None
    if actual_revision is not None and actual_revision != UPSTREAM_COMMIT:
        raise RuntimeError(f"Expected upstream {UPSTREAM_COMMIT}, found {actual_revision}")
    run = {
        "status": "running", "mode": args.mode, "model": args.model,
        "upstream_commit": actual_revision,
        "expected_upstream_commit": UPSTREAM_COMMIT,
        "revision_source": revision_source,
        "execution_provenance": "real_verl", "gpu_count": 4,
        "requested_steps": args.steps,
        "gpus": [torch.cuda.get_device_name(i) for i in range(4)],
        "torch": torch.__version__, "python": sys.version.split()[0],
        "started_at": datetime.now(timezone.utc).isoformat(),
        "data_origin": "synthetic arithmetic with exact integer rewards",
        "timeline_semantics": "Observed request and controller wall-clock intervals, not CUDA kernel times",
    }
    def save_run():
        (output / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    save_run()
    try:
        from verl.trainer.main_ppo import TaskRunnerV1, run_ppo
        from verl.trainer.ppo.utils import need_critic, need_reference_policy
        from verl.trainer.utils.config import validate_config

        validate_config(config, use_reference_policy=need_reference_policy(config), use_critic=need_critic(config))
        run_ppo(config, task_runner_class=TaskRunnerV1)
        for name in ("metrics.jsonl", "samples.jsonl", "stability.npz", "events.jsonl"):
            if not (output / name).exists():
                raise RuntimeError(f"Training returned without required capture artifact: {name}")
        run["status"] = "completed"
    except BaseException as error:
        run.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        run["finished_at"] = datetime.now(timezone.utc).isoformat()
        save_run()


if __name__ == "__main__":
    main()
