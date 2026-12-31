"""Compare GRPO runs at equal numbers of optimizer updates."""

import argparse
import json
from pathlib import Path

from matplotlib.figure import Figure


def read_run(path: Path, interval: int) -> list[dict]:
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    steps = [r for r in records if "timing_s/step" in r["data"]]
    if [r["step"] for r in steps] != list(range(1, 12 // interval + 1)):
        raise ValueError(f"{path}: нужны все шаги с 1 по {12 // interval}")

    rows = [r["data"] for r in steps]
    for i, row in enumerate(rows, start=1):
        if row["hw/updates"] != interval or row["hw/sync_interval"] != interval:
            raise ValueError(f"{path}, шаг {i}: ожидается интервал {interval}")
        if row["hw/groups"] != 8 * interval or row["hw/responses"] != 32 * interval:
            raise ValueError(f"{path}, шаг {i}: на каждое обновление нужны 8 групп по 4 ответа")
        tokens = row["hw/response_tokens"]
        if tokens <= 0 or not 0 <= row["hw/stale_tokens"] <= tokens or row["hw/dropped_groups"] < 0:
            raise ValueError(f"{path}, шаг {i}: проверьте число токенов и групп")
        if not 0 < row["timing_s/wait_for_batch"] <= row["timing_s/step"]:
            raise ValueError(f"{path}, шаг {i}: проверьте время ожидания батча")
    return rows


def summarize(rows: list[dict]) -> dict:
    def total(key):
        return sum(row[key] for row in rows)

    seconds = total("timing_s/step")
    tokens = total("hw/response_tokens")
    updates = total("hw/updates")
    dropped = total("hw/dropped_groups")
    return {
        "steps": updates,
        "response_tokens_per_s": tokens / seconds,
        "step_s": seconds / updates,
        "wait_s": total("timing_s/wait_for_batch") / updates,
        "stale_fraction": total("hw/stale_tokens") / tokens,
        "dropped_fraction": dropped / (total("hw/groups") + dropped),
        "mean_response_length": tokens / total("hw/responses"),
    }


def plot(directory, results, fractions):
    size = (8, 1.5 + 0.55 * len(results))
    fig = Figure(figsize=size, layout="constrained")
    ax = fig.subplots()
    speeds = [r["response_tokens_per_s"] for r in results.values()]
    bars = ax.barh(list(results), speeds, height=0.65, color="#286695")
    ax.bar_label(bars, fmt="%.1f", padding=5)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.17 * max(speeds))
    ax.set_title("Скорость обучения на обновлениях 5–12", pad=12)
    ax.set_xlabel("Токенов ответа в секунду")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(directory / "throughput.png", dpi=160)

    fig = Figure(figsize=size, layout="constrained")
    ax = fig.subplots()
    ax.imshow(fractions, vmin=0, vmax=1, cmap="Blues", aspect="auto")
    ax.set_yticks(range(len(results)), list(results))
    ax.set_xticks(range(3), ["1–4 (прогрев)", "5–8", "9–12"])
    ax.set_xlabel("Обновления весов")
    ax.set_title("Доля устаревших токенов в принятых ответах", pad=12)
    for i, row in enumerate(fractions):
        for j, value in enumerate(row):
            color = "white" if value >= 0.6 else "#10243b"
            ax.text(j, i, f"{value:.1%}", ha="center", va="center", color=color, fontsize=12)
    fig.savefig(directory / "staleness.png", dpi=160)


def main():
    parser = argparse.ArgumentParser(description="Сравнить режимы обучения GRPO")
    parser.add_argument("--directory", type=Path, default=Path("artifacts"))
    parser.add_argument(
        "--separate", nargs="*", type=int, choices=(1, 2, 4), help="Добавить выбранные интервалы или все три"
    )
    args = parser.parse_args()
    modes = {"sync": 1, "async": 1, "filtered": 1}
    if args.separate is not None:
        modes.update({f"separate_{k}": k for k in args.separate or (1, 2, 4)})

    results, fractions = {}, []
    for mode, interval in modes.items():
        path = args.directory / f"{mode}.jsonl"
        window = 4 // interval
        try:
            rows = read_run(path, interval)
        except FileNotFoundError:
            command = mode.replace("_", " ")
            parser.error(f"Нет файла {path}. Запустите через Slurm команду bash scripts/run.sh {command}.")
        except (ValueError, KeyError) as error:
            parser.error(f"Проверьте лог {mode}. {error}")
        results[mode] = summarize(rows[window:])
        fractions.append([summarize(rows[i : i + window])["stale_fraction"] for i in range(0, len(rows), window)])

    print("Обновления 5–12. Время указано в секундах на одно обновление.")
    print("Режим        Токенов/с    Шаг  Ожидание  Старых токенов  Отброшено групп  Длина ответа")
    for mode, r in results.items():
        print(
            f"{mode:<12} {r['response_tokens_per_s']:9.1f} {r['step_s']:6.2f} {r['wait_s']:9.2f}"
            f" {r['stale_fraction']:15.1%} {r['dropped_fraction']:16.1%} {r['mean_response_length']:13.1f}"
        )
    output = {"warmup": 4, "runs": results}
    (args.directory / "summary.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    plot(args.directory, results, fractions)


if __name__ == "__main__":
    main()
