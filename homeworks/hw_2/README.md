# ДЗ: Tensor Parallelism и Sequence Parallelism

Вам дан Transformer, который обучается на одной GPU. В этом ДЗ вы перенесёте его
обучение на две A100: распределите веса, затем активации и вычисление loss.
При этом модель должна получать те же обновления параметров, что и на одной GPU.
В конце вы измерите, сколько памяти удалось сэкономить и как изменилось время шага

!ATTENTION! В этом дз есть бонусная задачка - реализация Ulysses, это мегаинтересное и несложное упражнение, но которое позволит закрепить результаты первых четырех недель 


## Перед началом

крайне рекомендую изучить:
- [документацию DTensor](https://docs.pytorch.org/docs/2.11/distributed.tensor.html)
- [PyTorch: TP, SP и loss parallelism](https://docs.pytorch.org/tutorials/intermediate/TP_tutorial.html)
- [torch examples](https://github.com/pytorch/examples/tree/main/distributed/tensor_parallelism)

## Запуск

[Как подключиться по SSH и работать со Slurm](ssh-slurm.pdf)

Установите зависимости и активируйте окружение из каталога `hw_2`:

```bash
uv sync --python 3.12
source .venv/bin/activate
export OMP_NUM_THREADS=1
```

В примерах ниже каждый запуск получает GPU через `srun`.
Если хотите оставить задачу работать после отключения от сервера, используйте
[run.sbatch](run.sbatch). Её вывод сохранится в `slurm-<job_id>.out`.

## 1. MLP через DTensor — 1 балл

Для начала распределите один MLP, работая с DTensor напрямую. Реализуйте
`DTensorMLP` в `parallel.py` без `parallelize_module`: возьмите веса готового MLP
и сохраните имена его параметров.

На вход обе GPU получают реплицированный тензор. После выходной проекции у каждой
будет своё слагаемое результата — `Partial`. Приведите его к одному из двух
размещений: `Replicate()` или `Shard(1)`, в зависимости от `output_layout`.
В первом случае каждая GPU получит полный выход, во втором — свою часть
последовательности. Полные матрицы весов в forward собирать нельзя.

**Проверить себя:**

```bash
srun -p gpu -N 1 -n 1 --gres=gpu:2 -c 8 --mem=32G -t 00:15:00 \
  python -m pytest -q tests/test_mlp.py
```

## 2. Tensor Parallelism — 2 балла

[![Tensor Parallelism для MLP и self-attention](assets/tensor_parallelism.png)](https://nv-adlr.github.io/MegatronLM)

Теперь примените тот же подход ко всему Transformer. В этой части уже можно
пользоваться `parallelize_module`, `ColwiseParallel` и `RowwiseParallel`, чтобы
описать разбиение embeddings, проекций attention, MLP и выходной проекции.

В `parallelize_transformer` уже подготовлены `model_plan`, `block_plan` и обход
блоков. Заполните пропуски для `sequence_parallel=False, parallel_loss=False`
и уберите соответствующие `raise NotImplementedError`. Каждая GPU будет вычислять свою
часть голов attention — отразите это в `attention.n_heads`. Пока оставьте на выходе
модели полные logits `[B, S, V]`.

**Проверить себя:**

```bash
srun -p gpu -N 1 -n 1 --gres=gpu:2 -c 8 --mem=32G -t 00:15:00 \
  python -m pytest -q tests/test_attention.py
```

## 3. Sequence Parallelism — 2 балла

В получившемся TP-варианте активации между блоками хранятся целиком на обеих GPU.
Следующий шаг — разделить их по последовательности, чтобы каждая GPU хранила
только свою половину.

Добавьте режим `sequence_parallel=True` в `parallelize_transformer`.
Используйте `SequenceParallel` для нормализаций и сохраните разбиение
residual-активаций между блоками: локальный размер должен быть `[B, S/2, D]`.
Настройте переходы размещений вокруг attention и MLP, сохранив глобальные позиции
токенов в аргументе `positions`.

**Проверить себя:**

```bash
srun -p gpu -N 1 -n 1 --gres=gpu:2 -c 8 --mem=32G -t 00:15:00 \
  python -m pytest -q tests/test_sequence_parallel.py
```

## 4. Loss parallelism — 2 балла

Чем больше словарь и длиннее последовательность, тем больше памяти занимают logits.
Их можно оставить разделёнными по словарю и вычислить cross-entropy без сборки
полного тензора на каждой GPU.

При `parallel_loss=True` оставьте на каждой GPU logits размера `[B, S, V/2]`.
В `backward_loss` вычислите cross-entropy и выполните backward внутри контекста
`loss_parallel`. Аргумент `scale` используйте для масштабирования градиентов,
а для логирования верните исходный средний loss без графа вычислений.

**Проверить себя:**

```bash
srun -p gpu -N 1 -n 1 --gres=gpu:2 -c 8 --mem=32G -t 00:15:00 \
  python -m pytest -q tests/test_loss_parallel.py
```

## 5. Обучение и накопление градиентов — 2 балла

Добавьте шаг обучения для трёх получившихся режимов: `tp`, `tp_sp` и `tp_sp_loss`.
Реализуйте его в `train_step` в файле `train.py`; однопроцессный вариант
для сравнения уже есть в `reference_step`.

При накоплении градиентов батч обрабатывается несколькими равными microbatches.
Их вклады нужно нормировать так, чтобы обновление весов совпало с обработкой батча
целиком. Один вызов `train_step` должен сделать одно обновление optimizer
и вернуть средний loss всего батча.

**Проверить себя:**

```bash
srun -p gpu -N 1 -n 1 --gres=gpu:2 -c 8 --mem=32G -t 00:15:00 \
  python -m pytest -q tests/test_training.py
```

Все обязательные тесты и пример обучения:

**Проверить себя:**

```bash
srun -p gpu -N 1 -n 1 --gres=gpu:2 -c 8 --mem=32G -t 00:15:00 \
  python -m pytest -q
srun -p gpu -N 1 -n 1 --gres=gpu:2 -c 8 --mem=32G -t 00:15:00 \
  torchrun --standalone --nproc-per-node=2 train.py \
  --mode tp_sp_loss --batch-size 4 --accumulation-steps 2
```

## 6. Измерения — 1 балл

Проверьте, что каждый из добавленных способов разбиения дал по памяти и времени.
Сравните `single`, `tp`, `tp_sp` и `tp_sp_loss` на длинах 1024 и 2048, сохраняя
одинаковые настройки в сравниваемых запусках. В `benchmark.py` уже настроены модель
для измерений, BF16 autocast и batch size 2.

```bash
srun -p gpu -N 1 -n 1 --gres=gpu:1 -c 8 --mem=32G -t 00:15:00 \
  python benchmark.py --mode single --output artifacts/single_s1024.json
srun -p gpu -N 1 -n 1 --gres=gpu:2 -c 8 --mem=32G -t 00:15:00 \
  torchrun --standalone --nproc-per-node=2 benchmark.py \
  --mode tp_sp_loss --output artifacts/tp_sp_loss_s1024.json
```

Для остальных запусков измените `--mode`, `--seq-len` и имя выходного файла.
Опция `--trace-dir artifacts/traces` сохраняет трассы для [Perfetto](https://ui.perfetto.dev).

Сведите результаты в таблицу в `report.md` или `report.ipynb`: время шага, tokens/s
и пик памяти на GPU — максимум по ranks. Укажите оборудование и число повторов. Объясните,
где уменьшилась память и как на время шага повлияли обмены между GPU.
Ускорение не обязательно: на небольшой модели стоимость обменов может перевесить
выигрыш от распределения вычислений.

## Бонус: Ulysses — 3 балла

### A. Attention — 1,5 балла

В Ulysses каждая GPU получает часть последовательности, но attention по-прежнему
должен учитывать контекст за её пределами. Для этого перед attention нужно перейти
от разбиения по токенам к разбиению по головам, а после — вернуться обратно:

```text
[B, S/2, H, Dh] → [B, S, H/2, Dh] → causal attention → [B, S/2, H, Dh]
```

Реализуйте эти обмены в `sequence_to_heads` и `heads_to_sequence` в `ulysses.py`,
затем используйте их в `UlyssesAttention.forward`. Подойдут дифференцируемые
перераспределения DTensor или all-to-all с backward. Сохраните глобальные позиции
RoPE и causal-зависимости, не собирая все токены и все головы на каждой GPU.

**Проверить себя:**

```bash
srun -p gpu -N 1 -n 1 --gres=gpu:2 -c 8 --mem=32G -t 00:15:00 \
  python -m pytest -q -m bonus tests/test_ulysses.py -k 'exchange or attention'
```

### B. Полное обучение — 1,5 балла

Подключите получившийся attention к обучению полной модели. В `split_sequence`
разделите входы, целевые токены и позиции между GPU, а в `train_step` добавьте
ветку `ulysses`.

Здесь веса остаются реплицированными, и модель уже обёрнута в DDP. При накоплении
синхронизируйте градиенты на последнем microbatch. Для логирования верните loss,
который учитывает обе части последовательности. После проверки добавьте измерения
`--mode ulysses` в отчёт и сравните их с однопроцессным запуском.

**Проверить себя:**

```bash
srun -p gpu -N 1 -n 1 --gres=gpu:2 -c 8 --mem=32G -t 00:15:00 \
  python -m pytest -q -m bonus tests/test_ulysses.py -k 'split or training'
```

Все тесты, включая бонус:

**Проверить себя:**

```bash
srun -p gpu -N 1 -n 1 --gres=gpu:2 -c 8 --mem=32G -t 00:15:00 \
  python -m pytest -q -m ''
```

## Сдача

Сдайте весь .zip репозиторий со всеми артефактами, которые у вас получились

- `report.md` — не забудьте заполнить выводами этот файл, заполнение абсолютно произвольное, в файле находится предлагаемый шаблон и всё)


Если вы захотите работать в ноутбуке – команды `srun` можно выполнять в ячейках `%%bash` из каталога `hw_2` (Помните, важно запускать весь код через srun и slurm).
Используйте `.venv/bin/python` и `.venv/bin/torchrun`
