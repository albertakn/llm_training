#!/usr/bin/env bash
# Окружение для rl_countdown_lesson.ipynb: venv, PyTorch с CUDA, зависимости, ядро Jupyter,
# скачивание Qwen/Qwen3-0.6B и проверка GPU.
#
#   bash setup_env.sh                # базовая установка
#   bash setup_env.sh --flash-attn   # плюс flash-attn (необязательно, без него будет sdpa)
#   bash setup_env.sh --cpu          # не требовать GPU при проверке (посмотреть этапы 0-3 на ноутбуке)
#
# Переменные окружения:
#   PYTHON=python3.12     каким Python создать окружение (по умолчанию python3, нужен >= 3.10)
#   VENV=.venv            куда поставить окружение
#   TORCH_INDEX_URL=...   индекс PyTorch под свою версию CUDA, например https://download.pytorch.org/whl/cu126
#   GPUS=0,1,2,3          какие GPU отдать ядру Jupyter (CUDA_VISIBLE_DEVICES)
set -euo pipefail
cd "$(dirname "$0")"

PYTHON=${PYTHON:-python3}
VENV=${VENV:-.venv}
KERNEL_NAME=countdown-grpo
WITH_FA=0
CHECK_ARGS=(--with-model)
for arg in "$@"; do
  case $arg in
    --flash-attn) WITH_FA=1 ;;
    --cpu) CHECK_ARGS+=(--allow-cpu) ;;
    -h|--help) sed -n '2,14p' "$0"; exit 0 ;;
    *) echo "Неизвестный аргумент: $arg (см. bash setup_env.sh --help)"; exit 1 ;;
  esac
done

"$PYTHON" -c 'import sys; assert sys.version_info >= (3, 10), f"нужен Python >= 3.10, а это {sys.version}"'
if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
else
  echo "⚠️  nvidia-smi не найден: GPU или драйвер не видны"
fi

echo "==> Окружение $VENV ($("$PYTHON" --version))"
"$PYTHON" -m venv "$VENV"
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -m pip install -q -U pip wheel

echo "==> PyTorch"
if [[ -n "${TORCH_INDEX_URL:-}" ]]; then
  pip install torch --index-url "$TORCH_INDEX_URL"
else
  pip install torch
fi

echo "==> Зависимости из requirements.txt"
pip install -r requirements.txt

if [[ $WITH_FA == 1 ]]; then
  echo "==> flash-attn (если нет готовой сборки, компиляция займёт долго; нужен nvcc)"
  pip install -q packaging ninja
  pip install flash-attn --no-build-isolation \
    || echo "⚠️  flash-attn не установился, ноутбук будет работать на sdpa"
fi

echo "==> Ядро Jupyter «Python (Countdown GRPO)»"
KERNEL_ENV=()
if [[ -n "${GPUS:-}" ]]; then
  KERNEL_ENV=(--env CUDA_VISIBLE_DEVICES "$GPUS")
fi
python -m ipykernel install --user --name "$KERNEL_NAME" --display-name "Python (Countdown GRPO)" \
  ${KERNEL_ENV[@]+"${KERNEL_ENV[@]}"}

echo "==> Проверка окружения"
python tools/check_env.py "${CHECK_ARGS[@]}"

cat <<EOF

Готово. Дальше:
  source $VENV/bin/activate
  jupyter lab --no-browser --port 8888
и откройте rl_countdown_lesson.ipynb (ядро «Python (Countdown GRPO)» выберется само).
EOF
