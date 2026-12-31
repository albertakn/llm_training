"""Вспомогательный код урока «RL для LLM своими руками: GRPO на игре Countdown».

В ноутбуке остаётся то, что объясняет идеи RL: награда, логвероятности, V и Q, GRPO, цикл обучения.
Здесь лежит всё остальное: конфиг, кеш, графики и таблицы, генератор задач, разбор выражений,
загрузка моделей и генерация, чекпоинты, запуск TRL.

    config      — гиперпараметры (Config) и режимы rehearsal / lesson / full
    utils       — сиды, таймер, кеш на диск, jsonl-логи
    style       — цвета, стиль графиков, подсветка токенов
    countdown   — задачи Countdown: генератор, решатель, наборы train/eval
    toy_game    — игрушечная игра для этапа 2: ходы, переходы, рисунок дерева
    expression  — безопасный разбор и вычисление выражений, независимая проверка ответа
    models      — загрузка моделей, генерация, копирование весов, упаковка батчей
    viz         — графики и таблицы всех этапов
    training    — сэмплер задач (curriculum), чекпоинты, подготовка запуска
    trl_bonus   — бонус: обучение через TRL
"""
import os
import sys
import warnings

# Ядро Jupyter запускается без активации venv, поэтому его bin/ может не быть в PATH.
# Добавляем, чтобы подпроцессы (accelerate launch) брались из того же окружения.
os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*generation flags are not valid.*")
warnings.filterwarnings("ignore", message="IProgress not found")      # tqdm без ipywidgets
