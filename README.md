# Параллельные вычисления в CPython 3.15: free-threaded сборка, GIL, JIT, процессы, субинтерпретаторы

Открытый воспроизводимый стенд для экспериментальной оценки free-threaded сборки CPython 3.15
(без GIL, PEP 703/779) в сравнении с классической сборкой, JIT (`PYTHON_JIT=1`), `multiprocessing`
и субинтерпретаторами (`concurrent.interpreters`, PEP 734). Базовая линия: CPython 3.14 и 3.14t.

Исследовательские вопросы:

- RQ1: масштабирование CPU-bound кода на чистом Python по числу воркеров для каждой модели параллелизма (с оценкой по закону Амдаля);
- RQ2: цена отключения GIL в однопоточном режиме и эффект JIT;
- RQ3: влияние разделяемого состояния и синхронизации;
- RQ4: пропускная способность и задержки на нагрузке, близкой к продакшену;
- RQ5: память и время старта;
- RQ6: изменения между 3.14 и 3.15.

Результаты, таблицы, графики и выводы: [RESULTS.md](RESULTS.md).

## Воспроизведение

Нужны Linux, `git`, `taskset` (util-linux) и [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/1Hailrake1/py315-freethreading-bench.git && cd py315-freethreading-bench
```

```bash
./scripts/setup_envs.sh && ./scripts/test_all.sh
```

```bash
./scripts/run.sh --profile smoke
```

```bash
./scripts/run.sh --profile full --estimate-from SMOKE_ID
```

Подготовка сервера, запуск под tmux, возобновление после обрыва и выгрузка результатов описаны в
[docs/RUNBOOK.md](docs/RUNBOOK.md). Профили: `smoke` (около 5 минут, вся матрица при 1/10 размера),
`quick` (локальная отладка, 1-2 воркера), `full` (основной прогон).

## Структура

| Путь | Содержимое |
|---|---|
| `bench/config.py` | точные версии интерпретаторов, матрица эксперимента, профили |
| `bench/workloads.py` | нагрузки W1-W5 с контрольными суммами |
| `bench/worker.py` | один замер в отдельном процессе интерпретатора |
| `bench/runner.py` | калибровка, рандомизированный план, taskset, JSONL, `--resume`, оценка времени |
| `bench/envsnap.py` | снимок окружения (CPU, SMT, гипервизор, ОС, интерпретаторы, пакеты) |
| `analysis/` | статистика, таблицы и графики (читает только сырые данные) |
| `scripts/` | подготовка сервера и окружений, запуск, финализация контрольных сумм |
| `tests/` | тесты корректности нагрузок для всех моделей параллелизма |
| `results/<run_id>/` | сырые данные: `records.jsonl`, `plan.json`, `calibration.json`, `environment.json`, `server.json`, `run.log`, `SHA256SUMS` |
| `tables/<run_id>/` | таблицы результатов (CSV и Markdown), `summary.json` |
| `figures/<run_id>/` | графики (PNG 300 dpi и SVG) |

Сырые данные получены только из реальных прогонов и не редактируются. Целостность проверяется
командой `sha256sum -c SHA256SUMS` в папке прогона.

## Лицензия

Код распространяется по лицензии MIT ([LICENSE](LICENSE)), данные в `results/`, `tables/` и `figures/` по лицензии
CC BY 4.0 ([DATA_LICENSE](DATA_LICENSE)).
