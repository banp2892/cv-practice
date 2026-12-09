"""Запускает команды из commands.txt по очереди, начиная с указанной.

Показывает вывод каждой команды в реальном времени.
Извлекает финальную accuracy из test и дописывает в CSV-файл.

Примеры:
    python run_all.py                      # все с 1-й
    python run_all.py --start 5            # с 5-й до конца
    python run_all.py --start 5 --end 20   # с 5-й по 20-ю
    python run_all.py --start 5 --quiet    # тихо, только accuracy
    python run_all.py --results results.csv  # свой файл для accuracy
"""

import argparse
import csv
import os
import re
import subprocess
import time
from datetime import datetime

env = os.environ.copy()
env["PYTHONIOENCODING"] = "utf-8"


def run_with_streaming(cmd: str) -> tuple[int, str | None]:
    """Запускает команду, показывает вывод в реальном времени."""
    process = subprocess.Popen(
        cmd,
        shell=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=env,
    )

    last_accuracy = None
    for line in process.stdout:
        print(line, end="")
        if "Accuracy" in line or "accuracy" in line:
            last_accuracy = line.strip()

    process.wait()
    return process.returncode, last_accuracy


def run_quiet(cmd: str) -> tuple[int, str | None]:
    """Запускает команду без вывода."""
    result = subprocess.run(
        cmd,
        shell=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="ignore",
    )

    last_accuracy = None
    if result.returncode == 0:
        accuracy_lines = [
            ln for ln in result.stdout.splitlines()
            if "Accuracy" in ln or "accuracy" in ln
        ]
        if accuracy_lines:
            last_accuracy = accuracy_lines[-1].strip()

    return result.returncode, last_accuracy


def parse_train_params(cmd: str) -> dict:
    """Извлекает extractor, classifier, vocab-size из команды train."""
    extractor = re.search(r'--extractor\s+(\S+)', cmd)
    classifier = re.search(r'--classifier\s+(\S+)', cmd)
    vocab = re.search(r'--vocab-size\s+(\d+)', cmd)
    return {
        "extractor": extractor.group(1) if extractor else "?",
        "classifier": classifier.group(1) if classifier else "?",
        "vocab_size": vocab.group(1) if vocab else "?",
    }


def parse_from_model_path(cmd: str) -> dict:
    """Извлекает параметры из пути модели в команде test (fallback)."""
    m = re.search(r'--model-path\s+(\S+)', cmd)
    if not m:
        return {}
    path = m.group(1)
    name = os.path.splitext(os.path.basename(path))[0]
    for ext in ("mobilenet_v3", "resnet50", "kaze", "sift"):
        if name.startswith(ext + "_"):
            rest = name[len(ext) + 1:]
            if "_k" in rest:
                classifier, k = rest.rsplit("_k", 1)
                return {"extractor": ext, "classifier": classifier, "vocab_size": k}
    return {}


def parse_accuracy(accuracy_str: str) -> str:
    """Извлекает число из строки 'Accuracy: 0.5769'."""
    m = re.search(r'(\d+\.\d+)', accuracy_str)
    return m.group(1) if m else accuracy_str


def append_result(results_file: str, run_idx: int, params: dict,
                  accuracy: str, elapsed: float) -> None:
    """Дописывает строку с результатом в CSV-файл."""
    dir_name = os.path.dirname(results_file)
    if dir_name:
        os.makedirs(dir_name, exist_ok=True)

    file_empty = (not os.path.isfile(results_file)
                  or os.path.getsize(results_file) == 0)

    with open(results_file, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter=";")
        if file_empty:
            writer.writerow(["timestamp", "run#", "extractor",
                             "classifier", "K", "accuracy", "time_sec"])
        writer.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            run_idx,
            params.get("extractor", "?"),
            params.get("classifier", "?"),
            params.get("vocab_size", "?"),
            accuracy,
            f"{elapsed:.1f}",
        ])


def main():
    parser = argparse.ArgumentParser(description="Запуск команд из commands.txt")
    parser.add_argument("--start", type=int, default=1,
                        help="С какой команды начать (1-based)")
    parser.add_argument("--end", type=int, default=None,
                        help="По какую команду включительно")
    parser.add_argument("--quiet", action="store_true",
                        help="Не показывать вывод, только accuracy")
    parser.add_argument("--file", default="commands.txt",
                        help="Файл с командами")
    parser.add_argument("--results", default="results/accuracies.csv",
                        help="Куда дописывать accuracy (по умолчанию results/accuracies.csv)")
    args = parser.parse_args()

    with open(args.file, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    commands = [line.strip() for line in lines if line.strip().startswith("python")]
    total = len(commands)

    if args.start < 1 or args.start > total:
        print(f"❌ --start должен быть в диапазоне 1..{total}")
        return
    end = args.end if args.end is not None else total
    if end < args.start or end > total:
        print(f"❌ --end должен быть в диапазоне {args.start}..{total}")
        return

    commands = commands[args.start - 1:end]
    total_selected = len(commands)

    print(f"Всего команд в файле: {total}")
    print(f"Запускаем с {args.start} по {end}: {total_selected} команд")
    print(f"Режим: {'тихо' if args.quiet else 'с логами'}")
    print(f"Accuracy → {args.results}")
    print(f"{'=' * 60}\n")

    last_train_info: dict = {}
    start_all = time.perf_counter()

    for i, cmd in enumerate(commands, args.start):
        # Запоминаем параметры train — пригодятся для test
        if "-m train" in cmd:
            last_train_info = parse_train_params(cmd)

        print(f"\n[{i} / {total}] {cmd}")
        if not args.quiet:
            print("-" * 60)

        start = time.perf_counter()

        try:
            if args.quiet:
                returncode, last_accuracy = run_quiet(cmd)
            else:
                returncode, last_accuracy = run_with_streaming(cmd)

            elapsed = time.perf_counter() - start

            if not args.quiet:
                print("-" * 60)

            if returncode == 0:
                if last_accuracy:
                    print(f"  ✅ {last_accuracy}  ({elapsed:.1f} с)")
                else:
                    print(f"  ✅ OK  ({elapsed:.1f} с)")

                # Записываем accuracy ТОЛЬКО после успешного test
                if "-m test" in cmd and last_accuracy:
                    params = last_train_info or parse_from_model_path(cmd)
                    append_result(args.results, i, params,
                                  parse_accuracy(last_accuracy), elapsed)
                    print(f"  📝 Записано в {args.results}")
            else:
                print(f"  ❌ ОШИБКА (returncode={returncode})  ({elapsed:.1f} с)")
        except Exception as e:
            elapsed = time.perf_counter() - start
            print(f"  ❌ ИСКЛЮЧЕНИЕ ({elapsed:.1f} с): {e}")

    total_time = time.perf_counter() - start_all
    print(f"\n{'=' * 60}")
    print(f"Готово за {total_time / 60:.1f} мин")
    print(f"Результаты: {args.results}")


if __name__ == "__main__":
    main()