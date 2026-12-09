"""Генерирует команды train + test для перебора extractor × classifier × K.

Пишет в консоль или в файл (UTF-8, без PowerShell).

Примеры:
    # Все экстракторы, все классификаторы, все K (по умолчанию) — в консоль
    python generate_commands.py

    # Новые экстракторы + SVM + K=200,300 — в файл new_commands.txt
    python generate_commands.py --extractors convnext_b eva02 --classifiers svm --vocab-sizes 200 300 --output new_commands.txt

    # Только SIFT и ResNet50 с SVM и RF — в консоль
    python generate_commands.py --extractors sift resnet50 --classifiers svm rf

    # Только EVA-02 (семантический, K маленький) — в файл
    python generate_commands.py --extractors eva02 --vocab-sizes 100 200 300 --output eva_commands.txt
"""

import argparse
import sys


ALL_EXTRACTORS = [
    "sift", "kaze",                              # классические
    "resnet50", "mobilenet_v3",                  # CNN
    "convnext_b", "eva02",                       # новые
]
ALL_CLASSIFIERS = ["svm", "logreg", "rf"]
ALL_VOCAB_SIZES = [100, 200, 300, 500, 1000, 2000]


def main():
    parser = argparse.ArgumentParser(
        description="Генератор команд train/test для перебора параметров",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
Доступные экстракторы: {', '.join(ALL_EXTRACTORS)}
Доступные классификаторы: {', '.join(ALL_CLASSIFIERS)}
Доступные K: {', '.join(map(str, ALL_VOCAB_SIZES))}

Примеры:
  python generate_commands.py
  python generate_commands.py --extractors convnext_b eva02 --classifiers svm
  python generate_commands.py --extractors sift --vocab-sizes 500 1000
  python generate_commands.py --extractors eva02 --vocab-sizes 100 200 300
  python generate_commands.py --extractors eva02 --classifiers svm --vocab-sizes 200 300 --output eva_cmd.txt
        """,
    )
    parser.add_argument("--extractors", nargs="+",
                        default=["sift", "resnet50", "convnext_b", "eva02"],
                        choices=ALL_EXTRACTORS,
                        help="Какие экстракторы использовать")
    parser.add_argument("--classifiers", nargs="+",
                        default=["svm"],
                        choices=ALL_CLASSIFIERS,
                        help="Какие классификаторы использовать")
    parser.add_argument("--vocab-sizes", nargs="+", type=int,
                        default=[200, 300, 500],
                        help="Какие размеры словаря K использовать")
    parser.add_argument("--data-root", default="Dataset",
                        help="Корень датасета")
    parser.add_argument("--model-ext", default="joblib",
                        help="Расширение файла модели (joblib или jolib)")
    parser.add_argument("--output", "-o", default=None,
                        help="Файл для записи команд (UTF-8). "
                             "Если None — печать в консоль")
    args = parser.parse_args()

    # ─── Собираем все строки в список ─────────────────────────────────
    lines = []
    total = len(args.extractors) * len(args.classifiers) * len(args.vocab_sizes)
    lines.append(f"# Всего комбинаций: {total}")
    lines.append(f"# extractors:  {args.extractors}")
    lines.append(f"# classifiers: {args.classifiers}")
    lines.append(f"# vocab_sizes: {args.vocab_sizes}")
    lines.append(f"# Всего команд: {total * 2} (train + test)")
    lines.append("")

    n = 0
    for extractor in args.extractors:
        for vocab_size in args.vocab_sizes:
            for classifier in args.classifiers:
                n += 1
                model = (f"models/{extractor}_{classifier}"
                         f"_k{vocab_size}.{args.model_ext}")
                lines.append(f"# --- {n} / {total}: {extractor} / K={vocab_size} / {classifier} ---")
                lines.append(f"python main.py -m train --data-root {args.data_root} "
                             f"--extractor {extractor} --classifier {classifier} "
                             f"--vocab-size {vocab_size}")
                lines.append(f"python main.py -m test --data-root {args.data_root} "
                             f"--model-path {model}")
                lines.append("")

    content = "\n".join(lines)

    # ─── Пишем в файл (UTF-8) или в консоль ──────────────────────────
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(content)
        print(f"✅ Записано {total * 2} команд в {args.output} (UTF-8)")
        print(f"   Запуск: python run_all.py --file {args.output}")
    else:
        # Для Windows — принудительный UTF-8 в консоль
        if sys.platform == "win32":
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        print(content)
        print(f"# Всего команд: {total * 2}")
        print("# Совет: добавьте --output <файл> для записи в файл (UTF-8)")


if __name__ == "__main__":
    main()