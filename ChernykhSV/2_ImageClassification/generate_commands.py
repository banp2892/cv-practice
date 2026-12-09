"""Генерирует команды train + test для перебора extractor × classifier × K.

Просто печатает команды в консоль — запускать вручную или копировать.
"""

import argparse


def main():
    parser = argparse.ArgumentParser(
        description="Генератор команд train/test для перебора параметров")
    parser.add_argument("--extractors", nargs="+",
                        default=["sift", "kaze", "resnet50", "mobilenet_v3"])
    parser.add_argument("--classifiers", nargs="+",
                        default=["svm", "logreg", "rf"])
    parser.add_argument("--vocab-sizes", nargs="+", type=int,
                        default=[500, 1000, 2000])
    parser.add_argument("--data-root", default="Dataset")
    parser.add_argument("--model-ext", default="joblib",
                        help="Расширение файла модели (joblib или jolib)")
    args = parser.parse_args()

    total = len(args.extractors) * len(args.classifiers) * len(args.vocab_sizes)
    print(f"# Всего комбинаций: {total}")
    print(f"# extractors:  {args.extractors}")
    print(f"# classifiers: {args.classifiers}")
    print(f"# vocab_sizes: {args.vocab_sizes}")
    print()

    n = 0
    for extractor in args.extractors:
        for vocab_size in args.vocab_sizes:
            for classifier in args.classifiers:
                n += 1
                model = (f"models/{extractor}_{classifier}"
                         f"_k{vocab_size}.{args.model_ext}")
                print(f"# --- {n} / {total}: {extractor} / K={vocab_size} / {classifier} ---")
                print(f"python main.py -m train --data-root {args.data_root} "
                      f"--extractor {extractor} --classifier {classifier} "
                      f"--vocab-size {vocab_size}")
                print(f"python main.py -m test --data-root {args.data_root} "
                      f"--model-path {model}")
                print()


if __name__ == "__main__":
    main()