"""Основной файл запуска программы."""

import argparse # для command-line interface
import transform_image
import numpy as np
import time

import BagOfWords
import transform_image
import logging


logger = logging.getLogger(__name__)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def default_model_path(args)-> str:
    """Создает имя для модели по ее параметрам.

    Args:
        args (_type_): принимает входные параметры программы.

    Returns:
        str: имя модели. пример: "путь/models/sift_svm_k100"
    """
    file_name = f"{args.extractor}_{args.classifier}_k{args.vocab_size}.jolib"
    return os.path.join(SCRIPT_DIR, "models", file_name)


def cli_argument_parser() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="CompVisionLab2",
        description="Классификатор достопримечательностей методом BoW",
    )

    parser.add_argument("-m", "--mode", required=True,
                        choices=["train", "test", "predict"],
                        help="Режим работы")

    # Общие
    parser.add_argument("--extractor", default="sift",
                        choices=["sift", "kaze", "resnet50", "mobilenet_v3"],
                        help="Метод извлечения дескрипторов")
    parser.add_argument("--classifier", default="svm",
                        choices=["svm", "logreg", "rf"],
                        help="Тип классификатора")
    parser.add_argument("--vocab-size", dest="vocab_size", type=int, default=500,
                        help="Число визуальных слов K")
    parser.add_argument("--max-descriptors", dest="max_descriptors", type=int,
                        default=500_000,
                        help="Лимит дескрипторов для K-means")
    parser.add_argument("--random-state", dest="random_state", type=int,
                        default=42)
    parser.add_argument("--model-path", dest="model_path", default=None,
                        help="Путь к модели. По умолчанию: models/<extractor>_<classifier>_k<K>.joblib")

    # train / test
    parser.add_argument("--data-root", "-d", default="Dataset",
                        help="Корень датасета (train, test)")
    parser.add_argument("--sources", nargs="+",
                        default=["NNSUDataset", "ExtDataset"],
                        choices=["NNSUDataset", "ExtDataset"],
                        help="Источники данных (train, test)")

    # predict
    parser.add_argument("--image", "-i", default=None,
                        help="Путь к изображению (predict)")
    parser.add_argument("--output-dir", "-o", default="results",
                        help="Куда сохранять PNG/CSV (predict, test)")

    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])

    return parser.parse_args()

def main():
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    args = cli_argument_parser()

    if args.mode == "train":
        run_train(args)
    elif args.mode == "test":
        run_test(args)
    elif args.mode == "predict":
        run_predict(args)



def extract_descriptors_for_dataset(extractor, paths: list[str]) -> list[np.ndarray]:
    # Извлекает дескрипторы из всех изображений наборов

    total_path = len(paths)
    descriptor_list = []
    start_time = time.perf_counter()
    # проходимся по всем путям ведущим к фотографмиям и собираем дескрипторы из них
    for i, path in enumerate(paths):
        try:
            image = read_image(path)
            _, descriptors = extractor.detect_and_compute(image)
        except (FileNotFoundError, ValueError) as error:
            logger.warning("Пропуск %s, %s", path, error)
            descriptors = np.empty((0,0), dtype=np.float32)

        descriptor_list.append(descriptors)
        if (i+1) % 100 == 0 or (i+1) == total_path:
            time_iter = time.perf_counter() - start_time
            logger.info("Обработано %d / %d (%.1f c)", i+1 ,total_path,time_iter) # логгируем процесс сбора дескрипторов
    return descriptor_list



if __name__ == "__main__":
    import sys
    sys.exit(main()) 