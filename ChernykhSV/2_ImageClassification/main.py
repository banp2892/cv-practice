"""Основной файл запуска программы."""

import argparse
import csv # для command-line interface
import transform_image
import numpy as np
import time
import os


from BagOfWords import BoW
import transform_image
import logging
from dataloader import LandmarksDataLoader
from utils import read_image
from transform_image import FeatureExtractor
from visualization import plot_histogram, visualize_image_with_histogram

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

    # общие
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


def run_train(args) -> None:
    """1. Загрузить trainval через DataLoader
        2. Извлечь дескрипторы (уже есть extract_descriptors_for_dataset)
        3. Создать BoW
        4. build_vocabulary(descriptor_list) — словарь
        5. calculate_histograms(descriptor_list) — гистограммы
        6. train(histograms, labels) — классификатор
        7. save_model(model_path)

    Args:
        args (_type_): _description_
    """

    # загружаем пути к картинкам датасета и их разметку
    loader = LandmarksDataLoader(args.data_root, args.sources)
    paths, labels = loader.load("trainval")
    logger.info("Тренировочная выборка: %d изображений, %d классов",
                len(paths), len(loader.class_names))

    # создание экстрактора
    extractor = FeatureExtractor.create(args.extractor)


    # собираем дескрипторы всех картинок
    descriptor_list = extract_descriptors_for_dataset(extractor, paths)
    paths, labels = descriptor_list.load("trainval")
    logger.info("Тренировочная выборка: %d изображений, %d классов",
                len(paths), len(descriptor_list.class_names))
    
    # создание объекта BoW
    bow = BoW(
        extractor=args.extractor,
        vocab_size=args.vocab_size,
        max_descriptors=args.max_descriptors,
        classifier=args.classifier,
        random_state=args.random_state,
    )

    # словарь
    logger.info("Построение словаря (K=%d)...", args.vocab_size)
    start = time.perf_counter()
    bow.build_vocabulary(descriptor_list) # строим словарь визуальных слов
    logger.info("Словарь построен за %.1f с", time.perf_counter() - start)

    # гистограммы
    logger.info("Вычисление гистограмм...")
    start = time.perf_counter()
    histograms = bow.calculate_histograms(descriptor_list)
    logger.info("Гистограммы готовы за %.1f с", time.perf_counter() - start)

    # обучение классификатора
    logger.info("Обучение классификатора %r...", args.classifier)
    start = time.perf_counter()
    bow.train(histograms, labels)
    logger.info("Классификатор обучен за %.1f с", time.perf_counter() - start)

    # сохранение
    model_path = args.model_path or default_model_path(args)
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    bow.save_model(model_path)
    logger.info("Модель сохранена: %s", model_path)


def run_test(args) -> None:
    """Оценивает точность модели на тестовой выборке.

    :param args: namespace из argparse (model_path, data_root, sources, output_dir).
    """
    # загрузка модели
    model_path = args.model_path or default_model_path(args)
    if not os.path.isfile(model_path):
        raise FileNotFoundError(
            f"Модель не найдена: {model_path}. "
            f"Сначала обучите: python main.py --mode train ..."
        )
    bow = BoW.load_model(model_path)
    logger.info("Модель загружена: %s (экстрактор %s, K=%d)",
                model_path, bow.extractor_name, bow.vocab_size)

    # загрузка тестовых данных
    loader = LandmarksDataLoader(args.data_root, args.sources)
    if loader.class_names != bow.class_names:
        raise ValueError(
            f"Классы датасета не совпадают с классами модели.\n"
            f"Датасет: {loader.class_names}\n"
            f"Модель:  {bow.class_names}"
        )
    paths, labels = loader.load("test")
    logger.info("Тестовая выборка: %d изображений, %d классов",
                len(paths), len(loader.class_names))

    # извлечение дескрипторов + гистограммы
    extractor = FeatureExtractor.create(bow.extractor_name)
    descriptor_list = extract_descriptors_for_dataset(extractor, paths)

    logger.info("Вычисление гистограмм...")
    histograms = bow.calculate_histograms(descriptor_list)

    # предсказание
    logger.info("Предсказание...")
    predictions = bow.predict(histograms)   # list[str] имён классов

    # accuracy
    labels_names = [loader.class_names[i] for i in labels]
    correct = sum(p == t for p, t in zip(predictions, labels_names))
    accuracy = correct / len(labels_names)
    logger.info("Точность (accuracy): %.4f (%d / %d)",
                accuracy, correct, len(labels_names))
    print(f"Accuracy: {accuracy:.4f}")

    # 6. accuracy по классам
    logger.info("Точность по классам:")
    for cls in loader.class_names:
        indices = [i for i, t in enumerate(labels_names) if t == cls]
        if not indices:
            continue
        cls_correct = sum(predictions[i] == cls for i in indices)
        cls_acc = cls_correct / len(indices)
        logger.info("  %-40s %.3f (%d изображений)", cls, cls_acc, len(indices))

    # CSV с предсказаниями
    os.makedirs(args.output_dir, exist_ok=True)
    model_tag = os.path.splitext(os.path.basename(model_path))[0]
    csv_path = os.path.join(args.output_dir, f"test_{model_tag}.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "true", "predicted", "correct"])
        for path, true, pred in zip(paths, labels_names, predictions):
            writer.writerow([os.path.relpath(path, args.data_root),
                             true, pred, int(true == pred)])
    logger.info("Результаты сохранены: %s", csv_path)


def run_predict(args) -> None:
    """Классифицирует одно изображение и визуализирует результат.

    :param args: namespace из argparse (model_path, image, output_dir).
    """
    # проверка аргумента
    if args.image is None:
        raise ValueError("Для режима predict необходимо указать --image")

    # загрузка модели
    model_path = args.model_path or default_model_path(args)
    if not os.path.isfile(model_path):
        raise FileNotFoundError(
            f"Модель не найдена: {model_path}. "
            f"Сначала обучите: python main.py --mode train ..."
        )
    bow = BoW.load_model(model_path)
    logger.info("Модель загружена: %s (экстрактор %s, K=%d)",
                model_path, bow.extractor_name, bow.vocab_size)

    # чтение картинки
    image = read_image(args.image)
    logger.info("Изображение: %s (%dx%d)", args.image, image.shape[1], image.shape[0])

    # дескрипторы и гистограмма
    extractor = FeatureExtractor.create(bow.extractor_name)
    keypoints, descriptors = extractor.detect_and_compute(image)
    logger.info("Найдено дескрипторов: %d", len(descriptors))

    if len(descriptors) == 0:
        logger.warning("На изображении не найдено ни одного дескриптора — "
                       "гистограмма будет нулевой")

    histogram = bow.calculate_histogram(descriptors)

    # предсказание
    predicted_class = bow.predict(histogram)
    print(f"Предсказанный класс: {predicted_class}")
    logger.info("Предсказанный класс: %s", predicted_class)

    # визуализация и сохранение
    os.makedirs(args.output_dir, exist_ok=True)
    image_tag = os.path.splitext(os.path.basename(args.image))[0]
    model_tag = os.path.splitext(os.path.basename(model_path))[0]

    histogram_path = os.path.join(args.output_dir, f"{image_tag}_{model_tag}_hist.png")
    combined_path = os.path.join(args.output_dir, f"{image_tag}_{model_tag}_result.png")

    plot_histogram(
        histogram,
        title=f"BoW-гистограмма ({bow.extractor_name}, K={bow.vocab_size})",
        save_path=histogram_path,
    )
    visualize_image_with_histogram(
        image,
        histogram,
        predicted_class=predicted_class,
        keypoints=keypoints,
        save_path=combined_path,
    )
    logger.info("Сохранено: %s, %s", histogram_path, combined_path)


def main():
    args = cli_argument_parser()
    
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    

    if args.mode == "train":
        run_train(args)
    elif args.mode == "test":
        run_test(args)
    elif args.mode == "predict":
        run_predict(args)


if __name__ == "__main__":
    import sys
    sys.exit(main()) 