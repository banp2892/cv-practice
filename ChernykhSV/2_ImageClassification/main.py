"""Основной файл запуска программы."""

import argparse
import csv

import cv2
import joblib # для command-line interface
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
    file_name = f"{args.extractor}_{args.classifier}_k{args.vocab_size}.joblib"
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
                    choices=["sift", "kaze", "resnet50", "mobilenet_v3",
                             "convnext_b", "eva02"],
                    help="Метод извлечения дескрипторов")
    parser.add_argument("--device", default="auto",
                        choices=["auto", "cuda", "cpu"],
                        help="Устройство для CNN-экстракторов "
                             "(auto: cuda если доступно, иначе cpu). "
                             "SIFT/KAZE всегда на CPU")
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
    parser.add_argument("--output-dir", "-o", default="predict_results",
                        help="Куда сохранять PNG/CSV (predict, test)")

    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])

    return parser.parse_args()



#MAX_SIDE = 800

def extract_descriptors_for_dataset(extractor, paths: list[str]) -> list[np.ndarray]:
    # Извлекает дескрипторы из всех изображений наборов

    total_path = len(paths)
    descriptor_list = []
    start_time = time.perf_counter()
    # проходимся по всем путям ведущим к фотографмиям и собираем дескрипторы из них
    for i, path in enumerate(paths):
        try:
            image = read_image(path)

            # h, w = image.shape[:2] # @todo убрать уменьшение картинок, если accuracy страдает?
            # if max(h, w) > MAX_SIDE:
            #     scale = MAX_SIDE / max(h, w)
            #     image = cv2.resize(image, (int(w * scale), int(h * scale)))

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
    #extractor = FeatureExtractor.create(args.extractor)

    # собираем дескрипторы всех картинок
    #descriptor_list = extract_descriptors_for_dataset(extractor, paths)
    #extractor = FeatureExtractor.create(args.extractor)
    extractor = _create_extractor(args.extractor, args.device) # RocM для запуска на видеокарте
    if hasattr(extractor, "_device"):
        logger.info("Экстрактор на устройстве: %s", extractor._device)
    descriptor_list = load_or_extract_descriptors(
        extractor, args.extractor, "trainval", paths)
    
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
    labels_names = [loader.class_names[i] for i in labels] # извлекаем имена классов
    bow.train(histograms, labels_names)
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
    logger.info("Модель загружена: %s (экстрактор %s, классификатор %s, K=%d)",
                model_path, bow.extractor_name, bow.classifier_name, bow.vocab_size)

    # загрузка тестовых данных
    loader = LandmarksDataLoader(args.data_root, args.sources)
    if loader.class_names != bow._class_names:
        raise ValueError(
            f"Классы датасета не совпадают с классами модели.\n"
            f"Датасет: {loader.class_names}\n"
            f"Модель:  {bow._class_names}"
        )
    paths, labels = loader.load("test")
    logger.info("Тестовая выборка: %d изображений, %d классов",
                len(paths), len(loader.class_names))

    # извлечение дескрипторов + гистограммы 
    #extractor = FeatureExtractor.create(bow.extractor_name) # @todo раскоментировать и удалить две строчки снизу
    #descriptor_list = extract_descriptors_for_dataset(extractor, paths)
    #extractor = FeatureExtractor.create(bow.extractor_name)
    extractor = _create_extractor(bow.extractor_name, args.device) # @RocM для запуске на видеокарте
    descriptor_list = load_or_extract_descriptors(
        extractor, bow.extractor_name, "test", paths)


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

    # accuracy по классам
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
    csv_path = _unique_path(os.path.join(args.output_dir, f"test_{model_tag}.csv"))
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "true", "predicted", "correct"])
        for path, true, pred in zip(paths, labels_names, predictions):
            writer.writerow([os.path.relpath(path, args.data_root),
                             true, pred, int(true == pred)])
    logger.info("Результаты сохранены: %s", csv_path)

    # Отчёт в текстовый файл (accuracy + per-class) # @todo переделать эту функцию, или убрать совсем, она является отладочной
    report_path = _unique_path(os.path.join(args.output_dir, f"test_{model_tag}_report.txt"))
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"Модель:        {model_path}\n")
        f.write(f"Экстрактор:    {bow.extractor_name}\n")
        f.write(f"Классификатор: {bow.classifier_name}\n")
        f.write(f"K (словарь):   {bow.vocab_size}\n")
        f.write(f"Тест:          {len(paths)} изображений, {len(loader.class_names)} классов\n")
        f.write(f"\n{'Accuracy:':<15} {accuracy:.4f}  ({correct} / {len(labels_names)})\n")
        f.write("\nТочность по классам:\n")
        for cls in loader.class_names:
            indices = [i for i, t in enumerate(labels_names) if t == cls]
            if not indices:
                continue
            cls_correct = sum(predictions[i] == cls for i in indices)
            cls_acc = cls_correct / len(indices)
            f.write(f"  {cls:<42} {cls_acc:.3f}  ({len(indices)} изображений)\n")
    logger.info("Отчёт сохранён: %s", report_path)



def _unique_path(path: str) -> str: #@todo убрать эту функцию в последнем реквесте
    """Возвращает уникальный путь: если файл существует, добавляет _1, _2, ...

    :param path: желаемый путь к файлу.
    :return: путь, которого ещё нет на диске.
    """
    if not os.path.exists(path):
        return path

    base, ext = os.path.splitext(path)
    counter = 1
    while os.path.exists(f"{base}_{counter}{ext}"):
        counter += 1
    return f"{base}_{counter}{ext}"


CACHE_DIR = os.path.join(SCRIPT_DIR, "cache") #@todo удалить, если не помогло



def default_cache_path(extractor_name: str, split: str, max_side: int = 800) -> str:
    return os.path.join(CACHE_DIR, f"{extractor_name}_{split}_m{max_side}.joblib")

def load_or_extract_descriptors(extractor, extractor_name: str, split: str,
                                 paths: list[str]) -> list[np.ndarray]:
    """Извлекает дескрипторы с кэшированием.

    Если кэш существует и соответствует путям — загружает из файла.
    Иначе — извлекает и сохраняет в кэш.

    :param extractor: объект FeatureExtractor.
    :param extractor_name: имя ("sift", "kaze", ...).
    :param split: "trainval" или "test".
    :param paths: список путей к изображениям.
    :return: список матриц дескрипторов (N_i, D).
    """
    cache_path = default_cache_path(extractor_name, split)

    # 1. Проверяем: файл кэша существует?
    if os.path.isfile(cache_path):
        logger.info("Кэш найден: %s", cache_path)
        cached = joblib.load(cache_path)

        # 2. Совпадает ли набор путей?
        if cached["paths"] == paths:
            logger.info(
                "✅ Загрузка из кэша: %s (%d изображений)",
                cache_path, len(paths),
            )
            return cached["descriptors"]

        # 3. Не совпадает — пересчёт
        logger.warning(
            "⚠️  Кэш устарел (пути не совпадают): было %d, стало %d — пересчёт",
            len(cached["paths"]), len(paths),
        )
    else:
        # 4. Файла нет — первый запуск
        logger.info("💾 Кэш не найден: %s — извлекаем дескрипторы с нуля",
                    cache_path)

    # 5. Извлекаем заново
    descriptor_list = extract_descriptors_for_dataset(extractor, paths)

    # 6. Сохраняем в кэш
    os.makedirs(CACHE_DIR, exist_ok=True)
    joblib.dump({"paths": paths, "descriptors": descriptor_list},
                cache_path, compress=3)
    logger.info(
        "💾 Дескрипторы сохранены в кэш: %s (%d изображений, %.1f МБ)",
        cache_path, len(paths), os.path.getsize(cache_path) / 1e6,
    )
    return descriptor_list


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
    #extractor = FeatureExtractor.create(bow.extractor_name
    extractor = _create_extractor(bow.extractor_name, args.device)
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
        keypoints=None, # @todo поменять на keypoints. с ними появляются кружки на изображениях картинки
        save_path=combined_path,
    )
    logger.info("Сохранено: %s, %s", histogram_path, combined_path)


def _create_extractor(name: str, device: str = "auto") -> FeatureExtractor:
    """Создаёт экстрактор, передавая device только CNN-моделям.

    SIFT/KAZE не принимают device — они на CPU (OpenCV).
    CNN (resnet50, mobilenet_v3, convnext_b, eva02) — принимают.
    """
    cnn_extractors = {"resnet50", "mobilenet_v3", "convnext_b", "eva02"}
    if name in cnn_extractors:
        logger.info("Создание %s на устройстве %s", name, device)
        return FeatureExtractor.create(name, device=device)
    return FeatureExtractor.create(name)

def main():
    args = cli_argument_parser()
    
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    import torch
    logger.info(
        "PyTorch: %s, HIP: %s, CUDA/ROCm доступно: %s",
        torch.__version__,
        getattr(torch.version, "hip", None),
        torch.cuda.is_available(),
    )
    if torch.cuda.is_available():
        logger.info("GPU: %s", torch.cuda.get_device_name(0))
    

    if args.mode == "train":
        run_train(args)
    elif args.mode == "test":
        run_test(args)
    elif args.mode == "predict":
        run_predict(args)


if __name__ == "__main__":
    import sys
    sys.exit(main()) 