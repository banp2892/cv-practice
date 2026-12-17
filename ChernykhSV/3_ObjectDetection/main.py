import argparse
import os
import sys
import cv2

from model_wrapper import ACCESS_MODEL_NAME, create_model


def cli_parse_argument():
    parser = argparse.ArgumentParser(description="Парсер аргументов командной строки")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["test", "validation"],
        required=True,
        help="Режим работы: test или validation",
    )

    parser.add_argument(
        "--model",
        type=str,
        choices=["yolo", "rtdetr", "model3"], # @todo дописать имена моделей
        default="yolo",
        help="Выбор модели детектирования",
    )

    # пути к файлам
    parser.add_argument("--path-to-markers", type=str, help="Путь к файлу с разметкой объектов")
    parser.add_argument("--input", type=str, required=True, help="Путь к фото, видео или папке с кадрами")
    parser.add_argument("--output", type=str, default="./output", help="Папка для сохранения результатов")

    # пороги
    parser.add_argument("--confidence-threshold", type=float, default=0.5, help="Порог уверенности")
    parser.add_argument("--nms-threshold", type=float, default=0.4, help="Порог NMS")
    parser.add_argument("--iou-threshold", type=float, default=0.5, help="Порог IoU")

    return parser.parse_args()


def draw_rectangles(image, detections):
    """рисует рамки и подписи на копии кадра."""
    result = image.copy()
    for det in detections:
        x1, y1, x2, y2 = det["box"]
        label = f'{det["class_name"]} {det["confidence"]:.2f}'
        cv2.rectangle(result, (x1, y1), (x2, y2), (40, 220, 40), 2)
        cv2.putText(
            result,
            label,
            (x1, max(y1 - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (40, 220, 40),
            2,
            cv2.LINE_AA,
        )
    return result


def main():
    args = cli_parse_argument()

    # создаём модель через фабрику
    model = create_model(
        model_name=args.model,
        conf_threshold=args.confidence_threshold,
        nms_threshold=args.nms_threshold,
    )

    if args.mode == "test":

        frame = cv2.imread(args.input)
        if frame is None:
            raise FileNotFoundError(f"Не удалось открыть изображение: {args.input}")

        detections = model.detect(frame)

        # выводим найденные рамки в консоль
        print(f"Найдено объектов: {len(detections)}")
        for det in detections:
            print(det)

        # рисуем рамки и сохраняем результат в папку --output
        os.makedirs(args.output, exist_ok=True)
        out_path = os.path.join(args.output, "result.jpg")
        annotated = draw_rectangles(frame, detections)
        cv2.imwrite(out_path, annotated)
        print(f"Результат сохранён в: {out_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())