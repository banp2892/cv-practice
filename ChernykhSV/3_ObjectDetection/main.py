

import argparse

def cli_parse_argument():
    parser = argparse.ArgumentParser(description="Парсер аргументов командной строки")
    parser.add_argument("--mode", type=str, choices=["test", "validation"], required=True, help="Режим работы: test - запуск модели детектирования на одиночном изображении / видео / последовательности изображений" \
        "validation - запуск модели на последовательности изображений или кадрах видеопотока, вычисление метрик качества TPR и FDR посредством сравнения с загруженной разметкой объектов.")

    # выбор модели детектирования

    # пути к файлам
    parser.add_argument("--path-to-markers", type=str, help="Путь к файлу с разметкой объектов для вычисления метрик качества TPR и FDR")
    parser.add_argument("--path-to-weights", type=str, help="Путь к весам модели детектирования") # скорее всего выродится, если указывать какую модель выбрать?
    parser.add_argument("--input", type=str, help="Путь к фото или видео или к папке с последовательностью изображений для детектирования объектов") 
    parser.add_argument("--output", type=str, help="Путь к папке для сохранения результатов детектирования объектов (по умолчанию ./output)")

    # пороги уверенности детектирования объектов
    parser.add_argument("--confidence-threshold", type=float, default=0.5, help="Порог уверенности детектирования объектов (по умолчанию 0.5), чем больше значение, тем меньше ложных срабатываний, но больше пропусков объектов")
    parser.add_argument("--nms-threshold", type=float, default=0.4, help="Порог NMS (Non-Maximum Suppression) для удаления лишних детектов (по умолчанию 0.4), чем меньше значение, тем меньше ложных срабатываний, но больше пропусков объектов")
    parser.add_argument("--iou-threshold", type=float, default=0.5, help="Порог IoU (Intersection over Union) для вычисления метрик качества TPR и FDR (по умолчанию 0.5), чем больше значение, тем меньше ложных срабатываний, но больше пропусков объектов")

    return parser.parse_args()

def main():
    args = cli_parse_argument()
    pass

if __name__ == "__main__":
    import sys
    sys.exit(main())
    

