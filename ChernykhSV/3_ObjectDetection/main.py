

import argparse

def cli_parse_argument():
    parser = argparse.ArgumentParser(description="Парсер аргументов командной строки")
    parser.add_argument("--mode", type=str, choices=["test", "validation"], required=True, help="Режим работы: test - запуск модели детектирования на одиночном изображении / видео / последовательности изображений\\" \
        "validation - запуск модели на последовательности изображений или кадрах видеопотока, вычисление метрик качества TPR и FDR посредством сравнения с загруженной разметкой объектов.")

    # выбор модели детектирования

    parser.add_argument("--path-to-markers", type=str, help="Путь к файлу с разметкой объектов для вычисления метрик качества TPR и FDR")
    parser.add_argument("--path-to-weights", type=str, help="Путь к весам модели детектирования") # скорее всего выродится, если указывать какую модель выбрать?
    parser.add_argument("--path-to-photo", type=str, help="Путь к изображению для детектирования объектов")
    parser.add_argument("--path-to-video", type=str, help="Путь к видео для детектирования объектов")
    parser.add_argument("--input", type=str, help="Путь к датасету")
    return parser.parse_args()

def main():
    args = cli_parse_argument()
    pass

if __name__ == "__main__":
    import sys
    sys.exit(main())
    

