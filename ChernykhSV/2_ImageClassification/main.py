import argparse # для command-line interface
import os
import cv2 as cv

import transform_image

def show_image(winname: str, image) -> None: # функция для отображения изображения в отдельном окне, winname - название окна, image - изображение
    cv.imshow(winname, image)
    cv.waitKey(0)
    cv.destroyAllWindows()

def read_image(input_path):
    if not input_path:
        raise ValueError("Путь пустой")
    image = cv.imread(input_path) # функция для чтения изображения из файла, возвращает None если не удалось прочитать
    if image is None:
        raise FileNotFoundError(f"Не удалось прочитать файл: {input_path}")
    return image




def cli_argument_parser():
    parser = argparse.ArgumentParser(prog = "CompVisionLab2", description="Классификатор определяющий достопримечательности - описание короткое", epilog="Описание длинное",add_help=True)
    
    parser.add_argument("-m", "--mode", required=True, choices=["train", "test", "predict"], help="train – обучение модели на наборе данных. test – " \
    "тестирование классификатора на тестовой выборке. predict – классификация одного изображения с возможностью визуализации BoW-гистограммы.")

    
    parser.add_argument("-i", "--input", required=True , help="Путь к картинке (test) / датасету (train)")
    parser.add_argument("-o", "--output", help="Путь, куда сохранить результаты выполнения программы (классифиактор, изображение? )")



    args = parser.parse_args()

    return args.mode, args.input, args.output

def main():
    mode, input_args, output_args = cli_argument_parser() 


    print(mode, input_args, output_args)


if __name__ == "__main__":
    import sys
    sys.exit(main()) 