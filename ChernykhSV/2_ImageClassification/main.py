"""Основной файл запуска программы."""
import argparse # для command-line interface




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