"""Вспомогательные функции, используемые другими классами."""
import os
import cv2 as cv

import transform_image


IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")

def show_image(winname: str, image) -> None: # функция для отображения изображения в отдельном окне, winname - название окна, image - изображение
    cv.imshow(winname, image)
    cv.waitKey(0)
    cv.destroyAllWindows()

def read_image(input_path: str):
    if not input_path:
        raise ValueError("Путь пустой")
    image = cv.imread(input_path) # функция для чтения изображения из файла, возвращает None если не удалось прочитать
    if image is None:
        raise FileNotFoundError(f"Не удалось прочитать файл: {input_path}")
    return image


def is_file_image(path_to_file: str) -> bool:
    """Проверяет по имени файла его расширение, если оно совпадает со списком IMAGE_EXTENSIONS, то True, иначе False.

    Args:
        path_to_file (str): путь к файлу.

    Returns:
        bool: True - если это изображение известного расширения (из кортежа IMAGE_EXTENSIONS), False - иначе.
    """
    ext = os.path.splitext(path_to_file)[1].lower() # берем разрешение ~ [1], и переводим его в нижний регистр ~ .lower()
    return ext in IMAGE_EXTENSIONS

def list_image_files(path_to_dir: str) -> list[str]:
    """Находит по заданному пути все файлы-изображения и возвращает список из путей к ним.

    Args:
        path_to_dir (str): путь к папке, где нужно искать изображения.

    Returns:
        list[str]: список из путей к изображениям.
    """
    paths = []
    for file in sorted(os.listdir(path_to_dir)):
        path_to_image = os.path.join(path_to_dir, file)
        if os.path.isfile(path_to_image) and is_file_image(path_to_image):
            paths.append(path_to_image)
    return paths