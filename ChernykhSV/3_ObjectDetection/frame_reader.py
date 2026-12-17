from abc import ABC, abstractmethod
import os

import numpy as np
import cv2

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp")


class FrameReader(ABC):

    @abstractmethod
    def read_frame(self):
        pass



class ImageReader(FrameReader):

    def __init__(self, image_path:str) -> None:
        self.image_path = image_path
        if not self.image_path.lower().endswith(tuple(IMAGE_EXTENSIONS)):
            raise ValueError(f"Файл {self.image_path} не является изображением")

    def read_frame(self) -> np.ndarray:

        if not os.path.exists(self.image_path):
            raise FileNotFoundError(f"Файл {self.image_path} не найден")
        image = cv2.imread(self.image_path)
        if image is None:
            raise ValueError(f"Не удалось прочитать изображение из файла {self.image_path}")
        return image

class VideoReader(FrameReader):

    def __init__(self, video_path:str) -> None:
        self.video_path = video_path
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Файл {video_path} не найден")
        self.cap = cv2.VideoCapture(video_path) # объект для захвата видеофайла
        if not self.cap.isOpened():
            raise ValueError(f"Не удалось открыть видеофайл {video_path}")

    def read_frame(self) -> np.ndarray:
        ret, frame = self.cap.read()
        if not ret:
            raise ValueError(f"Не удалось прочитать кадр из видеофайла {self.video_path}")
        return frame

    def release(self):
        self.cap.release()

class ImageSequenceReader(FrameReader):

    def __init__(self, folder_path: str) -> None:
        self.folder_path = folder_path
        self.image_files = []
        for f in os.listdir(folder_path):
            if f.lower().endswith(IMAGE_EXTENSIONS):
                full_path = os.path.join(folder_path, f)
                self.image_files.append(full_path)
        self.index = 0

    def read_frame(self) -> np.ndarray:
        """Читаем очередное изображение из видеопотока

        Raises:
            ValueError: если все изображения в папке были прочитаны или не удалось прочитать изображение из файла
            ValueError: если изображение не удалось прочитать из файла

        Returns:
            np.ndarray: изображение в формате numpy.ndarray
        """
        if self.index >= len(self.image_files):
            raise ValueError(f"Все изображения в папке {self.folder_path} были прочитаны")
        image_path = self.image_files[self.index]
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Не удалось прочитать изображение из файла {image_path}")
        self.index += 1
        return image