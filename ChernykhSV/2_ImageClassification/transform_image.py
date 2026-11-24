from abc import ABC,  abstractmethod
import cv2
import numpy as np

import torch
from torchvision.models import (
    MobileNet_V3_Large_Weights,
    ResNet50_Weights,
    mobilenet_v3_large,
    resnet50,
)
from torchvision.models.feature_extraction import create_feature_extractor

class FeatureExtractor(ABC):

    @abstractmethod
    def detect_and_compute():
        return

    @classmethod
    def create(cls, method_name: str, **kwargs) -> "FeatureExtractor":
        """Создаем класс по названию.

        Args:
            method_name (str): имя класса, который мы хотим создать.

        Raises:
            ValueError: если имя класса не совпадает с допустимыми именами.

        Returns:
            FeatureExtractor: выызвает конструктор класса и создает экземпляр с параметрами (**kwards), возвращает готовый объект класса.
        """
        lower_method_name = method_name.lower() # переводим строку в нижний регистр
        list_of_method = {
            "sift": SIFTExtractor,
            "kaze": KAZEExtractor,
            "resnet50": ResNet50Extractor,
            "mobilenet_v3": MobileNetV3Extractor
        }
        if lower_method_name not in list_of_method:
            available = ", ".join(list_of_method.keys())
            raise ValueError(f"{lower_method_name} - таког метода нет, доступны лишь: {available}")
        return list_of_method[lower_method_name](**kwargs)


class ClassicalExtractor(FeatureExtractor, ABC): # для извлечения дескрипторов с использованием классических моделей

    @classmethod
    def _image_to_gray(cls, img: np.ndarray) -> np.ndarray:
        if img.ndim == 2: return img
        _gray_image = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return _gray_image


class CnnExtractorBase(FeatureExtractor, ABC): # для извлечения дескрипторов с CNN моделей

    def __init__(self, device: str = "cpu", size_image: tuple[int, int] = (224, 224)):
        self._device = device
        self._size_image = size_image #@todo сделать проверку на размер изображения, чтобы он был кратен 32, так как CNN модели требуют фиксированный размер входного изображения
        self._model = self._build_model().to(self._device).eval() # создаем модель и переводим ее в режим оценки, чтобы отключить обучение и градиенты

    @abstractmethod
    def _build_model(self):
        pass

    def _normalize(self, img: np.ndarray) -> torch.Tensor:
        """ Нормализует изображение и преобразует его в тензор, который можно передавать в модель.

        Returns:
            _type_: Тензор, который можно передавать в модель.
        """

        resized_img = cv2.resize(img, self._size_image, interpolation=cv2.INTER_CUBIC) # изменяем размер изображения на 224x224, так как CNN модели требуют фиксированный размер входного изображения
        blob = cv2.dnn.blobFromImage(
            resized_img,
            scalefactor=1.0/255, # нормализуем изображение, чтобы значения пикселей были в диапазоне [0, 1]
            size=self._size_image, # размер изображения, который требуется для CNN моделей
            mean=(0.485, 0.456, 0.406), # среднее значение по цветам
            std=(0.229, 0.224, 0.225), # стандартное отклонение по цветам
            swapRB=True, # меняем порядок каналов с BGR на RGB
            crop=False, # не обрезаем изображение, оставляем его целиком
        )
        return torch.from_numpy(blob).to(self._device) # возвращаем тензор, который можно передавать в модель

    def detect_and_compute(self, img: np.ndarray) -> tuple[list, np.ndarray]:

        if img is None:
            raise ValueError("Изображение не может быть None")

        normalized_img = self._normalize(img)
        feature_map = self._model(normalized_img) # передаем изображение в модель и получаем карту признаков (1, C, H, W), где C - количество каналов, H - высота, W - ширина

        if feature_map.ndim != 4:
            raise ValueError(f"Ожидается 4-мерный тензор, получен {feature_map.ndim}-мерный тензор")

        
        channel = feature_map.shape[1] # количество каналов в карте признаков
        descriptors = feature_map[0].permute(1,2,0).reshape(-1, channel) # меняем порядок осей с (C, H, W) на (H, W, C) и преобразуем в двумерный массив (N, C), где N - количество точек, C - количество каналов
        descriptors = descriptors.cpu().numpy().astype(np.float32) # переводим тензор в numpy массив и меняем тип данных на float32

        
        




    
    


class SIFTExtractor(ClassicalExtractor): # Извлекает визуальные признаки SIFT (масштабно-инвариантные признаки)
    def __init__(self, nfeatures: int = 0, contrast_threshold: float = 0.04):
        # nfeatures - количество особых точек с одного изображения 
        # contrast_threshold - насколько контрастной должна быть область
        self._nfeatures = nfeatures
        self._contrast_threshold = contrast_threshold
        self._sift = cv2.SIFT_create(nfeatures=nfeatures, contrastThreshold=contrast_threshold) # создали объект SIFT, чтобы прередавать в него изображения

    def detect_and_compute(self, img: np.ndarray) -> tuple[list, np.ndarray]:
        """
        Используя SIFT вычисляет дескрипторы изображени.

        Args:
            img (np.ndarray): входное изображение, gray или BGR формат.

        Returns:
            tuple[list, np.ndarray]: кортеж из списка точек и дескрипторов (N,128), 128 float32 чисел.
        """
        

        gray = self._image_to_gray(img)
        keypoints, descriptors = self._sift.detectAndCompute(gray, None)

        if descriptors is None:
            descriptors = np.empty((0, 128), dtype=np.float32)


        return keypoints, descriptors
        
class KAZEExtractor(ClassicalExtractor):
    def __init__(self):    
        self._kaze = cv2.KAZE_create() # создали объект KAZE, чтобы прередавать в него изображения

    def detect_and_compute(self, img: np.ndarray) -> tuple[list, np.ndarray]:
        """
        Используя KAZE вычисляет дексрипторы ключевых точек на изображении.

        Args:
            img (np.ndarray): входное изображение.

        Returns:
            tuple[list, np.ndarray]: кортеж из списка точек и дескрипторов float64 (N,64) 64 float32 чисел. Eсли точек нет, то дескриптор пустой.
        """
        gray = self._image_to_gray(img)
        keypoints, descriptors = self._kaze.detectAndCompute(gray, None)

        if descriptors is None:
            descriptors = np.empty((0,64), dtype=np.float32)

        return keypoints, descriptors


class ResNet50Extractor(CnnExtractorBase):
    pass

class MobileNetV3Extractor(CnnExtractorBase):
    pass
        
        
