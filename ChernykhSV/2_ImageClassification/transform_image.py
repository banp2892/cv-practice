"""Извлечение дескрипторов из изображений и из моделей."""

from abc import ABC,  abstractmethod
import cv2
import numpy as np
import logging


import torch
from torchvision.models import (
    MobileNet_V3_Large_Weights,
    ResNet50_Weights,
    mobilenet_v3_large,
    resnet50,
    ConvNeXt_Base_Weights,
    convnext_base
)
from torchvision.models.feature_extraction import create_feature_extractor

import timm # @todo нужно pip install timm
from PIL import Image

logger = logging.getLogger(__name__)


class FeatureExtractor(ABC):

    @abstractmethod
    def detect_and_compute(self):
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
            "mobilenet_v3": MobileNetV3Extractor,
            "convnext_b": ConvNeXtBaseExtractor,
            "eva02": EVA02Extractor,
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

    def __init__(self, device="auto", size_image=(224, 224)):
        if size_image[0] % 32 or size_image[1] % 32:
            raise ValueError(f"size_image должен быть кратен 32, получено {size_image}")
        self._device = self._choosing_device(device)
        self._size_image = size_image
        self._model = self._build_model().to(self._device).eval()
        self._descriptors_size = None
        
    @staticmethod
    def _choosing_device(device: str) -> torch.device:
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        elif device.startswith("cuda") and not torch.cuda.is_available():
            logger.warning("CUDA недоступна, используется CPU")
            device = "cpu"
        return torch.device(device)



    @abstractmethod
    def _build_model(self):
        pass

    @property
    def descriptor_size(self) -> int:
        if self._descriptors_size is None: # если дексрипторы еще не были созданы, прогоняем всю процедуру на нулевых данных
            dummy = np.zeros((self._size_image[1], self._size_image[0], 3), dtype=np.uint8)
            self.detect_and_compute(dummy)
        return self._descriptors_size

    def _normalize(self, img: np.ndarray) -> torch.Tensor:
        """ Нормализует изображение и преобразует его в тензор, который можно передавать в модель.

        Returns:
            _type_: Тензор, который можно передавать в модель.
        """
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

        resized_img = cv2.resize(img, self._size_image, interpolation=cv2.INTER_CUBIC) # изменяем размер изображения на 224x224, так как CNN модели требуют фиксированный размер входного изображения
        blob = cv2.dnn.blobFromImage(
            resized_img,
            scalefactor=1.0 / 255,
            size=self._size_image,
            swapRB=True,
            crop=False,
        )


        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
        blob = (blob - mean) / std
        return torch.from_numpy(blob).to(self._device) # возвращаем тензор, который можно передавать в модель

    def detect_and_compute(self, img: np.ndarray) -> tuple[list, np.ndarray]:

        if img is None:
            raise ValueError("Изображение не может быть None")

        normalized_img = self._normalize(img)
        with torch.inference_mode():
            feature_map = self._model(normalized_img) # передаем изображение в модель и получаем карту признаков (1, C, H, W), где C - количество каналов, H - высота, W - ширина

        if feature_map.ndim != 4:
            raise ValueError(f"Ожидается 4-мерный тензор, получен {feature_map.ndim}-мерный тензор")

        
        channel = feature_map.shape[1] # количество каналов в карте признаков
        descriptors = feature_map[0].permute(1,2,0).reshape(-1, channel) # меняем порядок осей с (C, H, W) на (H, W, C) и преобразуем в двумерный массив (N, C), где N - количество точек, C - количество каналов
        descriptors = descriptors.cpu().numpy().astype(np.float32, copy = False) # переводим тензор в numpy массив и меняем тип данных на float32


        # нормируем для k-means
        row_norms = np.linalg.norm(descriptors, axis=1, keepdims=True) + 1e-07 # считаем норму по каждой строке axis = 1  # @todo убрали нормализацию для convnext
        descriptors = descriptors / row_norms # нормируем дескрипторы, они представляют единичную сферу 2049 мерную)

        self._descriptors_size = channel

        # создание синтетических keypoints
        h, w = img.shape[:2]
        fh, fw = feature_map.shape[2], feature_map.shape[3]
        scale_h, scale_w = h/fh, w/fw

        keypoints = [] # по одной точке в центре каждой ячейки на исходном изображении 
        for i in range(fh):
            for j in range(fw):
                x = (j + 0.5) * scale_w
                y = (i + 0.5) * scale_h
                size = min(scale_w, scale_h)
                kp = cv2.KeyPoint(x, y, size)
                keypoints.append(kp)

        return keypoints, descriptors


        
    


class SIFTExtractor(ClassicalExtractor): # Извлекает визуальные признаки SIFT (масштабно-инвариантные признаки)
    def __init__(self, nfeatures: int = 0, contrast_threshold: float = 0.04):
        # nfeatures - количество особых точек с одного изображения 
        # contrast_threshold - насколько контрастной должна быть область
        self._nfeatures = nfeatures
        self._contrast_threshold = contrast_threshold
        self._sift = cv2.SIFT_create(nfeatures=nfeatures, contrastThreshold=contrast_threshold) # создали объект SIFT, чтобы прередавать в него изображения

    def detect_and_compute(self, img: np.ndarray) -> tuple[list, np.ndarray]:
        """
        Используя SIFT вычисляет дескрипторы изображения. 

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
    def _build_model(self):
        base = resnet50(weights=ResNet50_Weights.DEFAULT)
        return torch.nn.Sequential(
            base.conv1, base.bn1, base.relu, base.maxpool,
            base.layer1, base.layer2, base.layer3, base.layer4,
        )

class MobileNetV3Extractor(CnnExtractorBase):
    def _build_model(self):
        base = mobilenet_v3_large(weights=MobileNet_V3_Large_Weights.DEFAULT)
        return base.features
        
        
class ConvNeXtBaseExtractor(CnnExtractorBase):
    """ConvNeXt-Base (ImageNet-1K), признаки с features (7×7×1024)."""

    name = "convnext_b"

    def _build_model(self):
        base = convnext_base(weights=ConvNeXt_Base_Weights.IMAGENET1K_V1)
        return base.features


class EVA02Extractor(FeatureExtractor):
    """EVA-02 Base (ViT, patch 14, 448×448), патч-токены как дескрипторы."""

    name = "eva02"

    def __init__(self, input_size: int = 448, device: str = "auto"):
        self.input_size = input_size
        self._device = CnnExtractorBase._choosing_device(device)

        self._model = timm.create_model(
            "eva02_base_patch14_448.mim_in22k_ft_in22k_in1k",
            pretrained=True,
            num_classes=0,
        ).eval().to(self._device).requires_grad_(False)

        data_config = timm.data.resolve_model_data_config(self._model)
        self._transform = timm.data.create_transform(
            **data_config, is_training=False
        )

    def detect_and_compute(self, img: np.ndarray) -> tuple[list, np.ndarray]:
        if img is None:
            raise ValueError("EVA02Extractor: получено None")

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        tensor = self._transform(pil).unsqueeze(0).to(self._device)

        with torch.inference_mode():
            features = self._model.forward_features(tensor)
            descriptors = features[:, 1:, :][0].cpu().numpy().astype(np.float32)

        descriptors /= np.linalg.norm(descriptors, axis=1, keepdims=True) + 1e-7

        grid = self.input_size // 14
        h, w = img.shape[:2]
        cw, ch = w / grid, h / grid
        keypoints = [
            cv2.KeyPoint((j + 0.5) * cw, (i + 0.5) * ch, min(cw, ch))
            for i in range(grid) for j in range(grid)
        ]

        return keypoints, descriptors