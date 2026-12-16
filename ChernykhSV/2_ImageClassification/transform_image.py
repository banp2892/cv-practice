"""извлечение локальных и глубоких дескрипторов из изображений."""

from abc import ABC, abstractmethod
import logging

import cv2
import numpy as np
from PIL import Image
import timm
import torch
from torchvision.models import (
    MobileNet_V3_Large_Weights,
    ResNet50_Weights,
    mobilenet_v3_large,
    resnet50,
)
from torchvision.models.feature_extraction import create_feature_extractor

logger = logging.getLogger(__name__)


class FeatureExtractor(ABC):
    """базовый интерфейс для всех экстракторов признаков."""

    @abstractmethod
    def detect_and_compute(self, image: np.ndarray):
        """извлекает ключевые точки и матрицу дескрипторов из изображения.

        Args:
            image (np.ndarray): входное изображение.

        Returns:
            _type_: кортеж из ключевых точек и массива дескрипторов.
        """
        return

    @classmethod
    def create(cls, method_name: str, **kwargs) -> "FeatureExtractor":
        """создает экземпляр экстрактора признаков по его строковому имени.

        Args:
            method_name (str): название метода извлечения признаков.
            **kwargs: дополнительные аргументы, передаваемые в конструктор экстрактора.

        Raises:
            ValueError: если передано неподдерживаемое имя экстрактора.

        Returns:
            FeatureExtractor: инициализированный объект выбранного экстрактора.
        """

        # приводим имя к нижнему регистру для нечувствительности к регистру ввода
        lower_method_name = method_name.lower()

        # поддерживаемые классические и нейросетевые экстракторы
        list_of_method = {
            "sift": SIFTExtractor,
            "kaze": KAZEExtractor,
            "resnet50": ResNet50Extractor,
            "mobilenet_v3": MobileNetV3Extractor,
            "eva02": EVA02Extractor,
        }

        if lower_method_name not in list_of_method:
            available = ", ".join(list_of_method.keys())
            raise ValueError(
                f"{lower_method_name} - такого метода нет, доступны лишь: {available}"
            )

        # нужный класс экстрактора с переданными параметрами
        return list_of_method[lower_method_name](**kwargs)

class ClassicalExtractor(FeatureExtractor, ABC):
    """базовый класс для экстракторов на классических алгоритмах компьютерного зрения."""

    @classmethod
    def _image_to_gray(cls, img: np.ndarray) -> np.ndarray:
        """переводит изображение в оттенки серого, если оно не одноканальное.

        Args:
            img (np.ndarray): входное изображение в формате bgr или grayscale.

        Returns:
            np.ndarray: одноканальное изображение в оттенках серого.
        """

        # 2d-массив уже одноканальный, конвертация не требуется
        if img.ndim == 2:
            return img

        _gray_image = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return _gray_image


class CnnExtractorBase(FeatureExtractor, ABC):
    """базовый класс для сверточных экстракторов признаков на pytorch."""

    def __init__(self, device: str = "auto", size_image: tuple[int, int] = (224, 224)):
        """инициализирует устройство, целевой размер входа и модель экстрактора.

        Args:
            device (str): целевое устройство (auto, cpu, cuda или cuda:N).
            size_image (tuple[int, int]): размер входа (width, height), кратный 32.
        """

        # сверточные блоки понижают разрешение кратно 32, поэтому вход должен быть кратен 32
        if size_image[0] % 32 or size_image[1] % 32:
            raise ValueError(
                f"size_image должен быть кратен 32, получено {size_image}"
            )
        self._device = self._choosing_device(device)
        self._size_image = size_image
        self._model = self._build_model().to(self._device).eval()
        self._descriptors_size = None

    @staticmethod
    def _choosing_device(device: str) -> torch.device:
        """выбирает доступное устройство pytorch с учетом запрошенного режима.

        Args:
            device (str): строка устройства (auto, cpu, cuda и т.д.).

        Returns:
            torch.device: итоговое устройство для вычислений.
        """

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        elif device.startswith("cuda") and not torch.cuda.is_available():
            logger.warning("CUDA недоступна, используется CPU")
            device = "cpu"
        return torch.device(device)

    @abstractmethod
    def _build_model(self):
        """создает и возвращает backbone-модель для извлечения признаков."""
        pass

    @property
    def descriptor_size(self) -> int:
        """возвращает размерность одного вектора дескриптора.

        Returns:
            int: число признаков в одном дескрипторе.
        """

        # если размерность еще не известна, делаем прогон на нулевом изображении
        if self._descriptors_size is None:
            dummy = np.zeros(
                (self._size_image[1], self._size_image[0], 3), dtype=np.uint8
            )
            self.detect_and_compute(dummy)
        return self._descriptors_size

    def _normalize(self, img: np.ndarray) -> torch.Tensor:
        """нормализует изображение, приводит его к статистикам imagenet и преобразует в тензор для модели.

        Args:
            img (np.ndarray): входное изображение (grayscale, bgr или bgra).

        Returns:
            torch.Tensor: нормализованный тензор (с учетом mean и std imagenet) формы (1, 3, H, W)
                на целевом устройстве, где 1 - размер батча (одно изображение), 3 - число каналов (RGB),
                H - высота и W - ширина после приведения к размеру входа сети.
        """

        # приводим вход к 3-канальному bgr для единообразной предобработки
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

        # приводим изображение к фиксированному размеру входа сети
        resized_img = cv2.resize(
            img, self._size_image, interpolation=cv2.INTER_CUBIC
        )

        # масштабируем в [0, 1], меняем bgr на rgb и переводим в формат (N, C, H, W)
        blob = cv2.dnn.blobFromImage(
            resized_img,
            scalefactor=1.0 / 255,
            size=self._size_image,
            swapRB=True,
            crop=False,
        )

        # нормализуем по среднему и стандартному отклонению imagenet
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
        blob = (blob - mean) / std

        return torch.from_numpy(blob).to(self._device)

    def detect_and_compute(self, img: np.ndarray) -> tuple[list, np.ndarray]:
        """Извлекает плотную сетку признаков из карты активаций CNN и формирует keypoints.

        Args:
            img (np.ndarray): входное изображение.

        Raises:
            ValueError: если изображение равно None или выход модели не является 4D-тензором.

        Returns:
            tuple[list, np.ndarray]: список синтетических ключевых точек и массив дескрипторов (N, C).
        """
        if img is None:
            raise ValueError("Изображение не может быть None")

        # предобработка (resize, перевод в tensor, нормализация) и прогон через сеть
        normalized_img = self._normalize(img)
        with torch.inference_mode():
            feature_map = self._model(normalized_img)

        # ожидаем выход CNN в виде 4D-тензора: (батч, каналы, высота_карты, ширина_карты)
        if feature_map.ndim != 4:
            raise ValueError(
                f"Ожидается 4-мерный тензор, получен {feature_map.ndim}-мерный тензор"
            )

        # берём 1-е изображение из батча: (C, fh, fw) -> (fh, fw, C) -> матрица (fh*fw, C) на CPU
        channel = feature_map.shape[1]
        descriptors = feature_map[0].permute(1, 2, 0).reshape(-1, channel)
        descriptors = descriptors.cpu().numpy().astype(np.float32, copy=False)

        # приводим каждый вектор-дескриптор к единичной длине (L2-норма); 1e-07 защищает от деления на 0. Евклидова норма каждой строчки => одномерный массив из 49 чисел
        row_norms = np.linalg.norm(descriptors, axis=1, keepdims=True) + 1e-07
        descriptors = descriptors / row_norms # каждая строка (2048 чисел дескриптора) делится на свою норму (корень суммы квадратов элементов 2048-ми)

        # запоминаем длину одного дескриптора для последующих обращений к descriptor_size
        self._descriptors_size = channel

        # сколько пикселей исходного кадра приходится на одну ячейку карты признаков
        h, w = img.shape[:2]
        fh, fw = feature_map.shape[2], feature_map.shape[3]
        scale_h, scale_w = h / fh, w / fw

        # строим ключевую точку в центре каждой ячейки сетки (fh, fw) в координатах исходного кадра
        keypoints = []
        for i in range(fh):
            for j in range(fw):
                x = (j + 0.5) * scale_w
                y = (i + 0.5) * scale_h
                size = min(scale_w, scale_h)
                kp = cv2.KeyPoint(x, y, size)
                keypoints.append(kp)

        return keypoints, descriptors


        
    


class SIFTExtractor(ClassicalExtractor):
    """извлекает локальные дескрипторы sift с помощью opencv."""

    def __init__(self, nfeatures: int = 0, contrast_threshold: float = 0.04):
        """инициализирует детектор-дескриптор sift с заданными порогами отбора точек.

        Args:
            nfeatures (int): максимальное число лучших ключевых точек (0 - без лимита).
            contrast_threshold (float): порог контрастности для фильтрации слабых откликов.
        """

        self._nfeatures = nfeatures
        self._contrast_threshold = contrast_threshold
        # создаем экземпляр sift один раз и переиспользуем на всех изображениях
        self._sift = cv2.SIFT_create(
            nfeatures=nfeatures, contrastThreshold=contrast_threshold
        )

    def detect_and_compute(self, img: np.ndarray) -> tuple[list, np.ndarray]:
        """находит ключевые точки sift и вычисляет 128-мерные дескрипторы.

        Args:
            img (np.ndarray): входное изображение в формате grayscale или bgr.

        Returns:
            tuple[list, np.ndarray]: список ключевых точек и массив дескрипторов (N, 128) float32. N - число найденных точек.
        """

        # sift работает по одноканальному изображению в оттенках серого
        gray = self._image_to_gray(img)
        keypoints, descriptors = self._sift.detectAndCompute(gray, None)

        # при отсутствии особых точек возвращаем пустой массив заданной размерности
        if descriptors is None:
            descriptors = np.empty((0, 128), dtype=np.float32)

        return keypoints, descriptors
        
class KAZEExtractor(ClassicalExtractor):
    """извлекает локальные дескрипторы kaze с помощью opencv."""

    def __init__(self):
        """инициализирует детектор-дескриптор kaze с параметрами по умолчанию."""

        # создаем объект kaze один раз для повторного использования на всех кадрах
        self._kaze = cv2.KAZE_create()

    def detect_and_compute(self, img: np.ndarray) -> tuple[list, np.ndarray]:
        """находит ключевые точки kaze и вычисляет 64-мерные дескрипторы.

        Args:
            img (np.ndarray): входное изображение в формате grayscale или bgr.

        Returns:
            tuple[list, np.ndarray]: список ключевых точек и массив дескрипторов (N, 64) float32.
        """

        # kaze работает по одноканальному изображению в градациях серого
        gray = self._image_to_gray(img)
        keypoints, descriptors = self._kaze.detectAndCompute(gray, None)

        # при отсутствии ключевых точек возвращаем пустой массив заданной размерности
        if descriptors is None:
            descriptors = np.empty((0, 64), dtype=np.float32)

        return keypoints, descriptors


class ResNet50Extractor(CnnExtractorBase):
    """экстрактор признаков на базе resnet-50 с весами imagenet.

    принимает нормализованный батч изображений (B, 3, H, W) — по умолчанию
    224x224 - и возвращает карту признаков (B, 2048, H//32, W//32), то есть
    (B, 2048, 7, 7) при входе 224x224.
    """

    def _build_model(self):
        """возвращает последовательность слоев resnet-50 до layer4 без avgpool и fc.

        на входе ожидает тензор (B, 3, H, W); на выходе выдает 4d-карту признаков
        (B, 2048, fh, fw) с уменьшением пространственного разрешения в 32 раза.

        Returns:
            torch.nn.Module: усеченная модель resnet-50 для извлечения карт признаков.
        """
        base = resnet50(weights=ResNet50_Weights.DEFAULT)
        # отбрасываем avgpool и fc, чтобы сохранить карту признаков (B, 2048, fh, fw)
        return torch.nn.Sequential(
            base.conv1,
            base.bn1,
            base.relu,
            base.maxpool,
            base.layer1,
            base.layer2,
            base.layer3,
            base.layer4,
        )


class MobileNetV3Extractor(CnnExtractorBase):
    """экстрактор признаков на базе mobilenet_v3_large с весами imagenet.

    принимает нормализованный батч изображений (B, 3, H, W) — по умолчанию
    224x224 — и возвращает карту признаков (B, 960, H//32, W//32), то есть
    (B, 960, 7, 7) при входе 224x224.
    """

    def _build_model(self):
        """возвращает сверточный ствол features модели mobilenet_v3_large.

        на входе ожидает тензор (B, 3, H, W); на выходе выдает 4d-карту признаков
        (B, 960, fh, fw) с уменьшением пространственного разрешения в 32 раза.

        Returns:
            torch.nn.Module: модуль base.features без классификационной головы.
        """
        base = mobilenet_v3_large(weights=MobileNet_V3_Large_Weights.DEFAULT)
        # берем только блок features для получения карты признаков (B, 960, fh, fw)
        return base.features



class EVA02Extractor(FeatureExtractor):
    """экстрактор патч-токенов на базе модели eva-02 base из библиотеки timm.

    принимает изображение в формате bgr (h, w, 3), приводит к целевому размеру
    (по умолчанию 448x448), прогоняет через vision transformer и возвращает
    матрицу патч-токенов (grid*grid, 768) вместе с синтетическими keypoints.
    """

    name = "eva02"

    def __init__(self, input_size: int = 448, device: str = "auto"):
        """инициализирует модель eva-02 и препроцессинг для извлечения признаков.

        Args:
            input_size (int): целевой размер стороны входного изображения для модели.
            device (str): устройство для вычислений (auto, cpu, cuda или cuda:N).
        """

        self.input_size = input_size
        self._device = CnnExtractorBase._choosing_device(device)

        # загружаем предобученную модель без головы классификации (num_classes=0)
        self._model = (
            timm.create_model(
                "eva02_base_patch14_448.mim_in22k_ft_in22k_in1k",
                pretrained=True,
                num_classes=0,
            )
            .eval()
            .to(self._device)
            .requires_grad_(False)
        )

        # собираем стандартный препроцессинг (resize, to_tensor, нормализация) под конфиг модели
        data_config = timm.data.resolve_model_data_config(self._model)
        self._transform = timm.data.create_transform(
            **data_config, is_training=False
        )

    def detect_and_compute(self, img: np.ndarray) -> tuple[list, np.ndarray]:
        """извлекает l2-нормированные патч-токены eva-02 и соответствующие keypoints.

        Args:
            img (np.ndarray): входное изображение в формате bgr.

        Raises:
            ValueError: если входное изображение равно none.

        Returns:
            tuple[list, np.ndarray]: список синтетических ключевых точек и массив дескрипторов патчей.
        """

        if img is None:
            raise ValueError("EVA02Extractor: получено None")

        # opencv читает в bgr, а timm/pil ждут rgb; unsqueeze(0) добавляет ось батча -> (1, 3, H, W)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        tensor = self._transform(pil).unsqueeze(0).to(self._device)

        # forward_features возвращает (1, 1 + grid*grid, 768): убираем cls-токен [1:] и ось батча [0]
        with torch.inference_mode():
            features = self._model.forward_features(tensor)
            descriptors = features[:, 1:, :][0].cpu().numpy().astype(np.float32)

        # приводим каждый токен длины 768 к единичной l2-норме; 1e-7 защищает от деления на ноль
        descriptors /= np.linalg.norm(descriptors, axis=1, keepdims=True) + 1e-7

        # число патчей по одной стороне при размере патча 14x14; проецируем центры на исходный кадр (h, w)
        grid = self.input_size // 14
        h, w = img.shape[:2]
        cw, ch = w / grid, h / grid
        keypoints = [
            cv2.KeyPoint((j + 0.5) * cw, (i + 0.5) * ch, min(cw, ch))
            for i in range(grid)
            for j in range(grid)
        ]

        return keypoints, descriptors