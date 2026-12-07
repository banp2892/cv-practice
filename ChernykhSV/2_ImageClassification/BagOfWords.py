"""Словарь визуальных слов"""


import numpy as np
import logging

import time
from sklearn.cluster import MiniBatchKMeans
from transform_image import FeatureExtractor

from sklearn.preprocessing import LabelEncoder

from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CLASSIFIERS = {
    "svm":    lambda seed: make_pipeline(StandardScaler(),
                                         SVC(kernel="rbf", C=10, random_state=seed)),
    "logreg": lambda seed: make_pipeline(StandardScaler(),
                                         LogisticRegression(max_iter=2000, random_state=seed)),
    "rf":     lambda seed: RandomForestClassifier(n_estimators=300, n_jobs=-1,
                                                  random_state=seed),
}

logger = logging.getLogger(__name__)

class BoW():



    def __init__(
        self,
        extractor: str,
        vocab_size: int = 200,
        max_descriptors: int = 200_000,
        classifier: str = "svm",
        random_state: int = 42
    ):
        """Инициализация BoW-модели.

        :param extractor: имя метода ("sift", "kaze", "resnet50", "mobilenet_v3").
        :param vocab_size: число визуальных слов K.
        :param max_descriptors: лимит дескрипторов для K-means. сколько точек оставить? сумма всех точек не должна превышать этого числа.
        :param classifier: "svm", "logreg", "rf".
        :param random_state: seed для воспроизводимости.
        """
        if vocab_size < 2:
            raise ValueError("vocab_size должен быть >= 2")
        if classifier not in CLASSIFIERS:
            raise ValueError(
                f"Неизвестный классификатор {classifier!r}. "
                f"Доступны: {sorted(CLASSIFIERS)}"
            )

        
        self.extractor = FeatureExtractor.create(extractor)

        self.vocab_size = vocab_size
        self.max_descriptors = max_descriptors
        
        self.random_state = random_state

        self._descriptors_size: int | None = None

        self._cluster_centers: np.ndarray | None = None # координаты центров классов по строкам. (n_clusters, n_features)
        self.kmeans: MiniBatchKMeans | None = None 

        self.classifier_name = classifier
        self._label_encoder: LabelEncoder | None = None
        self._class_names: list[str] | None = None
        self.classifier = None


    def build_vocabulary(self, descriptor_list: list[np.ndarray]) -> np.ndarray:
        """_summary_

        Args:
            descriptor_list (list[np.ndarray]): [(N_1, D), (N_2, D), ... ] - матрицы, являющиеся дексприпторами одного изображения. 
            N_i - количество точек, D - количество чисел на точку.
            Подавать на вход будем сразу все матрицы всех изображений.

        Returns:
            np.ndarray: (n_clusters, n_features). строка i - координаты центра кластера с номером i.
        """

        # отфильтруем пустые пары:
        non_empthy = [d for d in descriptor_list if d is not None and len(d)>0]
        if not non_empthy:
            raise ValueError("Не найденно дескрипторов.")

        # прореживание изображений, чтобы не превысить лимит
        number_point_per_image = max(1, self.max_descriptors// len(non_empthy)) # сколько точек оставить для каждого изображения
        generator = np.random.default_rng(seed = self.random_state) # создаем генератор 
        parts = []
        for d in non_empthy:
            if len(d)>number_point_per_image:
                idx = generator.choice(len(d), number_point_per_image, replace=False)
                d = d[idx]
            parts.append(d)
        all_descriptors = np.vstack(parts).astype(np.float32, copy=False)



        # если картинок мало, а max_descriptors много. прореживаем all_descriptors
        if len(all_descriptors) > self.max_descriptors:
            idx = generator.choice(len(all_descriptors), self.max_descriptors, replace=False)
            all_descriptors = all_descriptors[idx]

        # проверка, что точек больше чем self.vocab_size (>=K)
        if len(all_descriptors) < self.vocab_size:
            raise ValueError(f"Дескрипторов ({len(all_descriptors)}) меньше K ({self.vocab_size})")

        # запоминаем размерность дескриптора
        self._descriptors_size = all_descriptors.shape[1]
        logger.info( #@todo добавить инициализацию logger`a в начале.
            "Обучение словаря: %d дескрипторов, D=%d, K=%d",
            len(all_descriptors), self._descriptors_size, self.vocab_size
        )

        # K-means - разделяет выборку на n групп, используя метод 
        # Алгоритм k-средних разделяет набор из N выборок X на K непересекающихся кластеров C, каждый из которых описывается средним значением µj выборок в этом кластере.
        # Эти средние значения обычно называют центроидами кластеров; Они не являются точками из X.
        
        self.kmeans = MiniBatchKMeans(
            init="k-means++", # способ инициализации центроидов на первой итерции.
            n_clusters=self.vocab_size,
            batch_size=1024,
            n_init=3, # количество повторных запусков. выбирается лучшей инерции - сумма квадратов расстояний от выборок до ближайшего центра кластера,
            # взвешенная по весам выборок, если они предоставлены. Насколько компактны кластеры - чем меньше инерция, тем плотнее классы, тем лучше словарь.
            max_iter=100,
            max_no_improvement=10,
            random_state=self.random_state
        )
        start_time = time.time()
        t_mini_batch = time.time() - start_time
        self.kmeans.fit(all_descriptors) # запуск kmeans

        self._cluster_centers = self.kmeans.cluster_centers.astype(np.float32, copy=False) #  (n_clusters, n_features) (200,128) 

        logger.info(
        "Словарь обучен за %.1f с: %s",
        t_mini_batch, self._cluster_centers.shape,
        )
        return self._cluster_centers

    def calculate_histogram(self, descriptors: np.ndarray) -> np.ndarray: 
        """Получает на вход дескрипторы одного изображения. Определяет, к какому из центроидов ближе конкретный дексриптор.
            Получаем массив меток - номера центроидов для каждого из дескрипторов входной картинки.
            Считаем количество вхождений в этот массив меток номеров каждого из цетроидов.
            На выходе получаем гистограмму (нормализованную): по оси абсцисс - номер класса (центроида), по оси ординат - количество дексрипторов картинки, которые относятся к этому классу (ближе всего к его центроиду).

        Args:
            descriptors (np.ndarray): матрица (N, D) дескрипторов одного изображения

        Returns:
            np.ndarray: нормализованная гистограмма длины K, высоты не больше 1.
        """
        # проверка на построение словаря
        if self.kmeans is not None:
            raise RuntimeError("Словарь еще не построен.")

        # построение гистограммы, если дескрипторов нет
        if len(descriptors) == 0 or descriptors is None:
            return np.zeros(self.vocab_size, dtype=np.float32) # ndarray заполненный нулями, размером равным числу k классов.

        # определение ближайшего центроида
        words = self.kmeans.predict(descriptors.astype(np.float32))

        # сколько дескрипторов и к какому центроиду относятся
        counts = np.bincount(words, minlength=self.vocab_size) # всего k центроидов (=self.vocab_size)

        # нормализация L1
        total = counts.sum()
        if total == 0:
            return np.zeros(self.vocab_size, dtype=np.float32)
        else:
            return (counts / total).astype(np.float32)


def calculate_histograms(self, descriptor_list: list[np.ndarray]) -> np.ndarray:
    """Строит матрицу BoW-гистограмм для списка изображений.

    Args:
        descriptor_list (list[np.ndarray]): список матриц (N_i, D) — по одной на изображение.

    Returns:
        np.ndarray: матрица (M, K) float32 — по одной гистограмме в строке.
    """
    return np.vstack([self.calculate_histogram(d) for d in descriptor_list])

def train(self, histograms: np.ndarray, labels: list[str] | np.ndarray) -> None:
    """Получает на вход гистограммы и их разметку. Обучает классификатор на этих данных.


    Args:
        histograms (np.ndarray): матрица (M,K) гистограмм обучающей выборки. M - число картинок, K - число визуальных слов.
        labels (list[str] | np.ndarray): метки классов.
    """
    # проверк входных данных (гистограммы, разметка)
    if histograms.ndim != 2 or histograms.shape[1] != self.vocab_size:
        raise ValueError(f"Ожидалось гистограммы (M,{self.vocab_size}), получено: (M,{histograms.shape[1]})")
    if len(histograms) == 0:
            raise ValueError(f"Число гистограмм = 0!")
    if len(histograms) != len(labels):
        raise ValueError(f"Число гистограмм не совпадает с числом меток: {len(histograms)} != {len(labels)}")

    # кодирование меток числами от 0 до n_classes-1
    self._label_encoder = LabelEncoder() 
    encoder_labels = self._label_encoder.fit_transform(labels) # разделяем на классы и трансвормируем в числа [ 1, 1, 2, 1, ...] (разные числа <=> разные классы)
    self._class_names  = list(self._label_encoder.classes_)

    # создаем классификатор из фабрики
    self.classifier = CLASSIFIERS[self.classifier_name](self.random_state)

    # обучаем классификатор
    logger.info("Обучаем классификатор %r, %d гистограмм, %d классов.", self.classifier_name, len(histograms), len(self._class_names ))
    self.classifier.fit(histograms.astype(np.float32, copy=False), encoder_labels)
    logger.info("Классификатор обучен. Классы: %s", self._class_names)

def predict(self, histograms: np.ndarray) -> list[str] | str:
    """Получает на вход гистограмму изображения или несколько гистограмм изображений. Используя классификатор предсказвыает то, к какому классу относятся изображения.

    Args:
        histograms (np.ndarray): гистограммы одной или нескольких картинок:
                       - (K,)   - одна картинка,
                       - (M, K) - M картинок.

    Returns:
        list[str] | str: имя класса (если вход (K,)) или список имён (если вход (M, K)).
    """
    # проверяем, существует ли классификатор
    if self.classifier is None:
        raise RuntimeError("Классификатор не обучен, нужно вызвать train перед predict!")

    # проверяем, какой размерности пришел вход
    single = histograms.ndim == 1
    if single:
        histograms = histograms[None, :] # добавляем новую ось (K,) -> (1, K)

    # проверка формы
    if histograms.ndim != 2 or histograms.shape[1]!= self.vocab_size:
        raise ValueError(
                        f"Ожидались гистограммы (M, {self.vocab_size}), "
                        f"получено {histograms.shape}"
                        )

    # предсказание: числа 0..K-1 -> имена классов
    encoded = self.classifier.predict(histograms.astype(np.float32, copy=False))
    names = self._label_encoder.inverse_transform(encoded).tolist() # np.ndarray -> list[str]

    return names[0] if single else names


    


