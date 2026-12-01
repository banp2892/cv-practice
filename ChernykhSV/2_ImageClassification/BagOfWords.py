"""Словарь визуальных слов"""

import SIFTExtractor, KAZEExtractor, ResNet50Extractor, MobileNetV3Extractor, FeatureExtractor from transform_image

class BoW():



    def __init__(self, extractor_str:  str=None, k: int = 200, max_num_descriptors :int = 200000, classifier_str: str = None):
        self._size_bow = k # число визуальных слов
        self._max_descriptors = max_num_descriptors # лимит для K-means
        self.extractor = None # какой дескриптор извлекаем из картинки




        extractor = extractor_str.lower() # переводим в нижний индекс
        self.extractor = FeatureExtractor.create(extractor_str)   # одна строка

        classifier = classifier_str.lower()
        classifier_list = {
            #@todo добавить сюда классификаторы
        }

        if classifier_str in classifier_list:
            self.classifier = classifier_list[classifier]()
        else:
            raise ValueError(f"Неизвестный классификатор:{classifier_str}. Доступны: {classifier_list}")




