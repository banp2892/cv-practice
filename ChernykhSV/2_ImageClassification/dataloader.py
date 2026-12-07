"""Интерфейс для загрузки данных (картинок) для дальнейшей их обработки."""

from abc import ABC, abstractmethod
import os

from utils import list_image_files

class DataLoader(ABC):

    @property # атрибут, а не метод класса
    @abstractmethod
    def class_names(self) -> list[str]:
        """Список имен классов в фиксированном порядке"""
        pass

    @abstractmethod
    def load(self, split: str) -> tuple[list[str], list[int]]:
        """Загружаем разбиение.

        Args:
            split (str): "trainval" | "test" 

        Returns:
            tuple[list[str], list[int]]: (path, labels) - пути к изображениям и их метки
        """
        pass


class LandmarksDataLoader(DataLoader):
    """ Загрузчик датасета. Нужно указать путь к <root> в котором лежит датасет разбитый на папки: "test" и "trainval" в каждой из которых подпапки "ExtDataset" и "NNSUDataset"
    Структура:
        <root>/
        ├── trainval/
        │   ├── NNSUDataset/
        │   │   ├── 01_Класс/
        │   │   │   ├── img1.jpg
        │   │   │   └── img2.jpg
        │   │   └── 02_Класс/...
        │   └── ExtDataset/...
        └── test/
            └── ...
    """
    test_or_trainval = ("test", "trainval")
    ext_or_nnsu = ("ExtDataset", "NNSUDataset")

    def __init__(self, root: str, sources: tuple[str,...] = ext_or_nnsu) -> None:
        # проверка root
        if not os.path.isdir(root):
            raise FileNotFoundError(f"Директория не найдена: {root}")
        # проверка 
        for source in sources:
            if source not in self.ext_or_nnsu:
                raise ValueError(f"Неправильный источник: {source}" f"Допустимые: {' ,'.join(self.ext_or_nnsu)} ")

        self.root = root
        self.sources = list(sources)
        self._class_names = self._collect_class_names()

    def _collect_class_names(self) -> list[str]:
        """Собирает имена классов со всех test_or_trainval и ext_or_nnsu

        Raises:
            ValueError: Если не было найдено ни одного класса по указанному пути.

        Returns:
            list[str]: список классов (папок с картинками) найденных внутри ../root/ со всех подпапок с определенными названиями (названия из test_or_trainval/ext_or_nnsu)
        """
        names = set() # неповторяющееся множество
        for split in self.test_or_trainval:
            for source in self.ext_or_nnsu:
                source_dir = os.path.join(self.root,split,source) # путь к папкам с классифицированными изображениями
                if not os.path.isdir(source_dir):
                    continue #@todo добавить обработку или выброс исключения
                for name in os.listdir(source_dir):
                    if os.path.isdir(os.path.join(source_dir, name)):
                        names.add(name)
        if len(names) ==0:
            raise ValueError(f"В {self.root} не найдено ни одного класса")
        return sorted(names)

    @property
    def class_names(self) -> list[str]:
        return self._class_names
        
    def load(self, split: str) -> tuple[list[str], list[int]]:
        """Собирает пути и метки для заданного split.

        Args:
            split (str): "trainval" или "test" (test_or_trainval)

        Returns:
            tuple[list[str], list[int]]: (paths, labels): paths - пути к изображению, labels - метки (числа) к какому классу (из какой папки было взято изображение) принадлежит.
        """
        # проверяем, правильно ли указан split
        if split not in self.test_or_trainval:
            raise ValueError(f"Неизвестный split:{split}" f"Доступны:{', '.join(self.test_or_trainval)}")

        paths, labels = [], []
        # проходимся по всем подпапкам из root/split/ и собираем для каждой папки (метки) все ее изображения (пути к ним)
        for source in self.sources:
            source_dir = os.path.join(self.root, split, source) # путь к папке с классами
            if not os.path.isdir(source_dir):
                raise FileNotFoundError(f"Дирректория не найдена: {source_dir}")

            # проходимся по всем классам
            for number_label, class_name in enumerate(self.class_names):
                class_dir = os.path.join(source_dir, class_name)
                if not os.path.isdir(class_dir):
                    continue #raise FileNotFoundError(f"Неправильно указан путь к папке с классом: {class_dir}")
                for path in list_image_files(class_dir):
                    paths.append(path)
                    labels.append(number_label)

        if not paths:
            raise ValueError(f"В '{split}' не найдено не одной картинки")
        return paths, labels
                





