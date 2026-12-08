постановка задачи, использованные алгоритмы, запуск приложения, программная реализация

## Постановка задачи


## Инструкция запуска


## Описание кода и использованные алгоритмы


### ==main.py==
В файле `main.py` реализованы вспомогательные методы такие как: открытие изображения `show_image()`, чтение изображения `read_image()`, парсинг аргументов командной строки `cli_argument_parser()`.

###### ==🟢`extract_descriptors_for_dataset(extractor, paths)`==:
Извлекает дескрипторы из всех изображений набора. Используется в `run_train` и `run_test` — единая точка сбора дескрипторов для обучающей и тестовой выборок.
`Вход:`
- `extractor` - объект `FeatureExtractor` (SIFT/KAZE/ResNet/MobileNetV3), созданный через `FeatureExtractor.create`;
- `paths` - `list[str]` путей к изображениям (из `DataLoader.load`).

`Порядок действий:`
1. `total = len(paths)` - сохранить число изображений.
2. `start_time = time.perf_counter()` - таймер до цикла (`perf_counter` монотонный, точнее `time`).
3. Цикл по `enumerate(paths)`:
    - `read_image(path)` - прочитать изображение;
    - `extractor.detect_and_compute(image)` - извлечь дескрипторы;
    - `try/except (FileNotFoundError, ValueError)` - битые картинки не роняют цикл.
    - `descriptor_list.append(descriptors)` - добавить матрицу `(N_i, D)`.
4. Прогресс-лог каждые 100 картинок и на последней: `"Обработано X / Y (Z с)"`.
5. `return descriptor_list`.

==🔴Возвращает==: `list[np.ndarray]` - список матриц дескрипторов `(N_i, D)`, по одной на изображение. Для битых картинок - пустая матрица `(0, 0)` (фильтруется в `build_vocabulary` по `len(d) > 0`).


### ==transform_image.py==
В файле `transform_image.py` реализованы абстрактные классы и их наследники для извлечения локальных дескрипторов из изображений.
- ==🔴классические методы OpenCV (SIFT, KAZE)== - находят особые точки и описывают их окружение;
- ==🔴свёрточные нейронные сети (ResNet50, MobileNetV3-Large)== - используют карту признаков промежуточного слоя как набор локальных дескрипторов.
Все экстракторы возвращают пару `(keypoints, descriptors)`, где `descriptors` — матрица `(N, D)` типа `float32`.

#### ==class FeatureExtractor(ABC)==
Абстрактный базовый класс, задающий интерфейс для всех экстракторов признаков.
##### ==🟢Методы:==
###### ==🟢`detect_and_compute(self, img)`==:
Абстрактный метод. Реализуется в классах-наследниках. Принимает изображение, возвращает кортеж `(keypoints, descriptors)`, где `keypoints` - список `cv2.KeyPoint`, `descriptors` - матрица `(N, D)` `float32`.

###### ==🟢`create(cls, method_name: str, **kwargs) -> "FeatureExtractor"`==:
Фабричный метод (classmethod). Создаёт экземпляр нужного экстрактора по его имени.
- `method_name` - имя метода: `"sift"`, `"kaze"`, `"resnet50"`, `"mobilenet_v3"` (регистр не важен);
- `**kwargs` - параметры, передаваемые в конструктор выбранного класса.
Если `method_name` неизвестен - `ValueError` со списком доступных методов.
==🔴Возвращает==: готовый объект-наследник `FeatureExtractor`.

#### ==class ClassicalExtractor(FeatureExtractor, ABC)==
Промежуточный абстрактный класс для классических методов OpenCV (SIFT, KAZE).
##### ==🟢Методы:==
###### ==🟢`_image_to_gray(cls, img: np.ndarray) -> np.ndarray`==:
- если изображение уже 2D (`ndim == 2`) - возвращает без изменений;
- иначе конвертирует BGR -> GRAY через `cv2.cvtColor`.
==🔴Возвращает==: `np.ndarray` - изображение в градациях серого.


#### ==class CnnExtractorBase(FeatureExtractor, ABC)==
Промежуточный абстрактный класс для CNN-экстракторов. Содержит всю общую логику: выбор устройства, загрузку модели, препроцессинг, постобработку карты признаков и создание синтетических keypoints.
##### ==🔵Конструктор:==
```python
def __init__(self, device="auto", size_image=(224, 224))
```
- `device` - устройство PyTorch: `"auto"` (CUDA при наличии, иначе CPU), `"cpu"`, `"cuda"`;
- `size_image` - размер входного изображения `(H, W)`. Должен быть кратен 32, иначе `ValueError`.
==🟡Атрибуты:==
- `_device` - `torch.device` (CPU или CUDA);
- `_size_image` - кортеж `(H, W)`;
- `_model` - модель в режиме `eval()`, обрезанная до нужного слоя;
- `_descriptors_size` - размерность дескриптора `C` (None до первого forward).

##### ==🟢Методы:==
###### ==🟢`_choosing_device`==:
- `"auto"` - CUDA, если доступна, иначе CPU;
- `"cuda"` при отсутствии CUDA - предупреждение в лог и переход на CPU.
==🔴Возвращает==: `torch.device` - выбранное устройство.

###### ==🟢`_build_model`==:
Абстрактный метод. Реализуется в наследниках - возвращает модель `torchvision`, обрезанную до нужного слоя (без классификатора).
==🔴Возвращает==: `torch.nn.Module` - модель в режиме `eval()`.

###### ==🟢`descriptor_size`==:
- если `_descriptors_size` ещё не вычислена - делает пробный forward на чёрном изображении;
- сохраняет и возвращает результат.
==🔴Возвращает==: `int` - размерность дескриптора `C`.

###### ==🟢`_normalize`==:
- grayscale -> BGR, RGBA -> BGR (если нужно);
- `cv2.resize` до `size_image` с бикубической интерполяцией;
- `cv2.dnn.blobFromImage` - BGR->RGB, `/255`, HWC->NCHW одной функцией;
- нормализация по ImageNet: `mean=(0.485, 0.456, 0.406)`, `std=(0.229, 0.224, 0.225)`.
==🔴Возвращает==: `torch.Tensor` формы `(1, 3, H, W)` на нужном устройстве.

###### ==🟢`detect_and_compute`==:
- проверяет `img is not None`;
- `_normalize` -> тензор;
- forward pass в `torch.inference_mode()` -> карта `(1, C, H', W')`;
- проверяет, что карта 4D;
- `permute(1,2,0).reshape(-1, C)` -> матрица `(H'*W', C)`;
- L2-нормализация каждой строки (оставляет направление, дескрипторы распределены по единичной сфере);
- создаёт синтетические keypoints - по одному в центре каждой ячейки карты, в координатах исходного изображения.
==🔴Возвращает==: `(keypoints, descriptors)`, где `descriptors` - `np.ndarray` формы `(H'*W', C)` `float32`.

#### ==class KAZEExtractor(ClassicalExtractor)==
Извлечение локальных дескрипторов методом KAZE (нелинейное масштабное пространство, лучше сохраняет границы объектов).
##### ==🔵Конструктор:== 
без параметров, создаёт `cv2.KAZE_create()`.

##### ==🟢Методы:==
###### ==🟢`detect_and_compute`==:
`Порядок действий:`
- конвертирует в grayscale;
- вызывает `detectAndCompute`;
- если точек нет - возвращает пустую матрицу `(0, 64)` `float32`.
==🔴Возвращает==: `(keypoints, descriptors)` - `descriptors` формы `(N, 64)` `float32`.


#### ==class ResNet50Extractor(CnnExtractorBase)==
Извлечение признаков с выхода `layer4` модели ResNet50 (ImageNet-weights).
##### ==🟢Методы:==
###### ==🟢`_build_model`==:
`Порядок действий:`
- загружает `resnet50(weights=ResNet50_Weights.DEFAULT)`;
- возвращает `nn.Sequential`, включающий `conv1, bn1, relu, maxpool, layer1..layer4`. Всё, кроме `avgpool` и `fc`.
==🔴Возвращает:== карта `(1, 2048, 7, 7)` при входе 224×224 -> дескрипторы `(49, 2048)`.

#### ==class MobileNetV3Extractor(CnnExtractorBase)==
Извлечение признаков с последнего свёрточного блока MobileNetV3-Large.
##### ==🟢Методы:==
###### ==🟢`_build_model`==:
`Порядок действий:`
- загружает `mobilenet_v3_large(weights=MobileNet_V3_Large_Weights.DEFAULT)`;
- возвращает `base.features` - всё свёрточное, без `.classifier`.
==🔴Возвращает:== карта `(1, 960, 7, 7)` при входе 224×224 -> дескрипторы `(49, 960)`.


---

### ==BagOfWords.py==

#### ==class BoW==
Основной класс модели мешок визуальных слов. Хранит экстрактор дескрипторов, словарь визуальных слов и (после обучения) классификатор. Реализует три слоя пайплайна BoW:
1. Словарь визуальных слов - K центроидов, полученных кластеризацией (K-means) всех дескрипторов обучающей выборки.
2. BoW-гистограмма - для каждого изображения считается, сколько его дескрипторов попало в каждое из K визуальных слов.
3. Классификатор - обучается на гистограммах (SVM / LogReg / RandomForest).

##### ==🔵Конструктор:==
``` python
def __init__(
    self,
    extractor: str,
    vocab_size: int = 200,
    max_descriptors: int = 200_000,
    classifier: str = "svm",
    random_state: int = 42,
)
```
==🟡Параметры:==
- `extractor` - имя метода извлечения дескрипторов: "sift", "kaze", "resnet50", "mobilenet_v3". Экстрактор создаётся через FeatureExtractor.create(extractor) и сохраняется в self.extractor.
- `vocab_size` - число визуальных слов K (число кластеров K-means). Должно быть >= 2, иначе ValueError.
- `max_descriptors` - верхний лимит на число дескрипторов, используемых для обучения словаря. Защита от нехватки памяти: сумма всех точек не должна превышать это число.
- `classifier` - имя классификатора из CLASSIFIERS ("svm", "logreg", "rf"). Неизвестное имя вызывает ValueError со списком доступных вариантов.
- `random_state` - seed для воспроизводимости (K-means, сэмплирование, классификатор).

==🟡Атрибуты после создания объекта:==
- `self.extractor` - созданный экстрактор (наследник FeatureExtractor).
- `self.vocab_size` - число визуальных слов K.
- `self.max_descriptors` - лимит дескрипторов для K-means.
- `self.classifier_name` - имя выбранного классификатора.
- `self.random_state` - seed для воспроизводимости.
- `self._descriptors_size` - размерность дескриптора D, узнаётся в build_vocabulary (изначально None).
- `self._cluster_centers` - матрица (K, D) центроидов, заполняется в build_vocabulary (изначально None).
- `self.kmeans` - обученный объект MiniBatchKMeans, заполняется в build_vocabulary (изначально None).

##### ==🟢Методы:==

###### ==🟢`build_vocabulary(descriptor_list)`==:
Строит словарь визуальных слов методом MiniBatchKMeans.
`Вход:`
Список матриц [(N_1, D), (N_2, D), ...], по одной на изображение. N_i - число дескрипторов изображения (разное у разных изображений), D - размерность дескриптора (одинаковая, задаётся экстрактором: 128 для SIFT, 64 для KAZE, 2048 для ResNet50, 960 для MobileNetV3).
`Порядок действий:`
1. Фильтрация пустых. Из списка удаляются None и матрицы с `len == 0`. Если после фильтрации список пуст, выбрасывается `ValueError`.
2. Прореживание по изображениям. Вычисляется квота `per_image = max_descriptors // len(non_empty)`. Для каждого изображения, если дескрипторов больше квоты, случайно выбирается `per_image` штук через `generator.choice(..., replace=False)`. Это обеспечивает две вещи: каждое изображение вносит равный вклад в словарь, пиковая память ограничена `O(max_descriptors)`, а не `O(все дескрипторы)`.
3. Склейка. Все прореженные матрицы объединяются через `np.vstack` в матрицу (M, D), приведённую к `float32`.
4. Верхняя граница. Если `M > max_descriptors` (бывает, когда изображений мало, но точек много), случайно оставляются `max_descriptors` строк.
5. Проверка `M >= K`. Если дескрипторов меньше, чем кластеров, выбрасывается `ValueError` - K-means не сможет построить K кластеров.
6. Запоминание `D. self._descriptors_size = all_descriptors.shape[1]`. Это значение пригодится в `calculate_histogram` для проверки размерности и в `save_model`.
7. K-means. Создаётся `MiniBatchKMeans` со следующими параметрами:
	- `init="k-means++"` - умная инициализация центроидов. Новые центроиды выбираются тем дальше, чем дальше они от уже выбранных.
	- `n_clusters=K` - число кластеров.
	- `batch_size=1024` - размер мини-батча на каждой итерации.
	- `n_init=3` - три независимых запуска с разными seed, выбирается лучший по inertia (сумме квадратов расстояний до ближайших центроидов).
	- `max_iter=100` - максимум итераций на один запуск.
	- `max_no_improvement=10` - ранняя остановка, если за 10 итераций inertia не улучшилась.
	- `random_state` - воспроизводимость.
8. Сохранение результата. `self._cluster_centers = self.kmeans.cluster_centers_.astype(np.float32)`. Матрица формы (K, D), где строка `i` содержит координаты центра кластера `i`.    
==🔴Возвращает:== Матрицу центроидов. Строка i - координаты центра кластера с номером i в пространстве дескрипторов.

###### ==🟢`calculate_histogram(descriptors)`==:
Строит L1-нормализованную BoW-гистограмму для одного изображения.
`Вход:` матрица (N, D) дескрипторов одного изображения.
`Порядок действий:`
1. Проверить, что словарь построен (`self.kmeans is not None`), иначе `RuntimeError`.
2. Если дескрипторов нет - вернуть `np.zeros(K) float32`.
3. Получить метки ближайших центроидов: `words = self.kmeans.predict(descriptors.astype(np.float32))`.
4. Посчитать счётчики: `np.bincount(words, minlength=K)`.
5. Нормализовать L1: `counts / counts.sum()`. При `total == 0` вернуть нули.
==🔴Возвращает:== `np.ndarray (K,) float32` - гистограмма, `hist[k]` = доля дескрипторов, отнесённых к слову k. Сумма = 1 (или 0 для пустого входа).

###### ==🟢`train(histograms, labels)`==:
Обучает классификатор на BoW-гистограммах обучающей выборки. Кодирует метки в числа, создаёт классификатор из фабрики `CLASSIFIERS` и обучает его.
`Вход:`
- `histograms` - матрица `(M, K)` `float32` гистограмм обучающей выборки. `M` - число картинок, `K` - число визуальных слов;
- `labels` - метки классов, `(M,)` - строки или числа.
`Порядок действий:`
1. Проверка формы: `histograms.ndim == 2` и `histograms.shape[1] == K`, иначе `ValueError`.
2. Проверка, что `M > 0`, иначе `ValueError`.
3. Проверка `len(histograms) == len(labels)`, иначе `ValueError`.
4. Кодирование меток: `self._label_encoder = LabelEncoder()`, `fit_transform(labels)` переводит строки в числа `0..C-1`.
5. Сохранение имен классов в `self._class_names = list(self._label_encoder.classes_)` (алфавитный порядок).
6. Создание классификатора из фабрики: `self.classifier = CLASSIFIERS[self.classifier_name](self.random_state)`.
7. Обучение: `self.classifier.fit(histograms.astype(np.float32, copy=False), encoded_labels)`.

==🔴Возвращает==: `None`. Результат сохраняется в поля объекта: `self.classifier` (обученная sklearn-модель), `self._class_names` (список имён классов), `self._label_encoder` (обученный `LabelEncoder`).

###### ==🟢`predict(histograms)`==:
Предсказывает классы по BoW-гистограммам, используя обученный классификатор. Переводит числа `0..C-1`, возвращённые моделью, обратно в имена классов.

`Вход:`
- `histograms` - гистограммы одной или нескольких картинок:
  - `(K,)` - одна картинка (`K` - число визуальных слов);
  - `(M, K)` - `M` картинок.

`Порядок действий:`
1. Проверка, что классификатор обучен: `self.classifier is not None`, иначе `RuntimeError`.
2. Запоминание, был ли вход одномерным: `single = histograms.ndim == 1`.
3. Приведение к 2D: если `single`, то `histograms[None, :]` превращает `(K,)` в `(1, K)`.
4. Проверка формы: `histograms.ndim == 2` и `histograms.shape[1] == K`, иначе `ValueError`.
5. Предсказание: `self.classifier.predict(histograms.astype(np.float32, copy=False))` возвращает `(M,)` меток `0..C-1`.
6. Обратное кодирование: `self._label_encoder.inverse_transform(encoded).tolist()` переводит числа в имена классов.
7. Если `single` - вернуть первое имя, иначе весь список.

==🔴Возвращает==: `str` - имя класса (если вход `(K,)`) или `list[str]` - список имён длины `M` (если вход `(M, K)`).

###### ==🟢`save_model(path_to_save)`==:
Сохраняет обученную модель (словарь визуальных слов, классификатор и настройки) в файл через `joblib` со сжатием.

`Вход:`
- `path_to_save` - путь к файлу (например, `"model.joblib"`).

`Порядок действий:`
1. Проверка, что словарь построен: `self.kmeans is not None`, иначе `RuntimeError`.
2. Проверка, что классификатор обучен: `self.classifier is not None`, иначе `RuntimeError`.
3. Сборка словаря `state` со всеми полями: `format_version`, `extractor_name`, `vocab_size`, `max_descriptors`, `classifier_name`, `random_state`, `descriptors_size`, `cluster_centers`, `kmeans`, `classifier`, `label_encoder`, `class_names`.
4. Сохранение: `joblib.dump(state, path_to_save, compress=3)`.
5. Логирование пути сохранения.

==🔴Возвращает==: `None`. Результат - файл на диске, содержащий всё состояние модели для последующей загрузки через `load_model`.

###### ==🟢`load_model(cls, path_to_load)`==:
Загружает модель (словарь визуальных слов, классификатор и настройки) из файла, сохранённого через `save_model`. Восстанавливает объект `BoW`, готовый к предсказанию. Вызывается на классе (`BoW.load_model(...)`), а не на объекте, потому что объекта ещё нет - он создаётся внутри.

`Вход:`
- `path_to_load` - путь к файлу, сохранённому через `save_model`.

`Порядок действий:`
1. Чтение состояния из файла: `state = joblib.load(path_to_load)`.
2. Проверка версии формата: `state["format_version"] == 1`, иначе `ValueError`.
3. Создание объекта через `cls(...)` с настройками из `state`: `extractor`, `vocab_size`, `max_descriptors`, `classifier`, `random_state`. При этом `__init__` сам создаёт экстрактор по имени через `FeatureExtractor.create` (т.к. хранится только имя экстрактора).
4. Восстановление полей состояния из `state`: `_descriptors_size`, `_cluster_centers`, `kmeans`, `classifier`, `label_encoder`, `_class_names`.
5. Логирование: путь, имя экстрактора, K, число классов.

==🔴Возвращает==: `BoW` - готовый объект с восстановленным состоянием, способный выполнять `calculate_histogram`, `predict` и `save_model` без повторного обучения.

---
### ==visualization.py‎==
В файле `visualization.py‎` реализованы функции, которые отображают гистограммы и изображения.
##### ==🟢Функции:==

###### ==🟢`_finish_figure(figure, save_path, show)`==:
Внутренний helper. Завершает работу с фигурой: сохраняет, показывает или закрывает.

`Вход:`
- `figure` - объект `matplotlib.figure.Figure`;
- `save_path` - путь для сохранения (если `None` - не сохранять);
- `show` - показывать ли в окне (`bool`).

`Порядок действий:`
1. Если `save_path is not None` - `figure.savefig(save_path)`.
2. Если `show` - `plt.show()`.
3. Всегда `plt.close(figure)` - освобождение памяти (защита от утечки при массовой генерации).

==🔴Возвращает==: `None`.

###### ==🟢`plot_histogram(histogram, title, save_path, show)`==:
Рисует BoW-гистограмму как столбчатую диаграмму.

`Вход:`
- `histogram` - вектор `(K,)` `float32`, сумма = 1;
- `title` - заголовок графика (по умолчанию `"BoW-гистограмма"`);
- `save_path` - путь для сохранения (по умолчанию `None` - не сохранять);
- `show` - показывать ли в окне (по умолчанию `False`).

`Порядок действий:`
1. Создать фигуру `figsize=(10, 4)`.
2. `axis.bar(...)` - столбцы шириной `1.0` (без зазоров между ними - для `K=200` смотрится лучше).
3. Подписи осей: "Номер визуального слова" (X), "Частота" (Y), заголовок `title`.
4. `axis.set_xlim(-0.5, K - 0.5)` - убирает зазоры по краям.
5. Вызов `_finish_figure(...)`.

==🔴Возвращает==: `None`. Результат - сохранённый файл (если `save_path`) или показанное окно (если `show=True`).

###### ==🟢`visualize_image_with_histogram(image, histogram, predicted_class, keypoints, save_path, show)`==:
Показывает изображение и его BoW-гистограмму рядом.

`Вход:`
- `image` - BGR-изображение (`cv2.imread`);
- `histogram` - вектор `(K,)` `float32`;
- `predicted_class` - предсказанный класс (строка), опционально (по умолчанию `None` - без подписи);
- `keypoints` - `list[cv2.KeyPoint]` для рисования точек поверх изображения, опционально;
- `save_path` - путь для сохранения (по умолчанию `None`);
- `show` - показывать ли в окне (по умолчанию `False`).

`Порядок действий:`
1. `cv2.cvtColor(image, cv2.COLOR_BGR2RGB)` - BGR → RGB (matplotlib ждёт RGB).
2. Если `keypoints is not None` - `cv2.drawKeypoints(...)` рисует зелёные круги поверх (для SIFT - реальные особые точки, для CNN - синтетическая сетка).
3. Создать фигуру `1×2`, `figsize=(14, 5)`, `width_ratios=[1, 1.4]` (гистограмма шире картинки - у неё 200 столбцов).
4. Левая ось: `imshow(rgb)`, заголовок "Предсказанный класс: X" (если `predicted_class`), `axis("off")`.
5. Правая ось: `bar(...)` столбцами `width=1.0`, подписи осей, `set_xlim(-0.5, K-0.5)`.
6. Вызов `_finish_figure(...)`.

==🔴Возвращает==: `None`. Результат - сохранённый файл или показанное окно.

---

### ==`data_loader.py`==
Интерфейс загрузчика данных и его наследник под датасет Landmarks. Отвечает за поиск изображений в файловой системе, сбор имён классов и возврат путей и меток для обучения и тестирования.

#### ==🟢`class DataLoader(ABC)`==
Абстрактный интерфейс загрузчика данных.

##### ==🟢`class_names` (property):==
Абстрактное свойство. Возвращает список имён классов в фиксированном порядке. Индекс в списке = метка класса.

==🔴Возвращает==: `list[str]` - имена классов.

###### ==🟢`load(split)`==:
Абстрактный метод. Загружает разбиение датасета.

`Вход:`
- `split` - имя разбиения (`"trainval"` или `"test"`).

==🔴Возвращает==: `tuple[list[str], list[int]]` - `(paths, labels)`: пути к изображениям и их метки (индексы в `class_names`).

#### ==🔵`class LandmarksDataLoader(DataLoader)`==
Загрузчик конкретного датасета - Landmarks. Ожидает структуру `<root>/<split>/<source>/<class>/<image>`.

Структура:
```text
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
```

##### ==🟡Константы:==
- `test_or_trainval` - `("test", "trainval")` - допустимые разбиения.
- `ext_or_nnsu` - `("ExtDataset", "NNSUDataset")` - допустимые источники.

##### ==🔵Конструктор:==
```python
def __init__(self, root: str, sources: tuple[str, ...] = ext_or_nnsu) -> None
```
`Вход:`
- `root` - путь к корню датасета;
- `sources` - кортеж источников.

`Порядок действий:`
1. Проверка `os.path.isdir(root)`, иначе `FileNotFoundError`.
2. Проверка каждого `source` в `self.ext_or_nnsu`, иначе `ValueError` со списком допустимых.
3. Сохранение `self.root = root` и `self.sources = list(sources)`.
4. Вызов `self._collect_class_names()` - сбор классов со всех splits и sources.

##### ==🟢Методы:==
###### ==🟢`_collect_class_names()`==:
Собирает имена классов (подпапок) со всех разбиений и всех источников. Используется в `__init__` для заполнения `self._class_names`.

`Вход:` нет (метод экземпляра, использует `self.root`, `self.test_or_trainval`, `self.ext_or_nnsu`).

`Порядок действий:`
1. Создать пустое множество `names = set()` - для уникальных имён.
2. Двойной цикл: `for split in self.test_or_trainval: for source in self.ext_or_nnsu:`.
3. Для каждой пары `(split, source)` собрать путь `source_dir = os.path.join(self.root, split, source)`.
4. Если папки нет (`not os.path.isdir(source_dir)`) - `continue` (пропустить).
5. Для каждого элемента `os.listdir(source_dir)`: если это папка (`os.path.isdir(os.path.join(source_dir, name))`) - добавить имя в `set`.
6. Проверка: если `names` пусто - `ValueError`.
7. `sorted(names)` - фиксированный порядок (воспроизводимость меток).

==🔴Возвращает==: `list[str]` - отсортированный список имён классов.

###### ==🟢`class_names(property):`==
Возвращает список имён классов, собранный в `__init__` через `_collect_class_names`. Оформлен как `@property`, чтобы обращение было `loader.class_names` (без скобок), как атрибут.

`Вход:` нет (свойство экземпляра).

`Порядок действий:`
1. Вернуть сохранённый `self._class_names`.

==🔴Возвращает==: `list[str]` - отсортированный список имён классов.

###### ==🟢`load(split)`==:
Собирает пути к изображениям и их метки для заданного разбиения.

`Вход:`
- `split` - имя разбиения: `"trainval"` или `"test"`.

`Порядок действий:`
1. Проверка `split in self.test_or_trainval`, иначе `ValueError` со списком допустимых.
2. Инициализация `paths, labels = [], []`.
3. Цикл по `self.sources`: собрать `source_dir = os.path.join(self.root, split, source)`. Если папки нет - `FileNotFoundError`.
4. Цикл по классам: `for number_label, class_name in enumerate(self.class_names)`. Собрать `class_dir = os.path.join(source_dir, class_name)`. Если папки класса нет - `continue` (класс может быть не во всех источниках).
5. Для каждого пути из `list_image_files(class_dir)`: `paths.append(path)`, `labels.append(number_label)`.
6. Проверка: если `paths` пуст - `ValueError`.

==🔴Возвращает==: `tuple[list[str], list[int]]` - `(paths, labels)`: `paths[i]` - путь к изображению, `labels[i]` - метка класса (`0..C-1`), индекс в `class_names`.

---

### ==utils.py==
В файле `utils.py` реализованы вспомогательные функции, используемые другими классами.
##### ==🟡Константы:==
- `IMAGE_EXTENSIONS` - кортеж допустимых расширений: `(".png", ".jpg", ".jpeg", ".bmp", ".webp")`. Единый источник правды о том, что считается изображением.

##### ==🟢Функции:==

###### ==🟢`show_image(winname, image)`==:
Показывает изображение в отдельном окне OpenCV. Блокирует выполнение до нажатия клавиши.

`Вход:`
- `winname` - заголовок окна (строка);
- `image` - изображение (`np.ndarray`).

`Порядок действий:`
1. `cv.imshow(...)` - открыть окно с изображением.
2. `cv.waitKey(0)` - ждать нажатия любой клавиши.
3. `cv.destroyAllWindows()` - закрыть все окна.

==🔴Возвращает==: `None`.

###### ==🟢`read_image(input_path)`==:
Читает изображение из файла через OpenCV.

`Вход:`
- `input_path` - путь к файлу изображения.

`Порядок действий:`
1. Проверка: путь не пустой, иначе `ValueError`.
2. `cv.imread(input_path)` - чтение изображения.
3. Проверка: если `image is None` - `FileNotFoundError` (файл не найден или не декодируется).

==🔴Возвращает==: `np.ndarray` - BGR-изображение.

###### ==🟢`is_file_image(path_to_file)`==:
Проверяет по расширению, является ли файл изображением.

`Вход:`
- `path_to_file` - путь к файлу.

`Порядок действий:`
1. `os.path.splitext(path_to_file)[1]` - извлечь расширение (`[1]` - второй элемент кортежа `(root, ext)`).
2. `.lower()` - привести к нижнему регистру (чтобы `.JPG` тоже считалось).
3. Проверить `ext in IMAGE_EXTENSIONS`.

==🔴Возвращает==: `bool` - `True` если расширение в `IMAGE_EXTENSIONS`, иначе `False`.

###### ==🟢`list_image_files(path_to_dir)`==:
Находит все файлы-изображения в папке и возвращает список путей.

`Вход:`
- `path_to_dir` - путь к папке.

`Порядок действий:`
1. `sorted(os.listdir(path_to_dir))` - получить отсортированный список имён файлов (воспроизводимость).
2. Для каждого файла: `os.path.join(path_to_dir, file)` - полный путь.
3. Проверка `os.path.isfile(...)` - отсеять папки с «расширением».
4. Проверка `is_file_image(...)` - отсеять не-изображения.
5. Добавить в `paths`.

==🔴Возвращает==: `list[str]` - отсортированный список полных путей к изображениям.



