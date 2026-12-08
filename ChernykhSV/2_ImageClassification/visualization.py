"""Визуализирование гистограмм, изображений и их сохранение."""

import numpy as np

import matplotlib.pyplot as plt
import cv2


def _finish_figure(figure, save_path, show):
    if save_path is not None:
        figure.savefig(save_path)
    if show:
        plt.show()
    plt.close(figure)


def plot_histogram(histogram, title="BoW-гистограмма", save_path=None, show=False):
    figure, axis = plt.subplots(figsize=(10, 4))
    axis.bar(np.arange(len(histogram)), histogram, width=1.0, color="steelblue")
    axis.set_xlabel("Номер визуального слова")
    axis.set_ylabel("Частота")
    axis.set_title(title)
    axis.set_xlim(-0.5, len(histogram) - 0.5)
    _finish_figure(figure, save_path, show)


def visualize_image_with_histogram(image, histogram, predicted_class=None,
                                   keypoints=None, save_path=None, show=False):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if keypoints is not None: # особые точки найденные на картинке
        rgb = cv2.drawKeypoints(rgb, keypoints, None, color=(0, 255, 0))

    figure, (image_axis, histogram_axis) = plt.subplots(
        1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1, 1.4]})
    
    # слева картинка
    image_axis.imshow(rgb)
    image_axis.set_title(
        f"Предсказанный класс: {predicted_class}" if predicted_class else "Изображение")
    image_axis.axis("off")
    
    # справа гистограмма
    histogram_axis.bar(np.arange(len(histogram)), histogram, width=1.0, color="steelblue")
    histogram_axis.set_xlabel("Номер визуального слова")
    histogram_axis.set_ylabel("Частота")
    histogram_axis.set_title("BoW-гистограмма")
    histogram_axis.set_xlim(-0.5, len(histogram) - 0.5)

    _finish_figure(figure, save_path, show)