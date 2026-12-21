import cv2

from evaluation import calculate_frame_stats, calculate_metrics

def draw_rectangles(image, detections):
    result = image.copy()
    for det in detections:
        x1, y1, x2, y2 = det["box"]
        label = f'{det["class_name"]} {det["confidence"]:.2f}'
        cv2.rectangle(result, (x1, y1), (x2, y2), (40, 220, 40), 2)
        cv2.putText(
            result,
            label,
            (x1, max(y1 - 8, 20)), # левый нижний угол текста
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6, # масштаб шрифта
            (40, 220, 40), # зеленый цвет текста
            2, # толщина линии текста
            cv2.LINE_AA, # сглаживание текста
        )
    return result


def image_inference_pipeline(model, frame, writer=None, frame_index: int = 0):
    """Обработка одного изображения: инференс и получение окаймляющих прямоугольников."""
    detections = model.detect(frame)

    if writer is not None:
        #writer.open()
        writer.write(draw_rectangles(frame, detections), frame_index)
        writer.release()

    return detections


def video_inference_pipeline(
    model,
    reader,
    writer=None,
    max_frames=None,
    progress_every: int = 50,
):
    """Обработка видео или последовательности кадров: последовательный инференс."""
    results = {}
    processed = 0

    #if writer is not None:
        #writer.open()

    try:
        while True:
            if max_frames is not None and processed >= max_frames:
                break

            frame = reader.read_frame()
            if frame is None:
                break

            detections = model.detect(frame)
            results[processed] = detections

            if writer is not None:
                writer.write(draw_rectangles(frame, detections), processed)

            if progress_every and processed % progress_every == 0:
                print(f"[frame {processed}] найдено объектов: {len(detections)}")

            processed += 1
    finally:
        if hasattr(reader, "release"):
            reader.release()
        if writer is not None:
            writer.release()

    return results


def validation_pipeline(
    model,
    reader,
    ground_truth: dict,
    iou_threshold: float = 0.5,
    writer=None,
    max_frames=None,
    progress_every: int = 100,
) -> tuple[int, dict]:
    """Валидация модели на видео или последовательности кадров с расчетом TPR и FDR."""
    total_tp = total_fp = total_fn = 0
    processed = 0

    try:
        while True:
            if max_frames is not None and processed >= max_frames:
                break

            frame = reader.read_frame()
            if frame is None:
                break

            detections = model.detect(frame)
            gt_boxes = ground_truth.get(processed, [])
            tp, fp, fn = calculate_frame_stats(gt_boxes, detections, iou_threshold)
            total_tp += tp
            total_fp += fp
            total_fn += fn

            if progress_every and processed % progress_every == 0:
                print(f"[frame {processed}] GT={len(gt_boxes)} det={len(detections)} TP={tp} FP={fp} FN={fn}")

            if writer is not None:
                writer.write(draw_rectangles(frame, detections), processed)

            processed += 1
    finally:
        if hasattr(reader, "release"):
            reader.release()
        if writer is not None:
            writer.release()

    metrics = calculate_metrics(total_tp, total_fp, total_fn)
    return processed, metrics