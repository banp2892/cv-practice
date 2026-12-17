import cv2

def draw_rectangles(image, detections):
    result = image.copy()
    for det in detections:
        x1, y1, x2, y2 = det["box"]
        label = f'{det["class_name"]} {det["confidence"]:.2f}'
        cv2.rectangle(result, (x1, y1), (x2, y2), (40, 220, 40), 2)
        cv2.putText(
            result,
            label,
            (x1, max(y1 - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (40, 220, 40),
            2,
            cv2.LINE_AA,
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

            try:
                frame = reader.read_frame()
            except ValueError:
                break

            if frame is None:
                break

            detections = model.detect(frame)
            results[processed] = detections

            if writer is not None:
                writer.write(frame, draw_rectangles(frame, detections)) # @todo не рисует квадратики на изображении!

            if progress_every and processed % progress_every == 0:
                print(f"[frame {processed}] найдено объектов: {len(detections)}")

            processed += 1
    finally:
        if hasattr(reader, "release"):
            reader.release()
        if writer is not None:
            writer.release()

    return results