import numpy as np

from src.common import clip
from src.models.base import Detection


class YoloDetector:
    def __init__(self, weights, device, imgsz, conf, iou, max_det):
        from ultralytics import YOLO

        self.model = YOLO(str(weights), task="detect")
        self.options = dict(device=device, imgsz=imgsz, conf=conf, iou=iou,
                            max_det=max_det, verbose=False, agnostic_nms=False)
        self.person = [int(i) for i, name in self.model.names.items() if name == "person"]
        if len(self.person) != 1:
            raise ValueError(f"Expected one person class, found {self.model.names}")

    def predict(self, image):
        return self.predict_batch([image])[0]

    def predict_batch(self, images):
        sources = [np.ascontiguousarray(np.asarray(image.convert("RGB"))[:, :, ::-1]) for image in images]
        results = self.model.predict(sources, classes=self.person, **self.options)
        detections = []
        for image, result in zip(images, results, strict=True):
            rows = []
            # Ultralytics returns xyxy in original image pixels after inverse letterbox.
            for x1, y1, x2, y2, score, _ in result.boxes.data.cpu().tolist():
                bbox = clip((x1, y1, x2, y2), image.width, image.height)
                if bbox and 0 <= score <= 1:
                    rows.append(Detection(bbox, score))
            detections.append(rows)
        return detections
