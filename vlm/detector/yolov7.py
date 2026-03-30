from typing import List, Optional

import numpy as np
import torch
from ultralytics import YOLO

from vlm.coco_classes import COCO_CLASSES
from vlm.detector.detections import ObjectDetections

from ..server_wrapper import ServerMixin, host_model, send_request, str_to_image

YOLO11_WEIGHTS = "yolo11n.pt"


class YOLOv7:
    def __init__(
        self, weights: str = YOLO11_WEIGHTS, image_size: int = 640, half_precision: bool = True
    ):
        self.image_size = image_size
        self.half_precision = half_precision
        self.model = YOLO(weights)

    def predict(
        self,
        image: np.ndarray,
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
        classes: Optional[List[str]] = None,
        agnostic_nms: bool = False,
    ) -> ObjectDetections:
        print("ultralytics yolo11 is detecting")
        class_ids = None
        if classes:
            class_ids = [COCO_CLASSES.index(c) for c in classes if c in COCO_CLASSES]
            if not class_ids:
                return ObjectDetections(
                    torch.empty((0, 4), dtype=torch.float32),
                    torch.empty((0,), dtype=torch.float32),
                    [],
                    image_source=image,
                    fmt="xyxy",
                )

        results = self.model.predict(
            source=image,
            imgsz=self.image_size,
            conf=conf_thres,
            iou=iou_thres,
            classes=class_ids,
            agnostic_nms=agnostic_nms,
            verbose=False,
        )
        result = results[0]
        if result.boxes is None or len(result.boxes) == 0:
            return ObjectDetections(
                torch.empty((0, 4), dtype=torch.float32),
                torch.empty((0,), dtype=torch.float32),
                [],
                image_source=image,
                fmt="xyxy",
            )

        boxes = result.boxes.xyxy.detach().cpu().to(torch.float32)
        boxes[:, [0, 2]] /= float(image.shape[1])
        boxes[:, [1, 3]] /= float(image.shape[0])
        logits = result.boxes.conf.detach().cpu().to(torch.float32)
        cls_ids = result.boxes.cls.detach().cpu().to(torch.int64).tolist()
        names = result.names
        phrases = [
            names[int(idx)] if isinstance(names, dict) else names[int(idx)]
            for idx in cls_ids
        ]
        return ObjectDetections(boxes, logits, phrases, image_source=image, fmt="xyxy")


class YOLOv7Client:
    def __init__(self, port: int = 12184):
        self.url = f"http://localhost:{port}/yolov7"

    def predict(
        self,
        image_numpy: np.ndarray,
        agnostic_nms: bool = True,
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
        classes: Optional[List[str]] = None,
    ) -> ObjectDetections:
        response = send_request(
            self.url,
            image=image_numpy,
            agnostic_nms=agnostic_nms,
            conf_thres=conf_thres,
            iou_thres=iou_thres,
            classes=classes,
        )
        detections = ObjectDetections.from_json(response, image_source=image_numpy)
        return detections


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=12184)
    args = parser.parse_args()

    print("Loading model...")

    class YOLOv7Server(ServerMixin, YOLOv7):
        def process_payload(self, payload: dict) -> dict:
            agnostic_nms = payload["agnostic_nms"]
            conf_thres = payload["conf_thres"]
            iou_thres = payload["iou_thres"]
            classes = payload.get("classes")
            image = str_to_image(payload["image"])
            return self.predict(
                image,
                classes=classes,
                agnostic_nms=agnostic_nms,
                conf_thres=conf_thres,
                iou_thres=iou_thres,
            ).to_json()

    yolov7 = YOLOv7Server()
    print("Model loaded!")
    print(f"Hosting on port {args.port}...")
    host_model(yolov7, name="yolov7", port=args.port)
