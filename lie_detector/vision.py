from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
from typing import Any

from .config import Config


@dataclass
class VisionSample:
    ts: float
    frame: Any
    fps: float
    quality: float
    face_box: tuple[int, int, int, int] | None = None
    landmarks: list[float] = field(default_factory=list)
    points_z: list[float] = field(default_factory=list)
    emotions: dict[str, float] = field(default_factory=dict)
    face_count: int = 0
    reason: str = ""


class VisionAnalyzer:
    def __init__(self, config: Config):
        from maix import camera, nn

        self.config = config
        self._closed = False
        self._last_ts = 0.0
        self._fps = 0.0
        detector_type = nn.YOLO11 if "yolo11" in os.path.basename(config.detector_model) else nn.YOLOv8
        self._detector = detector_type(model=config.detector_model, dual_buff=False)
        self._landmarks = nn.FaceLandmarks(model=config.landmarks_model)
        self._camera = camera.Camera(
            self._detector.input_width(),
            self._detector.input_height(),
            self._detector.input_format(),
            fps=config.camera_fps,
        )

    @staticmethod
    def select_face(objects: list[Any]) -> tuple[Any | None, int]:
        count = len(objects)
        if not objects:
            return None, 0
        return max(objects, key=lambda obj: obj.w * obj.h), count

    def read(self) -> VisionSample:
        if self._closed:
            raise RuntimeError("VisionAnalyzer is closed")

        frame = self._camera.read()
        ts = time.monotonic()
        if self._last_ts > 0:
            elapsed = ts - self._last_ts
            if elapsed > 0:
                instant_fps = 1.0 / elapsed
                self._fps = instant_fps if self._fps == 0 else self._fps * 0.85 + instant_fps * 0.15
        self._last_ts = ts

        objects = self._detector.detect(
            frame,
            conf_th=self.config.detect_confidence,
            iou_th=self.config.detect_iou,
            sort=1,
        )
        face, face_count = self.select_face(objects)
        if face is None:
            return VisionSample(ts, frame, self._fps, 0.0, face_count=0, reason="未检测到人脸")

        if not all(math.isfinite(value) for value in (face.x, face.y, face.w, face.h, face.score)):
            return VisionSample(ts, frame, self._fps, 0.0, face_count=face_count, reason="人脸数据包含非有限值")
        box = (face.x, face.y, face.w, face.h)
        standardized = self._landmarks.crop_image(frame, face.x, face.y, face.w, face.h, face.points)
        result = self._landmarks.detect(standardized, self.config.landmarks_confidence, True, False) if standardized else None
        if not result or not result.valid or len(result.points) < 956:
            return VisionSample(
                ts,
                frame,
                self._fps,
                0.0,
                box,
                face_count=face_count,
                reason="人脸关键点质量不足",
            )
        if not math.isfinite(float(result.score)) or not all(math.isfinite(value) for value in result.points[:956]):
            return VisionSample(
                ts,
                frame,
                self._fps,
                0.0,
                box,
                face_count=face_count,
                reason="人脸关键点包含非有限值",
            )
        if not all(math.isfinite(value) for value in result.points_z[:478]):
            return VisionSample(
                ts,
                frame,
                self._fps,
                0.0,
                box,
                face_count=face_count,
                reason="人脸深度包含非有限值",
            )
            return VisionSample(
                ts,
                frame,
                self._fps,
                0.0,
                box,
                face_count=face_count,
                reason="人脸关键点质量不足",
            )

        quality = min(float(face.score), float(result.score)) if face_count == 1 else 0.0
        reason = "" if face_count == 1 else "检测到多张人脸"
        return VisionSample(
            ts=ts,
            frame=frame,
            fps=self._fps,
            quality=quality,
            face_box=box,
            landmarks=list(result.points[:956]),
            points_z=list(result.points_z[:478]),
            face_count=face_count,
            reason=reason,
        )

    def close(self):
        if self._closed:
            return
        self._closed = True
        for name in ("_landmarks", "_detector", "_camera"):
            resource = getattr(self, name, None)
            if resource is not None and hasattr(resource, "close"):
                resource.close()
            setattr(self, name, None)
