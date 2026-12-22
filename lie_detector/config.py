from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    camera_width: int = 640
    camera_height: int = 480
    camera_fps: float = 30.0
    screen_width: int = 640
    screen_height: int = 480
    detector_model: str = "/root/models/yolov8n_face.mud"
    landmarks_model: str = "/root/models/face_landmarks.mud"
    emotion_model: str = "/root/models/face_emotion.mud"
    detect_confidence: float = 0.5
    detect_iou: float = 0.45
    landmarks_confidence: float = 0.5
    emotion_interval: float = 0.2
    minimum_landmark_fps: float = 15.0
    busy_path: str = "/maixapp/modelbest/run/busy"
    font_path: str = "/maixapp/share/font/SourceHanSansCN-Regular.otf"
