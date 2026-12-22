from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from statistics import median, pvariance

from .vision import VisionSample


LEFT_EYE = (33, 160, 158, 133, 153, 144)
RIGHT_EYE = (362, 385, 387, 263, 373, 380)
MICRO_CHANNELS = ("brow_raise", "mouth_open", "mouth_width", "mouth_asymmetry")


@dataclass
class BehaviorEvent:
    kind: str
    start: float
    end: float
    duration_ms: float
    peak: float
    frames: int
    fps: float
    channels: tuple[str, ...] = ()
    emotions: dict[str, float] = field(default_factory=dict)
    measured: bool = True
    reason: str = ""
    peak_ts: float | None = None


@dataclass
class FeatureFrame:
    ts: float
    values: dict[str, float]
    events: list[BehaviorEvent]
    quality: float
    fps: float
    reason: str = ""


def _point(points: list[float], index: int) -> tuple[float, float]:
    return float(points[index * 2]), float(points[index * 2 + 1])


def _distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _clip(value: float, low: float = -1.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _ear(points: list[float], indices: tuple[int, ...]) -> float:
    corner_a, upper_a, upper_b, corner_b, lower_b, lower_a = indices
    width = _distance(_point(points, corner_a), _point(points, corner_b))
    if width <= 1e-6:
        raise ValueError("invalid eye geometry")
    vertical = _distance(_point(points, upper_a), _point(points, lower_a))
    vertical += _distance(_point(points, upper_b), _point(points, lower_b))
    return vertical / (2.0 * width)


def _gaze(points: list[float], indices: tuple[int, ...], iris: int) -> tuple[float, float]:
    corner_a, upper_a, upper_b, corner_b, lower_b, lower_a = indices
    a = _point(points, corner_a)
    b = _point(points, corner_b)
    center = _point(points, iris)
    half_width = max(_distance(a, b) / 2.0, 1e-6)
    upper_y = (_point(points, upper_a)[1] + _point(points, upper_b)[1]) / 2.0
    lower_y = (_point(points, lower_a)[1] + _point(points, lower_b)[1]) / 2.0
    half_height = max(abs(lower_y - upper_y) / 2.0, half_width * 0.15)
    x = (center[0] - (a[0] + b[0]) / 2.0) / half_width
    y = (center[1] - (a[1] + b[1]) / 2.0) / half_height
    return _clip(x), _clip(y)


def compute_face_metrics(points: list[float]) -> dict[str, float]:
    if len(points) < 956:
        raise ValueError("478 landmarks required")
    face_width = _distance(_point(points, 234), _point(points, 454))
    if face_width <= 1e-6:
        raise ValueError("invalid face geometry")

    ear_left = _ear(points, LEFT_EYE)
    ear_right = _ear(points, RIGHT_EYE)
    gaze_left = _gaze(points, LEFT_EYE, 468)
    gaze_right = _gaze(points, RIGHT_EYE, 473)
    gaze_x = (gaze_left[0] + gaze_right[0]) / 2.0
    gaze_y = (gaze_left[1] + gaze_right[1]) / 2.0

    left_eye = _point(points, 33)
    left_eye_outer = _point(points, 133)
    right_eye = _point(points, 362)
    right_eye_outer = _point(points, 263)
    left_eye_y = (left_eye[1] + left_eye_outer[1]) / 2.0
    right_eye_y = (right_eye[1] + right_eye_outer[1]) / 2.0
    brow_raise = (
        abs(_point(points, 105)[1] - left_eye_y)
        + abs(_point(points, 334)[1] - right_eye_y)
    ) / (2.0 * face_width)

    mouth_a = _point(points, 61)
    mouth_b = _point(points, 291)
    mouth_open = _distance(_point(points, 13), _point(points, 14)) / face_width
    mouth_width = _distance(mouth_a, mouth_b) / face_width
    mouth_asymmetry = abs(mouth_a[1] - mouth_b[1]) / face_width

    face_center = (
        (_point(points, 234)[0] + _point(points, 454)[0]) / 2.0,
        (_point(points, 234)[1] + _point(points, 454)[1]) / 2.0,
    )
    nose = _point(points, 4)
    eye_y = (left_eye_y + right_eye_y) / 2.0
    head_x = (nose[0] - face_center[0]) / face_width
    head_y = (nose[1] - eye_y) / face_width
    head_roll = math.atan2(right_eye_y - left_eye_y, right_eye[0] - left_eye[0])

    metrics = {
        "ear_left": ear_left,
        "ear_right": ear_right,
        "ear_mean": (ear_left + ear_right) / 2.0,
        "gaze_x": gaze_x,
        "gaze_y": gaze_y,
        "gaze_left": max(0.0, -gaze_x),
        "gaze_right": max(0.0, gaze_x),
        "gaze_up": max(0.0, -gaze_y),
        "gaze_down": max(0.0, gaze_y),
        "brow_raise": brow_raise,
        "mouth_open": mouth_open,
        "mouth_width": mouth_width,
        "mouth_asymmetry": mouth_asymmetry,
        "head_x": head_x,
        "head_y": head_y,
        "head_roll": head_roll,
    }
    if not all(math.isfinite(value) for value in metrics.values()):
        raise ValueError("non-finite face metrics")
    return metrics


class MouthActivityGate:
    def __init__(self):
        self._reference = 0.02
        self._scale = 0.005
        self._history: deque[tuple[float, float]] = deque()
        self._last_value: float | None = None
        self.motion = 0.0
        self.range = 0.0
        self._votes = 0

    def set_baseline(self, mouth_open: float, scale: float):
        self._reference = mouth_open
        self._scale = max(scale, 1e-6)

    def reset(self):
        self._history.clear()
        self._last_value = None
        self.motion = 0.0
        self.range = 0.0
        self._votes = 0

    def update(self, ts: float, mouth_open: float) -> bool:
        self.motion = abs(mouth_open - self._last_value) if self._last_value is not None else 0.0
        self._last_value = mouth_open
        self._history.append((ts, mouth_open))
        while self._history and ts - self._history[0][0] > 0.5:
            self._history.popleft()
        values = [value for _, value in self._history]
        self.range = max(values) - min(values)
        threshold = self._reference + max(0.015, 2.0 * self._scale)
        active = mouth_open > threshold or (self.motion > 0.003 and mouth_open > self._reference + 0.005)
        self._votes = self._votes + 1 if active else 0
        return self._votes >= 2


class FeatureExtractor:
    def __init__(self):
        self._mouth_gate = MouthActivityGate()
        self._references: dict[str, float] = {}
        self._scales: dict[str, float] = {}
        self._eye_open: float | None = None
        self._eye_samples: list[float] = []
        self._closed_votes = 0
        self._in_blink = False
        self._blink_start = 0.0
        self._blink_times: deque[float] = deque()
        self._gaze_history: deque[tuple[float, float, float]] = deque()
        self._head_history: deque[tuple[float, float, float, float]] = deque()
        self._last_head: tuple[float, float, float] | None = None
        self._first_valid_ts: float | None = None
        self._micro_active = False
        self._micro_start = 0.0
        self._micro_frames = 0
        self._micro_peak = 0.0
        self._micro_channels: set[str] = set()
        self._micro_emotions: dict[str, float] = {}
        self._micro_peak_ts = 0.0

    def set_baseline(self, values: dict[str, float], scales: dict[str, float]):
        self._references = dict(values)
        self._scales = dict(scales)
        eye_open = values.get("ear_mean")
        if eye_open is not None and eye_open > 0:
            self._eye_open = eye_open
        if "mouth_open" in values:
            self._mouth_gate.set_baseline(values["mouth_open"], scales.get("mouth_open", 0.005))

    def reset_answer(self):
        self._closed_votes = 0
        self._in_blink = False
        self._blink_start = 0.0
        self._blink_times.clear()
        self._gaze_history.clear()
        self._head_history.clear()
        self._last_head = None
        self._first_valid_ts = None
        self._micro_active = False
        self._micro_frames = 0
        self._micro_peak = 0.0
        self._micro_channels = set()
        self._micro_emotions = {}
        self._micro_peak_ts = 0.0
        self._mouth_gate.reset()

    def _invalid(self, sample: VisionSample, reason: str) -> FeatureFrame:
        self._closed_votes = 0
        self._in_blink = False
        self._last_head = None
        self._mouth_gate.reset()
        events = []
        if self._micro_active:
            events.append(self._finish_micro(sample, "关键点丢失"))
        return FeatureFrame(sample.ts, {}, events, 0.0, sample.fps, reason)

    def _update_blink(self, sample: VisionSample, ear: float) -> list[BehaviorEvent]:
        if self._eye_open is None:
            self._eye_samples.append(ear)
            if len(self._eye_samples) >= 20:
                self._eye_open = median(self._eye_samples[-60:])
            return []
        close_threshold = self._eye_open * 0.65
        open_threshold = self._eye_open * 0.80
        events: list[BehaviorEvent] = []
        if ear < close_threshold:
            if self._closed_votes == 0:
                self._blink_start = sample.ts
            self._closed_votes += 1
            if self._closed_votes >= 2:
                self._in_blink = True
        elif not self._in_blink:
            self._closed_votes = 0
        elif ear >= open_threshold:
            duration = sample.ts - self._blink_start
            kind = "blink" if duration <= 1.0 else "eye_closure"
            events.append(BehaviorEvent(
                kind=kind,
                start=self._blink_start,
                end=sample.ts,
                duration_ms=duration * 1000.0,
                peak=ear,
                frames=self._closed_votes,
                fps=sample.fps,
                channels=("ear_mean",),
                emotions=dict(sample.emotions),
                measured=True,
            ))
            self._blink_times.append(sample.ts)
            self._closed_votes = 0
            self._in_blink = False
        return events

    def _finish_micro(self, sample: VisionSample, reason: str = "") -> BehaviorEvent:
        duration = sample.ts - self._micro_start
        measured = not reason and self._micro_frames >= 3 and sample.fps >= 15.0 and duration <= 0.5
        if not reason:
            if self._micro_frames < 3:
                reason = "有效帧不足"
            elif sample.fps < 15.0:
                reason = "帧率不足"
            elif duration > 0.5:
                reason = "持续超过500ms"
        kind = "microexpression" if measured else "microexpression_candidate"
        event = BehaviorEvent(
            kind=kind,
            start=self._micro_start,
            end=sample.ts,
            duration_ms=duration * 1000.0,
            peak=self._micro_peak,
            frames=self._micro_frames,
            fps=sample.fps,
            channels=tuple(sorted(self._micro_channels)),
            emotions=dict(self._micro_emotions),
            measured=measured,
            reason=reason,
            peak_ts=self._micro_peak_ts,
        )
        self._micro_active = False
        self._micro_frames = 0
        self._micro_peak = 0.0
        self._micro_channels = set()
        self._micro_emotions = {}
        self._micro_peak_ts = 0.0
        return event

    def _update_micro(self, sample: VisionSample, values: dict[str, float]) -> list[BehaviorEvent]:
        if not self._references or not all(name in self._references for name in MICRO_CHANNELS):
            return []
        active = set()
        peak = 0.0
        for name in MICRO_CHANNELS:
            scale = max(abs(self._scales.get(name, 0.0)), 1e-6)
            deviation = abs(values[name] - self._references[name]) / scale
            if deviation >= 2.0:
                active.add(name)
            peak = max(peak, deviation)
        if active:
            if not self._micro_active:
                self._micro_active = True
                self._micro_start = sample.ts
                self._micro_frames = 0
                self._micro_peak = 0.0
                self._micro_channels = set()
                self._micro_emotions = {}
                self._micro_peak_ts = 0.0
            self._micro_frames += 1
            self._micro_channels.update(active)
            if peak >= self._micro_peak:
                self._micro_peak = peak
                self._micro_emotions = dict(sample.emotions)
                self._micro_peak_ts = sample.ts
            return []
        if self._micro_active:
            return [self._finish_micro(sample)]
        return []

    def update(self, sample: VisionSample) -> FeatureFrame:
        if sample.quality <= 0 or len(sample.landmarks) < 956:
            return self._invalid(sample, sample.reason or "人脸数据无效")
        try:
            values = compute_face_metrics(sample.landmarks)
        except (ValueError, IndexError):
            return self._invalid(sample, "人脸几何数据无效")

        mouth_speaking = self._mouth_gate.update(sample.ts, values["mouth_open"])
        values["mouth_motion"] = self._mouth_gate.motion
        values["mouth_range"] = self._mouth_gate.range
        values["mouth_speaking"] = float(mouth_speaking)
        if self._first_valid_ts is None:
            self._first_valid_ts = sample.ts
        events = self._update_blink(sample, values["ear_mean"])
        events.extend(self._update_micro(sample, values))

        self._gaze_history.append((sample.ts, values["gaze_x"], values["gaze_y"]))
        while self._gaze_history and sample.ts - self._gaze_history[0][0] > 5.0:
            self._gaze_history.popleft()
        for name, condition in (
            ("gaze_left_ratio", lambda x, y: x < -0.25),
            ("gaze_right_ratio", lambda x, y: x > 0.25),
            ("gaze_up_ratio", lambda x, y: y < -0.25),
            ("gaze_down_ratio", lambda x, y: y > 0.25),
        ):
            values[name] = sum(bool(condition(x, y)) for _, x, y in self._gaze_history) / len(self._gaze_history)

        head = (values["head_x"], values["head_y"], values["head_roll"])
        if self._last_head is None:
            values["head_motion"] = 0.0
        else:
            values["head_motion"] = math.hypot(head[0] - self._last_head[0], head[1] - self._last_head[1])
            values["head_motion"] += abs(head[2] - self._last_head[2]) / math.pi
        self._last_head = head
        self._head_history.append((sample.ts, *head))
        while self._head_history and sample.ts - self._head_history[0][0] > 5.0:
            self._head_history.popleft()
        values["head_variance"] = sum(
            pvariance(row[index] for row in self._head_history) for index in (1, 2, 3)
        ) / 3.0 if len(self._head_history) >= 2 else 0.0

        elapsed = max(10.0, min(60.0, sample.ts - self._first_valid_ts))
        while self._blink_times and sample.ts - self._blink_times[0] > 60.0:
            self._blink_times.popleft()
        values["blink_count"] = float(len(self._blink_times))
        values["blink_rate"] = len(self._blink_times) * 60.0 / elapsed
        return FeatureFrame(sample.ts, values, events, sample.quality, sample.fps)
