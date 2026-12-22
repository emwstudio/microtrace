from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass
from statistics import median

from .audio import AudioSummary
from .features import BehaviorEvent, FeatureFrame
from .scoring import WindowSummary


FACE_CHANNELS = (
    "ear_mean", "blink_rate", "gaze_up_ratio", "gaze_down_ratio", "gaze_left_ratio",
    "gaze_right_ratio", "brow_raise", "mouth_open", "mouth_width", "mouth_asymmetry",
    "head_motion", "head_variance",
)
AUDIO_CHANNELS = ("speech_ratio", "pause_count", "pause_total", "mean_pause", "response_latency", "rms_cv", "pitch_median", "pitch_cv")
MINIMUM_SCALES = {
    "ear_mean": 0.02, "blink_rate": 3.0,
    "gaze_up_ratio": 0.05, "gaze_down_ratio": 0.05,
    "gaze_left_ratio": 0.05, "gaze_right_ratio": 0.05,
    "brow_raise": 0.01, "mouth_open": 0.01, "mouth_width": 0.01,
    "mouth_asymmetry": 0.01, "head_motion": 0.005, "head_variance": 0.0005,
    "microexpression_peak": 1.0, "speech_ratio": 0.08, "pause_count": 1.0,
    "pause_total": 0.3, "mean_pause": 0.2, "response_latency": 0.3, "rms_cv": 0.05,
    "pitch_median": 8.0, "pitch_cv": 0.03,
}


@dataclass
class _CurrentAnswer:
    answer_id: str
    frames: deque[FeatureFrame]
    events: list[BehaviorEvent]
    audio: AudioSummary | None = None


class Baseline:
    def __init__(self, calibration_seconds: float = 30.0, required_neutral_answers: int = 2):
        self.calibration_seconds = calibration_seconds
        self.required_neutral_answers = required_neutral_answers
        self._start_ts: float | None = None
        self._last_ts: float | None = None
        self._face_samples: dict[str, list[float]] = {}
        self._neutral_answers: dict[str, AudioSummary] = {}
        self._complete = False
        self._values: dict[str, float] = {}
        self._scales: dict[str, float] = {}
        self._current: _CurrentAnswer | None = None

    @property
    def complete(self) -> bool:
        return self._complete

    @property
    def values(self) -> dict[str, float]:
        return dict(self._values)

    @property
    def scales(self) -> dict[str, float]:
        return dict(self._scales)

    @property
    def progress(self) -> float:
        if self._complete:
            return 1.0
        if self._start_ts is None or self._last_ts is None:
            return 0.0
        return min(1.0, max(0.0, (self._last_ts - self._start_ts) / self.calibration_seconds))

    @property
    def calibration_reason(self) -> str:
        if self._complete:
            return ""
        if self._start_ts is None:
            return "开始30秒个人校准"
        if self.progress < 1.0:
            return "保持自然状态并完成两段中性回答" if self.required_neutral_answers else "保持自然状态，正在自动校准"
        if len(self._face_samples.get("ear_mean", [])) < 10:
            return "需要至少10帧有效正脸"
        return "请完成两段中性回答"

    def _maybe_complete(self) -> bool:
        if self._complete:
            return True
        enough_time = self._start_ts is not None and self._last_ts is not None
        enough_time = enough_time and self._last_ts - self._start_ts >= self.calibration_seconds
        minimum_faces = 1 if self.calibration_seconds <= 0 else 10
        enough_faces = len(self._face_samples.get("ear_mean", [])) >= minimum_faces
        if not enough_time or not enough_faces or len(self._neutral_answers) < self.required_neutral_answers:
            return False
        for name, samples in self._face_samples.items():
            valid = [value for value in samples if math.isfinite(value)]
            if not valid:
                continue
            center = median(valid)
            mad = median(abs(value - center) for value in valid)
            self._values[name] = center
            self._scales[name] = max(MINIMUM_SCALES.get(name, 0.01), 1.4826 * mad)
        audio_samples = list(self._neutral_answers.values())
        for name in AUDIO_CHANNELS:
            valid = [getattr(sample, name) for sample in audio_samples]
            valid = [float(value) for value in valid if value is not None and math.isfinite(float(value))]
            if valid:
                center = median(valid)
                mad = median(abs(value - center) for value in valid)
                self._values[name] = center
                self._scales[name] = max(MINIMUM_SCALES[name], 1.4826 * mad)
        self._values["microexpression_peak"] = 0.0
        self._scales["microexpression_peak"] = MINIMUM_SCALES["microexpression_peak"]
        self._complete = True
        return True

    def calibrate(self, sample: FeatureFrame | AudioSummary, ts: float | None = None) -> bool:
        if self._complete:
            return True
        if isinstance(sample, FeatureFrame):
            now = sample.ts if ts is None else ts
            if sample.quality > 0:
                for name in FACE_CHANNELS:
                    value = sample.values.get(name)
                    if value is not None and math.isfinite(value):
                        self._face_samples.setdefault(name, []).append(value)
        elif isinstance(sample, AudioSummary):
            now = time.monotonic() if ts is None else ts
            has_speech = sample.subject_speech_frames is None or sample.subject_speech_frames > 0
            if sample.answer_id and sample.duration > 0 and has_speech:
                self._neutral_answers[sample.answer_id] = sample
        else:
            raise TypeError("FeatureFrame or AudioSummary required")
        if self._start_ts is None:
            self._start_ts = now
        self._last_ts = now
        return self._maybe_complete()

    def start_answer(self, answer_id: str):
        self._current = _CurrentAnswer(str(answer_id), deque(maxlen=1800), [])

    def add_current(self, frame: FeatureFrame):
        if self._current is None:
            return
        self._current.frames.append(frame)
        self._current.events.extend(frame.events)
        if len(self._current.events) > 500:
            del self._current.events[:-500]

    def add_audio(self, summary: AudioSummary):
        if self._current is None:
            return
        if summary.answer_id and summary.answer_id != self._current.answer_id:
            return
        self._current.audio = summary

    def summary(self, answer_id: str) -> WindowSummary:
        if self._current is None or self._current.answer_id != str(answer_id):
            raise ValueError("unknown current answer_id")
        current = self._current
        values: dict[str, float] = {}
        for name in FACE_CHANNELS:
            samples = [frame.values[name] for frame in current.frames if name in frame.values]
            if samples:
                values[name] = max(samples) if name == "blink_rate" else median(samples)
        measured = [event for event in current.events if event.kind == "microexpression" and event.measured]
        values["microexpression_count"] = float(len(measured))
        values["microexpression_peak"] = max((event.peak for event in measured), default=0.0)
        if (
            current.audio is not None
            and current.audio.frame_count > 0
            and current.audio.duration > 0
            and (current.audio.subject_speech_frames is None or current.audio.subject_speech_frames > 0)
        ):
            for name in AUDIO_CHANNELS:
                value = getattr(current.audio, name)
                if value is not None:
                    values[name] = float(value)
        quality = sum(frame.quality for frame in current.frames) / len(current.frames) if current.frames else 0.0
        fps_values = [frame.fps for frame in current.frames if frame.fps > 0]
        fps = median(fps_values) if fps_values else 0.0
        frame_duration = current.frames[-1].ts - current.frames[0].ts if len(current.frames) >= 2 else 0.0
        audio_duration = current.audio.duration if current.audio else 0.0
        return WindowSummary(
            answer_id=current.answer_id,
            values=values,
            baseline=self.values,
            scales=self.scales,
            quality=quality,
            fps=fps,
            duration=max(frame_duration, audio_duration),
            baseline_complete=self._complete,
        )
