from __future__ import annotations

import math
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass
from functools import wraps
from statistics import median
from typing import Any

import numpy as np


def synchronized(method):
    @wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return wrapper


TARGET_SAMPLE_RATE = 16000
UNIT_SAMPLES = 16000


@dataclass
class AudioChunk:
    ts: float
    pcm: np.ndarray
    rms: float
    voiced: bool
    valid: bool = True
    pitch_hz: float | None = None


@dataclass
class AudioSummary:
    answer_id: str = ""
    speech_ratio: float = 0.0
    pause_count: int = 0
    pause_total: float = 0.0
    mean_pause: float = 0.0
    response_latency: float | None = None
    rms_cv: float = 0.0
    duration: float = 0.0
    noise_rms: float = 0.0
    vad_threshold: float = 0.01
    frame_count: int = 0
    pitch_hz: float | None = None
    pitch_median: float | None = None
    pitch_cv: float | None = None
    subject_speech_frames: int | None = None
    raw_voiced: bool = False
    subject_voiced: bool = False
    speaker_active: bool = False


class PCMUnitBuffer:
    def __init__(self):
        self._buffer = np.empty(0, dtype=np.float32)

    def add(self, pcm: np.ndarray) -> list[np.ndarray]:
        if pcm.size == 0:
            return []
        self._buffer = np.concatenate((self._buffer, pcm.astype(np.float32, copy=False)))
        units = []
        while self._buffer.size >= UNIT_SAMPLES:
            units.append(self._buffer[:UNIT_SAMPLES].copy())
            self._buffer = self._buffer[UNIT_SAMPLES:].copy()
        return units

    @property
    def pending_samples(self) -> int:
        return int(self._buffer.size)


def pcm_s16le_to_float(data: bytes) -> np.ndarray:
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0


def resample_pcm(pcm: np.ndarray, source_rate: int, target_rate: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    samples = pcm.astype(np.float32, copy=False)
    if source_rate <= 0 or target_rate <= 0:
        raise ValueError("sample rates must be positive")
    if source_rate == target_rate:
        return samples.copy()
    output_size = int(round(samples.size * target_rate / source_rate))
    if output_size == 0:
        return np.empty(0, dtype=np.float32)
    source_positions = np.arange(samples.size, dtype=np.float64)
    target_positions = np.arange(output_size, dtype=np.float64) * source_rate / target_rate
    return np.interp(target_positions, source_positions, samples).astype(np.float32)


def estimate_pitch(pcm: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE, min_rms: float = 0.01) -> float | None:
    samples = pcm.astype(np.float32, copy=False)
    if sample_rate > 8000:
        factor = max(1, int(round(sample_rate / 8000)))
        samples = samples[::factor]
        sample_rate = sample_rate // factor
    if samples.size < 160 or sample_rate != 8000:
        return None
    samples = samples - float(np.mean(samples))
    rms = float(np.sqrt(np.mean(np.square(samples))))
    if not math.isfinite(rms) or rms < min_rms:
        return None
    fft_size = 1 << (2 * samples.size - 1).bit_length()
    spectrum = np.fft.rfft(samples, n=fft_size)
    autocorrelation = np.fft.irfft(spectrum * np.conj(spectrum), n=fft_size)[:samples.size]
    if autocorrelation[0] <= 1e-12:
        return None
    lag_min = max(2, int(sample_rate / 420.0))
    lag_max = min(samples.size - 2, int(sample_rate / 70.0))
    if lag_max <= lag_min:
        return None
    normalized = autocorrelation / autocorrelation[0]
    candidates = normalized[lag_min:lag_max + 1]
    lag = int(np.argmax(candidates)) + lag_min
    strength = float(normalized[lag])
    if not math.isfinite(strength) or strength < 0.35:
        return None
    denominator = autocorrelation[lag - 1] - 2 * autocorrelation[lag] + autocorrelation[lag + 1]
    delta = 0.0
    if abs(denominator) > 1e-12:
        delta = 0.5 * (autocorrelation[lag - 1] - autocorrelation[lag + 1]) / denominator
        delta = max(-0.5, min(0.5, float(delta)))
    pitch = sample_rate / (lag + delta)
    return pitch if 70.0 <= pitch <= 420.0 else None


class AudioAnalyzer:
    def __init__(self, recorder: Any = None, sample_rate: int = TARGET_SAMPLE_RATE, noise_rms: float | None = None):
        self._recorder = recorder
        self._lock = threading.RLock()
        self.sample_rate = sample_rate
        self._noise_chunks: list[float] = []
        self._calibrating = noise_rms is None
        self._noise_rms = noise_rms or 0.0
        self._vad_threshold = max(0.01, self._noise_rms * 3.0)
        self._speech_active = False
        self._speaker_active = True
        self._raw_voiced = False
        self._subject_voiced = False
        self._below_since: float | None = None
        self._pause_start: float | None = None
        self._answer_active = False
        self._answer_id = ""
        self._answer_start = 0.0
        self._last_ts = 0.0
        self._answer_rms_sum = 0.0
        self._answer_rms_squares = 0.0
        self._answer_pause_count = 0
        self._answer_pause_total = 0.0
        self._answer_speech_frames = 0
        self._answer_total_frames = 0
        self._response_latency: float | None = None
        self._answer_pitches: deque[float] = deque(maxlen=200)
        self._latest_pitch: float | None = None
        self._pitch_frame_index = 0
        self._last_summary: AudioSummary | None = None

    @property
    def calibrating(self) -> bool:
        return self._calibrating

    @property
    def vad_threshold(self) -> float:
        return self._vad_threshold

    @property
    def answer_active(self) -> bool:
        return self._answer_active

    @synchronized
    def set_speaker_active(self, active: bool):
        self._speaker_active = bool(active)
        if not active:
            self._latest_pitch = None
            self._subject_voiced = False
            self._speech_active = False
            self._below_since = None
            self._pause_start = None

    def read(self) -> AudioChunk:
        if self._recorder is None:
            raise RuntimeError("no recorder configured")
        data = self._recorder.record(100)
        if not data:
            return AudioChunk(time.monotonic(), np.empty(0, dtype=np.float32), 0.0, False, False)
        return self.process_pcm(memoryview(data).tobytes(), time.monotonic())

    @synchronized
    def process_pcm(self, data: bytes, ts: float) -> AudioChunk:
        pcm = pcm_s16le_to_float(data)
        if self.sample_rate != TARGET_SAMPLE_RATE:
            pcm = resample_pcm(pcm, self.sample_rate)
        if pcm.size == 0:
            return AudioChunk(ts, pcm, 0.0, False, False)
        rms = float(np.sqrt(np.mean(np.square(pcm))))
        self._last_ts = ts

        if self._calibrating:
            self._noise_chunks.append(rms)
            if len(self._noise_chunks) >= 20:
                self._noise_rms = median(self._noise_chunks[-20:])
                self._vad_threshold = max(0.01, self._noise_rms * 3.0)
                self._calibrating = False
            return AudioChunk(ts, pcm, rms, False)

        raw_above = rms > self._vad_threshold
        above = raw_above and self._speaker_active
        self._raw_voiced = raw_above
        self._subject_voiced = above
        if above:
            if self._pause_start is not None:
                self._record_pause(ts - self._pause_start)
                self._pause_start = None
            self._speech_active = True
            self._below_since = None
            if self._answer_active and self._response_latency is None:
                self._response_latency = max(0.0, ts - self._answer_start)
        else:
            if self._below_since is None:
                self._below_since = ts
            if self._speech_active and ts - self._below_since >= 0.3:
                self._speech_active = False
                self._pause_start = self._below_since

        if self._speaker_active and raw_above:
            if self._pitch_frame_index % 2 == 0:
                self._latest_pitch = estimate_pitch(pcm, TARGET_SAMPLE_RATE, self._vad_threshold)
        else:
            self._latest_pitch = None
        self._pitch_frame_index += 1
        if self._answer_active and self._latest_pitch is not None:
            self._answer_pitches.append(self._latest_pitch)
        if self._answer_active:
            self._answer_rms_sum += rms
            self._answer_rms_squares += rms * rms
            self._answer_total_frames += 1
            self._answer_speech_frames += int(above)
        return AudioChunk(ts, pcm, rms, above, pitch_hz=self._latest_pitch)

    def _record_pause(self, duration: float):
        if duration >= 0.4 and self._answer_active:
            self._answer_pause_count += 1
            self._answer_pause_total += duration

    @synchronized
    def start_answer(self, answer_id: str, ts: float | None = None):
        if self._answer_active:
            raise RuntimeError("an answer is already active")
        now = time.monotonic() if ts is None else ts
        self._answer_active = True
        self._answer_id = str(answer_id)
        self._answer_start = now
        self._last_ts = now
        self._answer_rms_sum = 0.0
        self._answer_rms_squares = 0.0
        self._answer_pause_count = 0
        self._answer_pause_total = 0.0
        self._answer_speech_frames = 0
        self._answer_total_frames = 0
        self._response_latency = None
        self._answer_pitches.clear()
        self._latest_pitch = None
        self._pitch_frame_index = 0
        self._speech_active = False
        self._below_since = None
        self._pause_start = None

    def _build_summary(self) -> AudioSummary:
        total = self._answer_total_frames
        mean_rms = self._answer_rms_sum / total if total else 0.0
        variance = max(0.0, self._answer_rms_squares / total - mean_rms * mean_rms) if total else 0.0
        rms_cv = math.sqrt(variance) / mean_rms if total >= 2 and mean_rms > 1e-9 else 0.0
        pitch_median = None
        pitch_cv = None
        if self._answer_pitches:
            pitch_values = list(self._answer_pitches)
            pitch_median = median(pitch_values)
            pitch_mean = sum(pitch_values) / len(pitch_values)
            pitch_variance = max(0.0, sum(value * value for value in pitch_values) / len(pitch_values) - pitch_mean * pitch_mean)
            pitch_cv = math.sqrt(pitch_variance) / pitch_mean if pitch_mean > 1e-9 else None
        return AudioSummary(
            answer_id=self._answer_id,
            speech_ratio=self._answer_speech_frames / total if total else 0.0,
            pause_count=self._answer_pause_count,
            pause_total=self._answer_pause_total,
            mean_pause=self._answer_pause_total / self._answer_pause_count if self._answer_pause_count else 0.0,
            response_latency=self._response_latency,
            rms_cv=rms_cv,
            duration=max(0.0, self._last_ts - self._answer_start),
            noise_rms=self._noise_rms,
            vad_threshold=self._vad_threshold,
            frame_count=total,
            pitch_hz=self._latest_pitch,
            pitch_median=pitch_median,
            pitch_cv=pitch_cv,
            subject_speech_frames=self._answer_speech_frames,
            raw_voiced=self._raw_voiced,
            subject_voiced=self._subject_voiced,
            speaker_active=self._speaker_active,
        )

    @synchronized
    def summary(self) -> AudioSummary:
        if not self._answer_active and self._last_summary is not None:
            return self._last_summary
        return self._build_summary()

    @synchronized
    def finish_answer(self, ts: float | None = None) -> str:
        if not self._answer_active:
            raise RuntimeError("no active answer")
        now = time.monotonic() if ts is None else ts
        self._last_ts = now
        if self._pause_start is not None:
            self._record_pause(now - self._pause_start)
            self._pause_start = None
        self._last_summary = self._build_summary()
        self._answer_active = False
        return self._answer_id

    def close(self):
        if self._recorder is None:
            return
        if hasattr(self._recorder, "finish"):
            self._recorder.finish()
        elif hasattr(self._recorder, "reset"):
            self._recorder.reset(False)
        self._recorder = None


def _send_output(output, kind, payload):
    while True:
        try:
            output.put_nowait((kind, payload))
            return
        except queue.Full:
            try:
                output.get_nowait()
            except queue.Empty:
                pass


def _recorder_process(recorder_factory, commands, output):
    recorder = None
    analyzer = None
    try:
        if recorder_factory is not None:
            recorder = recorder_factory()
        else:
            from maix import audio
            recorder = audio.Recorder(sample_rate=TARGET_SAMPLE_RATE, format=audio.Format.FMT_S16_LE, channel=1, block=True)
        analyzer = AudioAnalyzer(recorder=recorder)
        analyzer.set_speaker_active(False)
        while True:
            while True:
                try:
                    command, value = commands.get_nowait()
                except queue.Empty:
                    break
                if command == "stop":
                    return
                if command == "start":
                    analyzer.start_answer(value)
                elif command == "finish":
                    answer_id = analyzer.finish_answer()
                    _send_output(output, "finished", (answer_id, analyzer.summary()))
                elif command == "speaker":
                    analyzer.set_speaker_active(value)
            chunk = analyzer.read()
            if not chunk.valid:
                continue
            summary = analyzer.summary()
            pcm_bytes = chunk.pcm.astype(np.float32).tobytes() if summary.speaker_active else np.zeros_like(chunk.pcm, dtype=np.float32).tobytes()
            message = (
                "chunk",
                (
                    chunk.ts,
                    pcm_bytes,
                    chunk.rms,
                    chunk.voiced,
                    analyzer.calibrating,
                    analyzer.vad_threshold,
                    analyzer.answer_active,
                    summary,
                ),
            )
            _send_output(output, "chunk", message[1])
    except Exception as exc:
        _send_output(output, "error", str(exc)[:240])
    finally:
        if analyzer is not None:
            analyzer.close()


class AudioService:
    def __init__(self, recorder_factory=None):
        self._recorder_factory = recorder_factory
        self._process = None
        self._commands = None
        self._output = None
        self._summary = AudioSummary()
        self._calibrating = True
        self._vad_threshold = 0.01
        self._answer_active = False
        self._active_answer_id = ""
        self._speaker_active = False
        self._finished_id = ""
        self._pending_chunks: list[np.ndarray] = []
        self._error = ""

    @property
    def calibrating(self) -> bool:
        return self._calibrating

    @property
    def vad_threshold(self) -> float:
        return self._vad_threshold

    @property
    def answer_active(self) -> bool:
        return self._answer_active

    @property
    def error(self) -> str:
        return self._error

    @property
    def process_alive(self) -> bool:
        return self._process is not None and self._process.is_alive()

    def start(self):
        import multiprocessing as mp

        if self.process_alive:
            return
        context = mp.get_context("fork" if self._recorder_factory is not None else "spawn")
        self._commands = context.Queue(maxsize=16)
        self._output = context.Queue(maxsize=50)
        self._process = context.Process(
            target=_recorder_process,
            args=(self._recorder_factory, self._commands, self._output),
            name="lie-detector-recorder",
            daemon=True,
        )
        self._process.start()

    def _drain_messages(self) -> list[np.ndarray]:
        chunks = []
        if self._output is None:
            return chunks
        while True:
            try:
                kind, payload = self._output.get_nowait()
            except queue.Empty:
                break
            if kind == "chunk":
                _, pcm_bytes, _, _, self._calibrating, self._vad_threshold, active, summary = payload
                if self._answer_active and summary.answer_id != self._active_answer_id:
                    continue
                if not self._answer_active:
                    active = False
                self._answer_active = active
                self._summary = summary
                chunks.append(np.frombuffer(pcm_bytes, dtype=np.float32).copy())
            elif kind == "finished":
                self._finished_id, self._summary = payload
                self._answer_active = False
            elif kind == "error":
                self._error = payload
                self._answer_active = False
        return chunks

    def poll(self) -> list[np.ndarray]:
        chunks = self._pending_chunks
        self._pending_chunks = []
        chunks.extend(self._drain_messages())
        return chunks

    def summary(self) -> AudioSummary:
        return self._summary

    def set_speaker_active(self, active: bool):
        active = bool(active)
        if active == self._speaker_active:
            return
        if not self.process_alive:
            raise RuntimeError("audio recorder is not running")
        self._commands.put_nowait(("speaker", active))
        self._speaker_active = active

    def start_answer(self, answer_id: str):
        if self._answer_active:
            raise RuntimeError("an answer is already active")
        if not self.process_alive:
            raise RuntimeError("audio recorder is not running")
        self._answer_active = True
        self._active_answer_id = str(answer_id)
        self._summary = AudioSummary(answer_id=str(answer_id))
        self._commands.put_nowait(("start", str(answer_id)))

    def finish_answer(self) -> str:
        if not self._answer_active:
            raise RuntimeError("no active answer")
        answer_id = self._active_answer_id
        self._finished_id = ""
        self._commands.put_nowait(("finish", None))
        self._answer_active = False
        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline:
            self._pending_chunks.extend(self._drain_messages())
            if self._finished_id == answer_id:
                return answer_id
            if not self.process_alive:
                raise RuntimeError(f"audio recorder stopped: {self._error}")
            time.sleep(0.005)
        raise TimeoutError("timed out finishing audio answer")

    def close(self):
        if self._process is None:
            return
        if self._process.is_alive():
            try:
                self._commands.put_nowait(("stop", None))
            except queue.Full:
                pass
            self._process.join(timeout=1.5)
            if self._process.is_alive():
                self._process.terminate()
                self._process.join(timeout=1.0)
        self._process = None
        for channel in (self._commands, self._output):
            if channel is not None:
                channel.close()
                channel.cancel_join_thread()
        self._commands = None
        self._output = None
