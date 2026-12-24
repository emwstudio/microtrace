from __future__ import annotations

import base64
import copy
import json
import math
import queue
import re
import threading
import time
from dataclasses import dataclass, field

from .actions import MICRO_ACTIONS


API_URL = "https://api.modelbest.cn/v1/chat/completions"


@dataclass(frozen=True)
class VisionReview:
    event_id: str
    expression: str
    visible_evidence: tuple[str, ...]
    change_detected: bool
    confidence: float
    quality_notes: str
    latency_ms: float
    visual_features: dict = field(default_factory=dict)
    advanced_features: tuple[dict, ...] = ()
    score: float | None = None
    status: str = "无法判定"
    reasons: tuple[str, ...] = ()
    summary: str = ""

    @property
    def state_description(self) -> str:
        evidence = "；".join(self.visible_evidence)
        return f"{self.expression}：{evidence}" if evidence else self.expression


def _string_list(value) -> list[str]:
    if isinstance(value, str):
        return [value]
    if not isinstance(value, list):
        return []
    result = []
    for item in value:
        if isinstance(item, str):
            result.append(item)
        elif isinstance(item, dict):
            text = item.get("observation") or item.get("text") or item.get("reason") or item.get("description")
            if isinstance(text, str):
                result.append(text)
    return result


def _ratio(value):
    if value is None:
        return 0.0
    if isinstance(value, str):
        value = value.strip()
        if value.endswith("%"):
            return float(value[:-1]) / 100.0
        value = float(value)
    if isinstance(value, (int, float)) and not isinstance(value, bool) and 1 < value <= 100:
        return value / 100.0
    return value


def parse_vision_review(event_id: str, text: str, latency_ms: float) -> VisionReview:
    content = text.strip()
    if content.startswith("```"):
        lines = content.splitlines()
        content = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
    if not content.startswith("{"):
        start, end = content.find("{"), content.rfind("}")
        if start >= 0 and end > start:
            content = content[start:end + 1]
    content = re.sub(r",\s*([}\]])", r"\1", content)
    data = json.loads(content)
    if not isinstance(data, dict):
        raise ValueError("MiniCPM-V response must be a JSON object")
    expression = data.get("expression", "未命名表情")
    notes = data.get("quality_notes", "")
    if not isinstance(expression, str) or not isinstance(notes, str):
        raise ValueError("expression and quality_notes must be strings")
    evidence = _string_list(data.get("visible_evidence", []))
    change_detected = data.get("change_detected")
    if not isinstance(change_detected, bool):
        raise ValueError("change_detected must be boolean")
    confidence = _ratio(data.get("confidence"))
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
        raise ValueError("confidence must be between 0 and 1")
    if not math.isfinite(latency_ms) or latency_ms < 0:
        raise ValueError("invalid latency")
    visual_features = data.get("visual_features", {})
    if not isinstance(visual_features, dict):
        visual_features = {}
    normalized_visual = {}
    for key, value in visual_features.items():
        if not isinstance(key, str):
            raise ValueError("visual_features keys must be strings")
        if not isinstance(value, (str, int, float, bool)):
            continue
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("visual_features numbers must be finite")
        normalized_visual[key] = value
    advanced = []
    raw_advanced = data.get("advanced_features", [])
    if isinstance(raw_advanced, (str, dict)):
        raw_advanced = [raw_advanced]
    if not isinstance(raw_advanced, list):
        raw_advanced = []
    for item in raw_advanced[:8]:
        if isinstance(item, str):
            feature, separator, observation = item.replace(":", "：").partition("：")
            feature = feature or item
            observation = observation or item
            feature_confidence = confidence
            region = ""
        elif isinstance(item, dict):
            feature = item.get("feature", "")
            observation = item.get("observation", "")
            feature_confidence = item.get("confidence", confidence)
            region = item.get("region", "")
        else:
            raise ValueError("advanced feature must be an object or string")
        if not isinstance(feature, str) or not isinstance(observation, str) or not isinstance(region, str):
            raise ValueError("advanced feature text must be strings")
        feature_confidence = _ratio(feature_confidence)
        if isinstance(feature_confidence, bool) or not isinstance(feature_confidence, (int, float)) or not math.isfinite(feature_confidence) or not 0.0 <= feature_confidence <= 1.0:
            raise ValueError("advanced feature confidence must be between 0 and 1")
        advanced.append({"region": region[:10], "feature": feature[:40], "observation": observation[:160], "confidence": float(feature_confidence)})
    status = data.get("status", "无法判定")
    if status not in {"倾向诚实", "需继续观察", "疑似说谎", "无法判定"}:
        raise ValueError("invalid status")
    score = data.get("suspicion_score")
    if score is None:
        if status in {"倾向诚实", "疑似说谎"}:
            status = "需继续观察"
    else:
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score) or not 0.0 <= score <= 100.0:
            raise ValueError("suspicion_score must be between 0 and 100")
        score = float(score)
    reasons = _string_list(data.get("reasons", evidence))
    summary = data.get("summary", expression)
    if not isinstance(summary, str) or not summary:
        summary = expression
    return VisionReview(
        event_id=str(event_id),
        expression=expression[:40] or "未命名表情",
        visible_evidence=tuple(item[:160] for item in evidence[:3]),
        change_detected=change_detected,
        confidence=float(confidence),
        quality_notes=notes[:160],
        latency_ms=float(latency_ms),
        visual_features=dict(list(normalized_visual.items())[:16]),
        advanced_features=tuple(advanced),
        score=score,
        status=status,
        reasons=tuple(item[:180] for item in reasons[:4]),
        summary=summary[:180],
    )


class MiniCPMVReviewer:
    def __init__(self, api_key: str, model: str = "MiniCPM-V-4.7-1B"):
        self.api_key = api_key
        self.model = model
        self._queue: queue.Queue[tuple[str, list[bytes], dict]] = queue.Queue(maxsize=1)
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._busy = False
        self._state = "未配置" if not api_key else "空闲"
        self._last_error = ""
        self._review: VisionReview | None = None
        self._result_unread = False

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    @property
    def last_error(self) -> str:
        with self._lock:
            return self._last_error

    def start(self) -> bool:
        if not self.api_key:
            return False
        if self._thread is not None and self._thread.is_alive():
            return True
        self._stop.clear()
        self._thread = threading.Thread(target=self._worker, name="minicpm-v-review", daemon=True)
        self._thread.start()
        return True

    def submit(self, event_id: str, frames: list[bytes], features: dict) -> bool:
        if not self.api_key or self._stop.is_set() or not event_id or not 1 <= len(frames) <= 3:
            return False
        if not all(isinstance(frame, bytes) and frame.startswith(b"\xff\xd8") for frame in frames):
            raise ValueError("review frames must be JPEG bytes")
        with self._lock:
            if self._busy or self._result_unread:
                return False
            self._busy = True
            self._state = "复核中"
            self._last_error = ""
        try:
            self._queue.put_nowait((event_id, list(frames), dict(features)))
            return True
        except queue.Full:
            with self._lock:
                self._busy = False
                self._state = "空闲"
            return False

    def latest(self, event_id: str | None = None) -> VisionReview | None:
        with self._lock:
            review = self._review
            self._result_unread = False
        if review is None or event_id is not None and review.event_id != event_id:
            return None
        return copy.deepcopy(review)

    def _call(self, event_id: str, frames: list[bytes], features: dict) -> VisionReview:
        import requests

        prompt = (
            "你是本系统的主要视觉分析模型。观察完整画面中的头部、手部、躯干和腿部，识别清晰可见的动作，"
            "例如挠头、摸鼻子、视线回避、身体后仰、双手摩擦、手掌张开；其他明显动作也可以报告。"
            "仅返回JSON，所有文字字段均使用中文。expression 用简短中文概括整体状态。"
            "visible_evidence(最多3条)、change_detected(布尔)、confidence(0到1)、quality_notes、visual_features(对象)。"
            "advanced_features 返回0到3项实际观察到的动作，按confidence从高到低排序。"
            "每项feature写简短中文动作名，region写实际部位，observation写可见依据，confidence是该动作的独立置信度。"
            "未出现或不确定时不返回，不得为了凑满三项而猜测。"
            "suspicion_score(0到100；无法判定时为null)、status(倾向诚实/需继续观察/疑似说谎/无法判定)、"
            "reasons(最多4条，每条不超过30字)、summary(简短最终结论，不超过30字)。"
            "只使用可见证据，不推测身份或心理，不把结果描述为司法事实；证据不足时返回无法判定。"
            "如果图像不足或质量差，change_detected=false并降低confidence。"
        )
        content = [{"type": "text", "text": prompt}]
        for frame in frames:
            encoded = base64.b64encode(frame).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}})
        started = time.monotonic()
        response = requests.post(
            API_URL,
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            json={
                "model": self.model,
                "messages": [{"role": "user", "content": content}],
                "stream": False,
                "temperature": 0,
                "max_tokens": 800,
            },
            timeout=(4.0, 15.0),
        )
        response.raise_for_status()
        body = response.json()
        text = body["choices"][0]["message"]["content"]
        return parse_vision_review(event_id, text, (time.monotonic() - started) * 1000.0)

    def _worker(self):
        while not self._stop.is_set():
            try:
                event_id, frames, features = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                review = self._call(event_id, frames, features)
                with self._lock:
                    self._review = review
                    self._result_unread = True
                    self._state = "空闲"
            except Exception as exc:
                with self._lock:
                    self._last_error = str(exc)[:200]
                    self._state = "错误"
            finally:
                with self._lock:
                    self._busy = False

    def close(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        with self._lock:
            self._busy = False
            self._state = "已关闭"
