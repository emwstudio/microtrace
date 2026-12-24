from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

from .actions import MICRO_ACTIONS
from .minicpm_v import VisionReview


@dataclass
class WindowSummary:
    answer_id: str
    values: dict[str, float]
    baseline: dict[str, float]
    scales: dict[str, float]
    quality: float
    fps: float
    duration: float
    baseline_complete: bool


@dataclass
class CloudObservation:
    answer_id: str
    speech_fluency: str = "unknown"
    hesitation: str = "unknown"
    audiovisual_consistency: str = "unknown"
    observations: list[str] = field(default_factory=list)
    confidence: float = 0.0
    state_description: str = ""
    received_at: float = field(default_factory=time.monotonic)


@dataclass
class Evidence:
    metric: str
    current: float | None
    baseline: float | None
    deviation: float | None
    contribution: float
    window_seconds: float
    source: str
    text: str


@dataclass
class Assessment:
    score: float | None
    status: str
    quality: float
    evidence: list[Evidence]
    coverage: float
    reason: str
    groups: dict[str, float] = field(default_factory=dict)


FACE_WEIGHTS = {
    "blink_rate": 6.0,
    "brow_raise": 4.0,
    "mouth_open": 3.0,
    "mouth_width": 3.0,
    "mouth_asymmetry": 2.0,
    "head_motion": 4.0,
    "head_variance": 5.0,
    "microexpression_peak": 7.0,
}
GAZE_CHANNELS = ("gaze_up_ratio", "gaze_down_ratio", "gaze_left_ratio", "gaze_right_ratio")
AUDIO_WEIGHTS = {
    "speech_ratio": 5.0,
    "pause_count": 4.0,
    "pause_total": 5.0,
    "mean_pause": 3.0,
    "response_latency": 3.0,
    "rms_cv": 4.0,
    "pitch_median": 3.0,
    "pitch_cv": 3.0,
}
METRIC_NAMES = {
    "blink_rate": "眨眼频率", "gaze_up_ratio": "视线向上占比", "gaze_down_ratio": "视线向下占比",
    "gaze_left_ratio": "视线向画面左占比", "gaze_right_ratio": "视线向画面右占比",
    "brow_raise": "眉眼距离", "mouth_open": "嘴部开合", "mouth_width": "嘴角宽度",
    "mouth_asymmetry": "嘴角不对称", "head_motion": "头部运动", "head_variance": "头部运动方差",
    "microexpression_peak": "短暂表情强度", "speech_ratio": "发声占比", "pause_count": "停顿次数",
    "pause_total": "停顿总时长", "mean_pause": "平均停顿时长", "response_latency": "响应延迟",
    "rms_cv": "音量波动", "pitch_median": "音高中位数", "pitch_cv": "音高变化",
}
VISUAL_GROUPS = {
    "眨眼频率": "眼部", "视线向上占比": "眼部", "视线向下占比": "眼部",
    "视线向画面左占比": "眼部", "视线向画面右占比": "眼部",
    "眉眼距离": "眉嘴", "嘴部开合": "眉嘴", "嘴角宽度": "眉嘴", "嘴角不对称": "眉嘴",
    "头部运动": "头部", "头部运动方差": "头部", "短暂表情强度": "短暂表情",
}


MIN_ACTION_CONFIDENCE = 0.5
ACTION_ALIASES = {
    "抬手": "手抬起", "抬起手": "手抬起", "手部抬起": "手抬起",
    "眼神回避": "视线回避", "目光回避": "视线回避", "眼睛回避": "视线回避",
    "身体后倾": "身体后仰", "躯干后仰": "身体后仰", "双手抱胸": "抱胸",
    "手臂交叉": "抱臂", "手摸鼻子": "摸鼻子", "脚部抖动": "抖腿",
}


def action_evidence(review: VisionReview | None, minimum_confidence: float = MIN_ACTION_CONFIDENCE) -> list[tuple[str, float]]:
    best = {}
    if review is not None:
        for item in review.advanced_features:
            raw_action = item.get("feature", "").strip()
            action = ACTION_ALIASES.get(raw_action, raw_action)
            confidence = float(item["confidence"])
            observation = item.get("observation", "")
            if any(text in observation for text in ("无，", "无后仰", "未后仰", "未出现", "未观察到", "没有", "没有明显", "无异常", "专注前方", "保持正面", "无法判断", "无法确认", "看不清")):
                continue
            if action not in MICRO_ACTIONS or confidence < minimum_confidence:
                continue
            best[action] = max(best.get(action, 0.0), confidence)
    return sorted(best.items(), key=lambda item: item[1], reverse=True)[:3]


def assessment_status(score: float | None) -> str:
    if score is None:
        return "无法判定"
    if score < 25.0:
        return "确认诚实"
    if score < 50.0:
        return "疑似诚实"
    if score < 75.0:
        return "疑似说谎"
    return "确认说谎"


def input_invalid_reason(baseline_complete: bool, quality: float, fps: float, audio_available: bool = True) -> str | None:
    if not math.isfinite(quality) or quality < 0.75:
        return "人脸数量、遮挡或识别质量不足"
    if not math.isfinite(fps) or fps < 8.0:
        return "有效帧率低于8 FPS，无法分析"
    if not audio_available:
        return "语音模块不可用"
    if not baseline_complete:
        return "个人基线未完成"
    return None


class Scorer:
    def _numeric(self, window: WindowSummary, name: str, weight: float, source: str) -> tuple[Evidence | None, bool]:
        if name not in window.values or name not in window.baseline:
            return None, False
        current = window.values[name]
        baseline = window.baseline[name]
        raw_scale = window.scales.get(name, 0.0)
        if not all(math.isfinite(value) for value in (current, baseline, raw_scale)):
            return None, False
        scale = max(abs(raw_scale), 1e-6)
        z = (current - baseline) / scale
        strength = max(0.0, min(1.0, (abs(z) - 1.0) / 2.0))
        direction = "高于" if z >= 0 else "低于"
        if name == "head_variance" and z < 0:
            text = f"头部运动方差低于本人基线（僵化倾向，z={z:.2f}）"
        else:
            text = f"{METRIC_NAMES.get(name, name)}{direction}本人基线（z={z:.2f}）"
        return Evidence(
            metric=METRIC_NAMES.get(name, name),
            current=current,
            baseline=baseline,
            deviation=z,
            contribution=weight * strength,
            window_seconds=window.duration,
            source=source,
            text=text,
        ), True

    def _cloud(self, window: WindowSummary, cloud: CloudObservation | None) -> tuple[float, bool, list[Evidence]]:
        if cloud is None or cloud.answer_id != window.answer_id or cloud.confidence <= 0:
            return 0.0, False, []
        fields = (
            ("hesitation", cloud.hesitation, {"high": 1.0, "medium": 0.5, "low": 0.0}, "语音犹豫"),
            ("speech_fluency", cloud.speech_fluency, {"less_fluent": 1.0, "similar": 0.0, "more_fluent": 0.0}, "语音流畅度"),
            ("audiovisual_consistency", cloud.audiovisual_consistency, {"inconsistent": 1.0, "consistent": 0.0}, "音视一致性"),
        )
        available = [(label, mapping.get(value)) for _, value, mapping, label in fields if value in mapping]
        if not available:
            return 0.0, False, []
        confidence = max(0.0, min(1.0, cloud.confidence))
        strengths = [strength for _, strength in available]
        ratio = sum(strengths) / len(strengths) * confidence
        evidence = []
        for label, strength in available:
            if strength > 0:
                evidence.append(Evidence(label, confidence, None, None, 25.0 * ratio * strength / max(sum(strengths), 1e-6), window.duration, "o5", f"{label}：{strength:.2f}，置信度 {confidence:.2f}"))
        if cloud.observations:
            evidence.append(Evidence("o5原文观察", None, None, None, 0.0, window.duration, "o5", "；".join(cloud.observations)))
        return ratio, True, evidence

    def evaluate(self, window: WindowSummary, cloud: CloudObservation | None = None, review: VisionReview | None = None) -> Assessment:
        invalid_reason = input_invalid_reason(window.baseline_complete, window.quality, window.fps)
        if invalid_reason is not None:
            quality = window.quality if math.isfinite(window.quality) else 0.0
            return Assessment(None, "无法判定", quality, [], 0.0, invalid_reason)

        evidence: list[Evidence] = []
        groups: dict[str, float] = {}
        available_weight = 0.0
        face_evidence: list[Evidence] = []
        face_available = False
        for name, weight in FACE_WEIGHTS.items():
            item, available = self._numeric(window, name, weight, "板端视觉")
            face_available = face_available or available
            if item is not None and item.contribution > 0:
                face_evidence.append(item)
        gaze_items = []
        for name in GAZE_CHANNELS:
            item, available = self._numeric(window, name, 6.0, "板端视觉")
            face_available = face_available or available
            if item is not None:
                gaze_items.append(item)
        if gaze_items:
            strongest = max(gaze_items, key=lambda item: item.contribution)
            if strongest.contribution > 0:
                face_evidence.append(strongest)
        if face_available:
            face_ratio = min(1.0, sum(item.contribution for item in face_evidence) / 45.0)
            groups["面部时序"] = face_ratio
            available_weight += 45.0
            evidence.extend(face_evidence)

        audio_evidence = []
        audio_available = False
        for name, weight in AUDIO_WEIGHTS.items():
            item, available = self._numeric(window, name, weight, "板端语音")
            audio_available = audio_available or available
            if item is not None and item.contribution > 0:
                audio_evidence.append(item)
        if audio_available:
            audio_ratio = min(1.0, sum(item.contribution for item in audio_evidence) / 30.0)
            groups["发声特征"] = audio_ratio
            available_weight += 30.0
            evidence.extend(audio_evidence)

        cloud_ratio, cloud_available, cloud_evidence = self._cloud(window, cloud)
        if cloud_available:
            groups["o5观察"] = cloud_ratio
            available_weight += 25.0
            evidence.extend(cloud_evidence)
        if available_weight == 0:
            return Assessment(None, "无法判定", window.quality, [], 0.0, "没有可用证据组")

        raw_score = 100.0 * (
            45.0 * groups.get("面部时序", 0.0)
            + 30.0 * groups.get("发声特征", 0.0)
            + 25.0 * groups.get("o5观察", 0.0)
        ) / available_weight
        if review is not None and "面部时序" in groups:
            local_score = 100.0 * groups["面部时序"]
            model_score = 100.0 * review.confidence if review.change_detected else 0.0
            raw_score = 0.8 * local_score + 0.2 * model_score
            contribution = 20.0 * review.confidence if review.change_detected else 0.0
            evidence.append(Evidence(
                "MiniCPM-V复核", review.confidence, None, None, contribution, window.duration,
                "MiniCPM-V 4.7", f"{review.expression}；置信度 {review.confidence:.2f}；{review.latency_ms:.0f}ms",
            ))
        abnormal_groups = sum(ratio >= 0.2 for ratio in groups.values())
        visual_only = set(groups) == {"面部时序"}
        if visual_only:
            abnormal_groups = len({
                VISUAL_GROUPS.get(item.metric, item.metric)
                for item in face_evidence
                if item.deviation is not None and abs(item.deviation) >= 2.0
            })
        if raw_score >= 70.0 and review is not None and not review.change_detected:
            score = 69.0
            status = "需继续观察"
            reason = "MiniCPM-V 未看到明确变化，需要继续观察"
        elif raw_score >= 70.0 and abnormal_groups < 2:
            score = 69.0
            status = "需继续观察"
            reason = "需要至少两个独立证据组异常"
        elif raw_score >= 70.0:
            score = raw_score
            status = "疑似说谎（演示）"
            reason = "多个独立面部通道出现明显异常" if visual_only else "至少两个独立证据组出现明显异常"
        elif raw_score >= 35.0:
            score = raw_score
            status = "需继续观察"
            reason = "反应相对本人基线波动"
        else:
            score = raw_score
            status = "倾向诚实（演示）"
            reason = "未见明显异常组合"
        evidence.sort(key=lambda item: item.contribution, reverse=True)
        return Assessment(score, status, window.quality, evidence, available_weight / 100.0, reason, groups)
