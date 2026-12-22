from __future__ import annotations

import json
import os
import time

from lie_detector.baseline import Baseline
from lie_detector.config import Config
from lie_detector.features import FeatureExtractor
from lie_detector.minicpm_v import MiniCPMVReviewer
from lie_detector.review_buffer import KeyframeBuffer
from lie_detector.scoring import Assessment, Evidence, Scorer, action_evidence, assessment_status, input_invalid_reason
from lie_detector.ui import UI
from lie_detector.vision import VisionAnalyzer


def load_api_key(path: str = "/root/.config/lie_detector/config.json") -> str:
    environment_key = os.environ.get("MODELBEST_API_KEY", "").strip()
    if environment_key:
        return environment_key
    try:
        with open(path, encoding="utf-8") as config_file:
            value = json.load(config_file).get("api_key", "")
        return value.strip() if isinstance(value, str) else ""
    except (OSError, ValueError, TypeError, AttributeError):
        return ""


def should_review_event(event) -> bool:
    if event.kind == "microexpression":
        return True
    return event.kind == "microexpression_candidate" and event.reason == "帧率不足"


def model_request_due(now: float, last_request: float, interval: float = 2.0) -> bool:
    return now - last_request >= interval


class Application:
    def __init__(self, config: Config):
        self.config = config
        self.vision: VisionAnalyzer | None = None
        self.screen = None
        self.touch = None
        self.ui = UI(config)
        self.baseline = Baseline(calibration_seconds=0, required_neutral_answers=0)
        self.extractor = FeatureExtractor()
        self.scorer = Scorer()
        self.reviewer = MiniCPMVReviewer(load_api_key())
        self.keyframes = KeyframeBuffer()
        self._answer_sequence = 0
        self._active_answer_id = ""
        self._current_window = None
        self._last_window_update = 0.0
        self._last_capture_ts = 0.0
        self._last_model_request = 0.0
        self._frame_index = 0
        self._extractor_baseline_installed = False
        self._current_review = None
        self._current_expression = None
        self._expression_observed_at = 0.0
        self._review_received_at = 0.0
        self._pending_review_id = None
        self._pending_review_window = None
        self._pending_micro_event = None
        self._closed = False

    def _sync_baseline(self):
        if self.baseline.complete and not self._extractor_baseline_installed:
            self.extractor.set_baseline(self.baseline.values, self.baseline.scales)
            self._extractor_baseline_installed = True

    def _start_visual_window(self):
        self._answer_sequence += 1
        self._active_answer_id = f"visual-{self._answer_sequence}"
        self.extractor.reset_answer()
        self.baseline.start_answer(self._active_answer_id)
        self._current_window = self.baseline.summary(self._active_answer_id)
        self._current_review = None
        self._pending_micro_event = None
        self.keyframes.clear()
        self._last_window_update = 0.0
        self._last_capture_ts = 0.0
        self._last_model_request = 0.0
        self.ui.answer_active = True

    def _clear_review(self, preserve_expression: bool = False):
        self._current_review = None
        if not preserve_expression:
            self._current_expression = None
            self._expression_observed_at = 0.0
            self._pending_review_id = None
            self._pending_review_window = None
            self._pending_micro_event = None

    def _update_review(self, now: float | None = None):
        now = time.monotonic() if now is None else now
        review = self.reviewer.latest()
        if review is not None and review.event_id == self._pending_review_id:
            review_window = self._pending_review_window
            self._current_expression = review
            self._expression_observed_at = now - review.latency_ms / 1000.0
            self._current_review = review if review_window is None or review_window == self._active_answer_id else None
            self._pending_review_id = None
            self._pending_review_window = None
            self._review_received_at = now
        if self._current_review is not None and now - self._review_received_at > 8.0:
            self._current_review = None
        if self._current_expression is not None and now - self._expression_observed_at > 4.0:
            self._current_expression = None

    def _queue_micro_event(self, event):
        event_id = f"micro-{int(event.start * 1000)}-{int(event.end * 1000)}"
        peak = event.peak_ts if event.peak_ts is not None else (event.start + event.end) / 2.0
        frames = self.keyframes.select(event.start, peak, event.end)
        if not frames:
            return
        values = dict(self._current_window.values) if self._current_window is not None else {}
        values.update({"event_duration_ms": event.duration_ms, "event_peak": event.peak, "event_fps": event.fps, "event_quality_note": event.reason})
        self._pending_micro_event = (event_id, frames, values)

    def _flush_micro_event(self) -> bool:
        if self._pending_micro_event is None:
            return False
        event_id, frames, values = self._pending_micro_event
        if not self.reviewer.submit(event_id, frames, values):
            return False
        self._pending_micro_event = None
        self._pending_review_id = event_id
        self._pending_review_window = self._active_answer_id
        return True

    def _submit_periodic_review(self, ts: float, values: dict | None = None):
        if self._pending_micro_event is not None:
            return
        if not model_request_due(ts, self._last_model_request):
            return
        if self.reviewer.state in ("复核中", "未配置"):
            return
        frames = self.keyframes.select(ts - 0.2, ts - 0.1, ts)
        if not frames:
            return
        if values is not None:
            payload = dict(values)
        elif self._current_window is not None:
            payload = dict(self._current_window.values)
        else:
            payload = {}
        event_id = f"periodic-{int(ts * 10)}"
        if self.reviewer.submit(event_id, frames, payload):
            self._pending_review_id = event_id
            self._pending_review_window = self._active_answer_id
            self._last_model_request = ts

    def _waiting_assessment(self, status: str, reason: str, quality: float) -> Assessment:
        return Assessment(None, status, quality, [], 0.0, reason)

    def _review_assessment(self, quality: float) -> Assessment:
        review = self._current_expression or self._current_review
        duration = self._current_window.duration if self._current_window is not None else 0.0
        actions = action_evidence(review)
        action_count = len(actions)
        mean_confidence = sum(confidence for _, confidence in actions) / action_count if action_count else 0.0
        action_score = 100.0 * mean_confidence * action_count / 3.0
        local_score = 0.0
        if self._current_window is not None:
            local_assessment = self.scorer.evaluate(self._current_window)
            if local_assessment.score is not None:
                local_score = local_assessment.score
        action_details = []
        for action, confidence in actions:
            item = next(item for item in review.advanced_features if item["feature"].strip() == action and item["confidence"] == confidence)
            observation = item.get("observation", "")
            action_details.append(f"{action} {confidence * 100:.0f}%（{observation}）" if observation else f"{action} {confidence * 100:.0f}%")
        if review.score is None:
            raw_score = action_score + 0.15 * local_score
            score = raw_score if action_count >= 2 else min(raw_score, 74.0)
            reason = f"{action_score:.1f} + 0.15×{local_score:.1f} = {raw_score:.1f}；综合视觉缺失"
        else:
            raw_score = 0.60 * review.score + 0.25 * action_score + 0.15 * local_score
            score = raw_score if action_count >= 2 else min(raw_score, 74.0)
            reason = f"0.60×{review.score:.1f} + 0.25×{action_score:.1f} + 0.15×{local_score:.1f} = {raw_score:.1f}"
        if action_count >= 2:
            score = max(score, 75.0)
            reason += "；两个及以上有效动作，进入确认说谎"
        score = max(0.0, min(100.0, score))
        status = assessment_status(score)
        evidence = [
            Evidence("V4.7综合视觉", review.score, None, None, 0.0, duration, "MiniCPM-V 4.7", review.summary),
            Evidence("微动作证据", action_score, None, None, 0.0, duration, "MiniCPM-V 4.7", "；".join(action_details) or "无有效动作"),
            Evidence("本地面部异常", local_score, None, None, 0.0, duration, "板端视觉", "眨眼、眉嘴、视线和头部相对个人参考的变化"),
        ]
        reasons = review.reasons or review.visible_evidence
        evidence.extend(Evidence("V4.7观察", review.score, None, None, 0.0, duration, "MiniCPM-V 4.7", reason) for reason in reasons)
        groups = {"综合视觉": review.score if review.score is not None else action_score, "动作证据": action_score, "本地异常": local_score, "有效动作": float(action_count)}
        return Assessment(score, status, quality, evidence, 1.0, reason, groups)

    def run(self):
        from maix import app, display, touchscreen

        self.vision = VisionAnalyzer(self.config)
        self.screen = display.Display()
        self.touch = touchscreen.TouchScreen()
        self.reviewer.start()

        while not app.need_exit():
            sample = self.vision.read()
            features = self.extractor.update(sample)
            if not self.baseline.complete:
                self.baseline.calibrate(features)
                self._sync_baseline()

            if features.quality >= 0.75:
                if not self._active_answer_id:
                    self._start_visual_window()
                self.baseline.add_current(features)
                if sample.ts - self._last_window_update >= 0.2:
                    self._current_window = self.baseline.summary(self._active_answer_id)
                    self._last_window_update = sample.ts
            else:
                self._active_answer_id = ""
                self._current_window = None
                self._clear_review(preserve_expression=True)
                self.ui.answer_active = False
                if features.quality <= 0:
                    self._pending_micro_event = None
                    self.keyframes.clear()

            self._update_review()

            if features.quality > 0 or (sample.face_count == 1 and sample.face_box is not None):
                if sample.ts - self._last_capture_ts >= 0.2:
                    self.keyframes.add(sample.ts, sample.frame.to_jpeg(75).to_bytes())
                    self._last_capture_ts = sample.ts
                for event in features.events:
                    if should_review_event(event):
                        self._queue_micro_event(event)
                self._flush_micro_event()
                self._submit_periodic_review(sample.ts, features.values)

            self._update_review()

            invalid_reason = input_invalid_reason(self.baseline.complete, features.quality, features.fps)
            if invalid_reason is not None:
                assessment = self._waiting_assessment("无法判定", invalid_reason, features.quality)
            elif self._current_expression is not None or self._current_review is not None:
                assessment = self._review_assessment(features.quality)
            elif self._current_window is None:
                assessment = self._waiting_assessment("等待人脸", "摄像头拍到人脸后自动分析", features.quality)
            else:
                assessment = self.scorer.evaluate(self._current_window)
                if assessment.score is not None:
                    assessment.score = min(assessment.score, 74.0)
                    assessment.status = assessment_status(assessment.score)

            self._frame_index += 1
            if self._frame_index % 2 != 0:
                self._handle_touch(app)
                continue
            canvas = self.ui.render(
                sample,
                features,
                assessment,
                self._current_window,
                review=self._current_expression,
            )
            self.screen.show(canvas)
            self._handle_touch(app)

    def _handle_touch(self, app):
        x, y, pressed = self.touch.read()
        action = self.ui.handle_touch(x, y, pressed)
        if action == "exit":
            app.set_exit_flag(True)

    def close(self):
        if self._closed:
            return
        self._closed = True
        self.reviewer.close()
        if self.vision is not None:
            self.vision.close()
        if self.touch is not None and hasattr(self.touch, "close"):
            self.touch.close()
        if self.screen is not None:
            self.screen.close()


def main():
    config = Config()
    application = None
    pid = str(os.getpid())
    with open(config.busy_path, "w") as busy_file:
        busy_file.write(pid)
    try:
        application = Application(config)
        application.run()
    except KeyboardInterrupt:
        pass
    finally:
        if application is not None:
            application.close()
        try:
            if open(config.busy_path).read().strip() == pid:
                os.remove(config.busy_path)
        except FileNotFoundError:
            pass


if __name__ == "__main__":
    main()
