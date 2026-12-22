from __future__ import annotations

import math

from .config import Config
from .features import FeatureFrame
from .minicpm_v import VisionReview
from .scoring import Assessment, WindowSummary, action_evidence
from .vision import VisionSample


FONT_NAME = "sourcehansans"
LARGE_FONT_NAME = "sourcehansans24"
def landmark_region(points: list[float], indices: tuple[int, ...], frame_width: int, frame_height: int, padding: int) -> tuple[int, int, int, int] | None:
    if len(points) < 956:
        return None
    coordinates = []
    for index in indices:
        x, y = points[index * 2], points[index * 2 + 1]
        if not math.isfinite(x) or not math.isfinite(y):
            return None
        coordinates.append((x, y))
    if not coordinates:
        return None
    left = max(0, int(min(point[0] for point in coordinates) - padding))
    top = max(0, int(min(point[1] for point in coordinates) - padding))
    right = min(frame_width, int(max(point[0] for point in coordinates) + padding + 1))
    bottom = min(frame_height, int(max(point[1] for point in coordinates) + padding + 1))
    if right - left < 4 or bottom - top < 4:
        return None
    return left, top, right - left, bottom - top


def square_region(region: tuple[int, int, int, int] | None, frame_width: int, frame_height: int) -> tuple[int, int, int, int] | None:
    if region is None:
        return None
    x, y, width, height = region
    side = min(max(width, height), frame_width, frame_height)
    center_x, center_y = x + width / 2, y + height / 2
    left = max(0, min(frame_width - side, int(round(center_x - side / 2))))
    top = max(0, min(frame_height - side, int(round(center_y - side / 2))))
    return left, top, side, side


def contain_image(source, width: int, height: int):
    from maix import image

    scale = min(width / source.width(), height / source.height())
    resized = source.resize(max(1, int(source.width() * scale)), max(1, int(source.height() * scale)))
    canvas = image.Image(width, height, image.Format.FMT_RGB888, bg=image.COLOR_BLACK)
    canvas.draw_image((width - resized.width()) // 2, (height - resized.height()) // 2, resized)
    return canvas


def needle_angle(value: float) -> float:
    clamped = max(0.0, min(100.0, value))
    return math.radians(180.0 - clamped * 1.8)


class NeedleModel:
    def __init__(self):
        self.value = 50.0
        self.velocity = 0.0

    def update(self, target: float | None, dt: float) -> float:
        target_value = 50.0 if target is None else target
        target_value = max(0.0, min(100.0, target_value))
        step = max(0.0, min(0.25, dt))
        alpha = 1.0 - math.exp(-step / 0.65)
        previous = self.value
        self.value += (target_value - self.value) * alpha
        self.value = max(0.0, min(100.0, self.value))
        self.velocity = 0.0 if step == 0 else (self.value - previous) / step
        return self.value


class UI:
    def __init__(self, config: Config):
        self.config = config
        self.needle = NeedleModel()
        self.answer_active = False
        self._pressed = False
        self._last_render_ts = 0.0
        self._font_ready = False
        self._text_cache = {}
        self._gauge_static = None
        self._header_static = None
        self._eye_thumb = None
        self._mouth_thumb = None
        self._last_crop_ts = 0.0

    def handle_touch(self, x: int, y: int, pressed: bool) -> str | None:
        if pressed:
            self._pressed = True
            return None
        if not self._pressed:
            return None
        self._pressed = False
        if 0 <= x < 34 and 0 <= y < 30:
            return "exit"
        return None

    def _ensure_font(self, image):
        if self._font_ready:
            return
        from maix import err

        if FONT_NAME not in image.fonts():
            err.check_raise(image.load_font(FONT_NAME, self.config.font_path, size=16), "load Chinese font")
        if LARGE_FONT_NAME not in image.fonts():
            err.check_raise(image.load_font(LARGE_FONT_NAME, self.config.font_path, size=24), "load large Chinese font")
        self._font_ready = True

    def _text(self, canvas, x: int, y: int, text: str, color=None, scale: float = 0.75, max_width: int | None = None, font: str = FONT_NAME):
        from maix import image

        color = image.COLOR_WHITE if color is None else color
        value = str(text)
        cache_key = (value, scale, max_width, font)
        if cache_key in self._text_cache:
            value = self._text_cache[cache_key]
        else:
            if max_width is not None and image.string_size(value, scale=scale, font=font).width() > max_width:
                low, high = 0, len(value)
                while low < high:
                    middle = (low + high + 1) // 2
                    candidate = value[:middle] + "…"
                    if image.string_size(candidate, scale=scale, font=font).width() <= max_width:
                        low = middle
                    else:
                        high = middle - 1
                value = value[:low] + "…" if low else "…"
            if len(self._text_cache) >= 512:
                self._text_cache.clear()
            self._text_cache[cache_key] = value
        canvas.draw_string(x, y, value, color, scale=scale, thickness=-1, wrap=False, font=font)

    def _draw_header(self, canvas):
        from maix import image

        if self._header_static is None:
            header = image.Image(640, 28, image.Format.FMT_RGB888, bg=image.COLOR_BLACK)
            title_width = image.string_size("测谎仪", scale=1.0, font=FONT_NAME).width()
            self._text(header, (640 - title_width) // 2, 2, "测谎仪", image.COLOR_WHITE, 1.0)
            self._header_static = header
        canvas.draw_image(0, 0, self._header_static)

    def _draw_camera(self, canvas, sample: VisionSample):
        from maix import image

        x0, y0, width, height = 8, 32, 368, 276
        canvas.draw_image(x0, y0, sample.frame.resize(width, height))
        canvas.draw_rect(x0, y0, width, height, image.COLOR_GRAY, 1)
        if sample.face_box:
            sx = width / sample.frame.width()
            sy = height / sample.frame.height()
            x, y, w, h = sample.face_box
            color = image.COLOR_GREEN if sample.quality > 0 else image.COLOR_RED
            canvas.draw_rect(int(x0 + x * sx), int(y0 + y * sy), max(2, int(w * sx)), max(2, int(h * sy)), color, 2)
            if len(sample.landmarks) >= 956:
                for sequence in ((33, 160, 158, 133, 153, 144, 33), (362, 385, 387, 263, 373, 380, 362), (61, 291), (13, 14)):
                    for start, end in zip(sequence, sequence[1:]):
                        ax, ay = sample.landmarks[start * 2:start * 2 + 2]
                        bx, by = sample.landmarks[end * 2:end * 2 + 2]
                        if all(math.isfinite(value) for value in (ax, ay, bx, by)):
                            canvas.draw_line(int(x0 + ax * sx), int(y0 + ay * sy), int(x0 + bx * sx), int(y0 + by * sy), image.COLOR_GREEN, 1)

    def _update_crops(self, sample: VisionSample):
        if sample.face_box is None or sample.quality <= 0 or len(sample.landmarks) < 956:
            self._eye_thumb = None
            self._mouth_thumb = None
            return
        if sample.ts - self._last_crop_ts < 0.5:
            return
        padding = max(4, int(sample.face_box[2] * 0.05))
        eye = landmark_region(sample.landmarks, (33, 133, 160, 158, 144, 153, 362, 263, 385, 387, 373, 380, 105, 334), sample.frame.width(), sample.frame.height(), padding)
        mouth = landmark_region(sample.landmarks, (61, 291, 13, 14, 0, 17, 78, 82, 312, 308, 317, 87), sample.frame.width(), sample.frame.height(), padding)
        if mouth:
            mx, my, mw, mh = mouth
            extra_y = max(3, int(mh * 0.45))
            expanded_top = max(0, my - extra_y)
            expanded_bottom = min(sample.frame.height(), my + mh + extra_y)
            mouth = (mx, expanded_top, mw, expanded_bottom - expanded_top)
        eye = square_region(eye, sample.frame.width(), sample.frame.height())
        mouth = square_region(mouth, sample.frame.width(), sample.frame.height())
        self._eye_thumb = contain_image(sample.frame.crop(*eye), 108, 108) if eye else None
        self._mouth_thumb = contain_image(sample.frame.crop(*mouth), 108, 108) if mouth else None
        self._last_crop_ts = sample.ts

    def _draw_observation(self, canvas, sample: VisionSample, features: FeatureFrame, review: VisionReview | None):
        from maix import image

        canvas.draw_rect(384, 32, 248, 276, image.COLOR_GRAY, 1)
        self._text(canvas, 391, 38, "微动作", image.COLOR_YELLOW, 0.8, 234)
        actions = action_evidence(review, minimum_confidence=0.5)
        for index in range(3):
            label, confidence = actions[index] if index < len(actions) else ("--", None)
            y = 66 + index * 25
            self._text(canvas, 391, y, label, image.COLOR_WHITE, 0.8, 84)
            confidence_text = "--" if confidence is None else f"{confidence * 100:.0f}%"
            self._text(canvas, 480, y, confidence_text, image.COLOR_WHITE, 0.8, 40)
            canvas.draw_rect(526, y + 5, 99, 4, image.COLOR_GRAY, -1)
            if confidence is not None:
                bar_width = int(99 * max(0.0, min(1.0, confidence)))
                if bar_width > 0:
                    canvas.draw_rect(526, y + 5, bar_width, 4, image.COLOR_YELLOW, -1)
        self._text(canvas, 433, 146, "眼部", image.COLOR_YELLOW, 0.75)
        self._text(canvas, 559, 146, "嘴部", image.COLOR_YELLOW, 0.75)
        self._update_crops(sample)
        if self._eye_thumb is not None:
            canvas.draw_image(391, 164, self._eye_thumb)
        else:
            canvas.draw_rect(391, 164, 108, 108, image.COLOR_GRAY, 1)
        if self._mouth_thumb is not None:
            canvas.draw_image(517, 164, self._mouth_thumb)
        else:
            canvas.draw_rect(517, 164, 108, 108, image.COLOR_GRAY, 1)
        ear = features.values.get("ear_mean")
        mouth_open = features.values.get("mouth_open")
        self._text(canvas, 391, 281, "--" if ear is None else f"睁眼 {ear:.2f}", image.COLOR_WHITE, 0.75, 108)
        self._text(canvas, 517, 281, "--" if mouth_open is None else f"张嘴 {mouth_open:.2f}", image.COLOR_WHITE, 0.75, 108)

    def _draw_gauge(self, canvas, assessment: Assessment):
        from maix import image

        if self._gauge_static is None:
            gauge = image.Image(368, 156, image.Format.FMT_RGB888, bg=image.COLOR_BLACK)
            gauge.draw_rect(0, 0, 368, 156, image.COLOR_GRAY, 1)
            self._text(gauge, 8, 6, "判定结果", image.COLOR_YELLOW, 0.8, 340)
            center_x, center_y, radius = 184, 96, 82
            for degrees in range(0, 181, 5):
                score = (180 - degrees) * 100 / 180
                color = image.COLOR_GREEN if score < 25 else image.COLOR_YELLOW if score < 50 else image.COLOR_ORANGE if score < 75 else image.COLOR_RED
                theta1 = math.radians(degrees)
                theta2 = math.radians(min(180, degrees + 5))
                gauge.draw_line(
                    int(center_x + radius * math.cos(theta1)), int(center_y - radius * math.sin(theta1)),
                    int(center_x + radius * math.cos(theta2)), int(center_y - radius * math.sin(theta2)), color, 8,
                )
            for degrees in range(0, 181, 15):
                major = degrees % 45 == 0
                inner_radius = radius - (16 if major else 10)
                theta = math.radians(degrees)
                gauge.draw_line(
                    int(center_x + inner_radius * math.cos(theta)), int(center_y - inner_radius * math.sin(theta)),
                    int(center_x + (radius - 3) * math.cos(theta)), int(center_y - (radius - 3) * math.sin(theta)),
                    image.COLOR_WHITE if major else image.COLOR_GRAY, 3 if major else 1,
                )
            self._gauge_static = gauge
        canvas.draw_image(8, 316, self._gauge_static)
        center_x, center_y = 192, 412
        theta = needle_angle(self.needle.value)
        needle_color = image.COLOR_GRAY if assessment.score is None else image.COLOR_WHITE
        canvas.draw_line(center_x, center_y, int(center_x + 70 * math.cos(theta)), int(center_y - 70 * math.sin(theta)), needle_color, 5)
        canvas.draw_circle(center_x, center_y, 6, needle_color, -1)
        for degrees, label in ((180, "0"), (135, "25"), (90, "50"), (45, "75"), (0, "100")):
            theta = math.radians(degrees)
            label_width = image.string_size(label, scale=0.75, font=FONT_NAME).width()
            label_x = int(center_x + 60 * math.cos(theta) - label_width / 2)
            label_y = int(center_y - 60 * math.sin(theta) - 6)
            canvas.draw_rect(label_x - 3, label_y - 2, label_width + 6, 16, image.COLOR_BLACK, -1)
            self._text(canvas, label_x, label_y, label, image.COLOR_WHITE, 0.75)
        status = assessment.status.replace("本地预估 · ", "").replace("（演示）", "")
        status_color = image.COLOR_GRAY if assessment.score is None else image.COLOR_RED if assessment.score >= 75 else image.COLOR_ORANGE if assessment.score >= 50 else image.COLOR_YELLOW if assessment.score >= 25 else image.COLOR_GREEN
        status_width = image.string_size(status, scale=1.0, font=LARGE_FONT_NAME).width()
        self._text(canvas, 192 - status_width // 2, 421, status, status_color, 1.0, 344, LARGE_FONT_NAME)
        score_text = "指数 -- / 100" if assessment.score is None else f"指数 {assessment.score:.0f} / 100"
        score_width = image.string_size(score_text, scale=0.7, font=FONT_NAME).width()
        self._text(canvas, 192 - score_width // 2, 448, score_text, image.COLOR_GRAY, 0.7)

    def _draw_metrics(self, canvas, features: FeatureFrame, window: WindowSummary | None):
        from maix import image

        canvas.draw_rect(384, 316, 248, 156, image.COLOR_GRAY, 1)
        self._text(canvas, 391, 322, "实时监测数据", image.COLOR_YELLOW, 0.8, 234)
        values = features.values
        blink_count = values.get("blink_count")
        blink_text = "--" if blink_count is None else f"{blink_count:.0f}次"
        gaze_x, gaze_y = values.get("gaze_x"), values.get("gaze_y")
        if gaze_x is None or gaze_y is None or not math.isfinite(gaze_x) or not math.isfinite(gaze_y):
            gaze_text = "--"
        elif max(abs(gaze_x), abs(gaze_y)) <= 0.25:
            gaze_text = "正中"
        elif abs(gaze_x) > abs(gaze_y):
            gaze_text = f"{'右' if gaze_x > 0 else '左'}侧 {abs(gaze_x):.2f}"
        else:
            gaze_text = f"{'上' if gaze_y < 0 else '下'}移 {abs(gaze_y):.2f}"
        micro_text = "--" if window is None else f"{window.values.get('microexpression_count', 0.0):.0f}次"
        head_motion = values.get("head_motion")
        mouth_motion = values.get("mouth_motion")
        cells = (
            (391, 344, f"眨眼 {blink_text}"),
            (511, 344, "头部 --" if head_motion is None else f"头部 {head_motion:.3f}"),
            (391, 379, f"视线 {gaze_text}"),
            (511, 379, "嘴动 --" if mouth_motion is None else f"嘴动 {mouth_motion:.3f}"),
            (391, 414, f"面部变化 {micro_text}"),
            (511, 414, f"质量 {features.quality:.2f}"),
        )
        for x, y, text in cells:
            self._text(canvas, x, y, text, image.COLOR_WHITE, 0.85, 112)
        self._text(canvas, 391, 444, f"采样 {features.fps:.1f} FPS", image.COLOR_GRAY, 0.75, 234)

    def render(
        self,
        sample: VisionSample,
        features: FeatureFrame,
        assessment: Assessment,
        window: WindowSummary | None = None,
        review: VisionReview | None = None,
    ):
        from maix import image

        self._ensure_font(image)
        canvas = image.Image(self.config.screen_width, self.config.screen_height, image.Format.FMT_RGB888, bg=image.COLOR_BLACK)
        dt = 1 / 30 if self._last_render_ts == 0 else sample.ts - self._last_render_ts
        self._last_render_ts = sample.ts
        self.needle.update(assessment.score, dt)
        self._draw_header(canvas)
        self._draw_camera(canvas, sample)
        self._draw_observation(canvas, sample, features, review)
        self._draw_gauge(canvas, assessment)
        self._draw_metrics(canvas, features, window)
        return canvas
