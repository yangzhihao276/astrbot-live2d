"""4C4G 纯本地 CPU 2.5D Live2D 风格降级渲染引擎（Wave 2）。

职责说明：
- 严禁依赖 PyTorch 等重型框架，仅基于 `numpy` + `opencv-python-headless` + `Pillow`
  生成严格周期闭环（首尾无缝衔接）的平滑 2.5D 循环动效。
- 内存与并发红线：
  - 持有独立 `asyncio.Semaphore(1)` 串行门控（与 `QueueManager._local_semaphore` 独立且
    加锁顺序固定，避免并发直接调用 `engine.render()` 时 OOM 或死锁）；
  - 输入图像在 `asyncio.to_thread` 中按 `max_image_side` 等比缩放并向下对齐至偶数（>= 2）；
  - 全程采用 `float32` 预分配并复用 `map_x`/`map_y`/临时缓冲，禁止将 72 帧缓存入列表；
  - 逐帧通过 `asyncio.to_thread` 渲染并流式送入 `MediaProcessor`（FFmpeg `stdin`），
    720x720 72 帧峰值内存远低于 350MB。
- 动作与护栏：
  - 5 种预设（`idle` / `blink` / `smile` / `nod` / `wink`）全部采用周期相位
    `phase = frame_idx / total_frames`，保证无缝闭环；
  - 可选轻量前景软掩码分离（`enable_matting=True`）增强前后景反相视差立体感，
    异常或低置信度时自动退回平滑中心椭圆前景权重；
  - 正脸 Haar 级联 + 几何置信度护栏保护眨眼变形，未检出高置信度正脸（过肩大侧颜/
    背影/静物或缺少级联 XML）时静默跳过眨眼，安全保留呼吸与发丝/衣摆摇曳。
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from core.media_utils import MediaProcessor
from core.models import MotionPreset, OutputFormat

__all__ = [
    "Local25DEngine",
    "LocalRenderOptions",
]


@dataclass(slots=True)
class LocalRenderOptions:
    """本地 2.5D 引擎渲染参数。"""

    fps: int = 24
    duration_sec: float = 3.0
    max_image_side: int = 720
    enable_matting: bool = False
    ffmpeg_threads: int = 2

    def __post_init__(self) -> None:
        if isinstance(self.fps, bool) or not isinstance(self.fps, int) or self.fps <= 0:
            raise ValueError("fps must be a positive integer.")
        if (
            isinstance(self.duration_sec, bool)
            or not isinstance(self.duration_sec, int | float)
            or not math.isfinite(self.duration_sec)
            or self.duration_sec <= 0
        ):
            raise ValueError("duration_sec must be a positive finite number.")
        if (
            isinstance(self.max_image_side, bool)
            or not isinstance(self.max_image_side, int)
            or self.max_image_side < 2
        ):
            raise ValueError("max_image_side must be an integer >= 2.")
        if not isinstance(self.enable_matting, bool):
            raise ValueError("enable_matting must be a bool.")
        if (
            isinstance(self.ffmpeg_threads, bool)
            or not isinstance(self.ffmpeg_threads, int)
            or not (1 <= self.ffmpeg_threads <= 2)
        ):
            raise ValueError("ffmpeg_threads must be in 1..2.")

    @property
    def total_frames(self) -> int:
        """本次渲染总帧数（至少 2 帧以形成循环）。"""
        return max(2, round(self.fps * self.duration_sec))


@dataclass(slots=True)
class _EyeRegion:
    """归一化到当前渲染分辨率的单个眼部局部变形区域。"""

    cx: float
    cy: float
    rx: float
    ry: float
    side: str  # "left" or "right"


@dataclass(slots=True)
class _FaceRegion:
    """检出的高置信度正脸区域。"""

    x: int
    y: int
    w: int
    h: int
    eyes: tuple[_EyeRegion, ...]


@dataclass(slots=True)
class _RenderState:
    """单次渲染复用的预计算网格与预分配帧缓冲。"""

    image_rgb: np.ndarray
    width: int
    height: int
    total_frames: int
    motion: MotionPreset
    enable_matting: bool
    base_x: np.ndarray
    base_y: np.ndarray
    nx: np.ndarray
    ny: np.ndarray
    breathing_mask: np.ndarray
    sway_mask: np.ndarray
    parallax_mask: np.ndarray
    head_mask: np.ndarray
    face: _FaceRegion | None
    map_x: np.ndarray
    map_y: np.ndarray
    tmp_buf: np.ndarray
    frame_buf: np.ndarray


def _parse_motion(motion: MotionPreset | str) -> MotionPreset:
    if isinstance(motion, MotionPreset):
        return motion
    return MotionPreset(str(motion).strip().lower())


def _parse_output_format(output_format: OutputFormat | str) -> OutputFormat:
    if isinstance(output_format, OutputFormat):
        return output_format
    return OutputFormat(str(output_format).strip().lower())


def _smooth_bump(phase: float, center: float, half_width: float) -> float:
    """严格周期（mod 1）且 C1 平滑的局部凸起函数，窗口外恒为 0。"""
    if half_width <= 0.0:
        return 0.0
    dist = abs(phase - center) % 1.0
    if dist > 0.5:
        dist = 1.0 - dist
    if dist >= half_width:
        return 0.0
    return 0.5 * (1.0 + math.cos(math.pi * dist / half_width))


def _load_and_prepare_image(path: Path, max_image_side: int) -> np.ndarray:
    """读取图片、校正 EXIF 方向、转 RGB、等比缩放到 `<= max_image_side` 并对齐偶数宽高。"""
    with Image.open(path) as img:
        normalized = ImageOps.exif_transpose(img)
        if normalized is None:
            raise ValueError(f"Failed to decode image: {path}")
        rgb = normalized.convert("RGB")
        orig_w, orig_h = rgb.size
        if orig_w <= 0 or orig_h <= 0:
            raise ValueError("Image dimensions must be positive.")

        longest = max(orig_w, orig_h)
        if longest > max_image_side:
            scale = max_image_side / float(longest)
            scaled_w = max(2, min(max_image_side, round(orig_w * scale)))
            scaled_h = max(2, min(max_image_side, round(orig_h * scale)))
        else:
            scaled_w, scaled_h = orig_w, orig_h

        even_w = max(2, scaled_w - (scaled_w % 2))
        even_h = max(2, scaled_h - (scaled_h % 2))
        if (even_w, even_h) != (orig_w, orig_h):
            rgb = rgb.resize((even_w, even_h), Image.Resampling.LANCZOS)

        arr = np.asarray(rgb, dtype=np.uint8)
        if not arr.flags.c_contiguous:
            return np.ascontiguousarray(arr)
        return arr.copy()


def _build_default_portrait_mask(nx: np.ndarray, ny: np.ndarray) -> np.ndarray:
    """平滑中心人像软前景权重（无 GrabCut 耗时与内存开销）。"""
    r2 = (nx / 0.72) ** 2 + ((ny - 0.05) / 0.92) ** 2
    mask = np.clip(1.0 - r2 * 0.58, 0.0, 1.0).astype(np.float32)
    np.multiply(mask, mask, out=mask)
    return mask


def _compute_lightweight_foreground_mask(
    image_rgb: np.ndarray,
    nx: np.ndarray,
    ny: np.ndarray,
) -> np.ndarray:
    """低分辨率（<= 160px）GrabCut 轻量前景软掩码，失败时自动退回平滑中心掩码。"""
    h, w = image_rgb.shape[:2]
    if min(w, h) < 16:
        return _build_default_portrait_mask(nx, ny)

    thumb_max = 160
    longest = max(w, h)
    if longest > thumb_max:
        scale = thumb_max / float(longest)
        tw = max(8, round(w * scale))
        th = max(8, round(h * scale))
        thumb_rgb = cv2.resize(image_rgb, (tw, th), interpolation=cv2.INTER_AREA)
    else:
        tw, th = w, h
        thumb_rgb = image_rgb

    try:
        thumb_bgr = cv2.cvtColor(thumb_rgb, cv2.COLOR_RGB2BGR)
        gc_mask = np.zeros((th, tw), dtype=np.uint8)
        bgd_model = np.zeros((1, 65), dtype=np.float64)
        fgd_model = np.zeros((1, 65), dtype=np.float64)
        rx = max(1, int(tw * 0.12))
        ry = max(1, int(th * 0.06))
        rw = max(2, tw - 2 * rx)
        rh = max(2, th - ry - max(1, int(th * 0.02)))
        if rx + rw >= tw:
            rw = max(1, tw - rx - 1)
        if ry + rh >= th:
            rh = max(1, th - ry - 1)

        cv2.grabCut(
            thumb_bgr,
            gc_mask,
            (rx, ry, rw, rh),
            bgd_model,
            fgd_model,
            iterCount=3,
            mode=cv2.GC_INIT_WITH_RECT,
        )
        fg_small = np.where(
            (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD),
            1.0,
            0.0,
        ).astype(np.float32)

        coverage = float(fg_small.mean())
        if coverage < 0.05 or coverage > 0.97:
            return _build_default_portrait_mask(nx, ny)

        fg_full = cv2.resize(fg_small, (w, h), interpolation=cv2.INTER_LINEAR)
        ksize = max(11, min(31, int(min(w, h) * 0.05)))
        if ksize % 2 == 0:
            ksize += 1
        fg_soft = cv2.GaussianBlur(fg_full, (ksize, ksize), sigmaX=0.0)
        np.clip(fg_soft, 0.0, 1.0, out=fg_soft)
        return fg_soft.astype(np.float32, copy=False)
    except (cv2.error, ValueError, RuntimeError):
        return _build_default_portrait_mask(nx, ny)


def _get_cascade_path(filename: str) -> Path | None:
    cv_data = getattr(cv2, "data", None)
    haarcascades = getattr(cv_data, "haarcascades", None)
    if not haarcascades:
        return None
    candidate = Path(haarcascades) / filename
    return candidate if candidate.is_file() else None


def _load_cascade(filename: str) -> cv2.CascadeClassifier | None:
    """Unicode 路径安全地加载 OpenCV Haar 级联 XML（规避 Windows 中文路径读取失败）。"""
    cascade_path = _get_cascade_path(filename)
    if cascade_path is None:
        return None
    try:
        xml_text = cascade_path.read_text(encoding="utf-8")
        fs = cv2.FileStorage(
            xml_text,
            cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY,
        )
        try:
            node = fs.getFirstTopLevelNode()
            if node.empty():
                return None
            cascade = cv2.CascadeClassifier()
            if not cascade.read(node) or cascade.empty():
                return None
            return cascade
        finally:
            fs.release()
    except (OSError, UnicodeDecodeError, cv2.error):
        return None


def _detect_frontal_face(image_rgb: np.ndarray) -> _FaceRegion | None:
    """高置信度正脸与双眼检测护栏（防过肩大侧颜/背影/静物误触发眨眼）。"""
    h, w = image_rgb.shape[:2]
    if min(w, h) < 48:
        return None

    face_cascade = _load_cascade("haarcascade_frontalface_default.xml")
    if face_cascade is None:
        return None

    det_max = 480
    longest = max(w, h)
    if longest > det_max:
        scale = det_max / float(longest)
        dw = max(48, round(w * scale))
        dh = max(48, round(h * scale))
        small_rgb = cv2.resize(image_rgb, (dw, dh), interpolation=cv2.INTER_AREA)
    else:
        scale = 1.0
        dw, dh = w, h
        small_rgb = image_rgb

    gray = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2GRAY)
    gray_eq = cv2.equalizeHist(gray)
    min_face_side = max(24, int(min(dw, dh) * 0.16))
    try:
        candidates = face_cascade.detectMultiScale(
            gray_eq,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(min_face_side, min_face_side),
        )
    except cv2.error:
        return None

    if len(candidates) == 0:
        return None

    inv_scale = 1.0 / scale
    best_face: tuple[int, int, int, int] | None = None
    best_area = 0
    for fx_s, fy_s, fw_s, fh_s in candidates:
        fx = int(round(fx_s * inv_scale))
        fy = int(round(fy_s * inv_scale))
        fw = int(round(fw_s * inv_scale))
        fh = int(round(fh_s * inv_scale))

        w_ratio = fw / float(w)
        h_ratio = fh / float(h)
        if not (0.16 <= w_ratio <= 0.85 and 0.16 <= h_ratio <= 0.85):
            continue
        aspect = fw / float(max(1, fh))
        if not (0.72 <= aspect <= 1.35):
            continue
        cx_ratio = (fx + fw * 0.5) / float(w)
        cy_ratio = (fy + fh * 0.5) / float(h)
        if not (0.15 <= cx_ratio <= 0.85 and 0.08 <= cy_ratio <= 0.80):
            continue

        area = fw * fh
        if area > best_area:
            best_area = area
            best_face = (fx, fy, fw, fh)

    if best_face is None:
        return None

    fx, fy, fw, fh = best_face
    eyes = _detect_eye_pair(gray_eq, best_face, scale)
    if not eyes:
        # 严格几何回退：仅当正脸框已通过 minNeighbors=5 与全部几何护栏时
        # 才估计对称双眼局部区域（避免侧颜产生鬼畜黑块）。
        eyes = (
            _EyeRegion(
                cx=fx + fw * 0.32,
                cy=fy + fh * 0.39,
                rx=max(4.0, fw * 0.13),
                ry=max(3.0, fh * 0.075),
                side="left",
            ),
            _EyeRegion(
                cx=fx + fw * 0.68,
                cy=fy + fh * 0.39,
                rx=max(4.0, fw * 0.13),
                ry=max(3.0, fh * 0.075),
                side="right",
            ),
        )
    return _FaceRegion(x=fx, y=fy, w=fw, h=fh, eyes=eyes)


def _detect_eye_pair(
    gray_eq: np.ndarray,
    face_box: tuple[int, int, int, int],
    scale: float,
) -> tuple[_EyeRegion, ...]:
    eye_cascade = _load_cascade("haarcascade_eye.xml")
    if eye_cascade is None:
        return ()

    fx, fy, fw, fh = face_box
    roi_x0 = max(0, int(round(fx * scale)))
    roi_y0 = max(0, int(round((fy + fh * 0.15) * scale)))
    roi_x1 = min(gray_eq.shape[1], int(round((fx + fw) * scale)))
    roi_y1 = min(gray_eq.shape[0], int(round((fy + fh * 0.62) * scale)))
    if roi_x1 - roi_x0 < 16 or roi_y1 - roi_y0 < 10:
        return ()

    roi = gray_eq[roi_y0:roi_y1, roi_x0:roi_x1]
    try:
        raw_eyes = eye_cascade.detectMultiScale(
            roi,
            scaleFactor=1.08,
            minNeighbors=4,
            minSize=(max(8, int((roi_x1 - roi_x0) * 0.12)), max(6, int((roi_y1 - roi_y0) * 0.12))),
        )
    except cv2.error:
        return ()

    if len(raw_eyes) < 2:
        return ()

    inv_scale = 1.0 / scale
    parsed: list[tuple[float, float, float, float]] = []
    for ex_s, ey_s, ew_s, eh_s in raw_eyes:
        ex = (roi_x0 + ex_s) * inv_scale
        ey = (roi_y0 + ey_s) * inv_scale
        ew = ew_s * inv_scale
        eh = eh_s * inv_scale
        if not (0.10 * fw <= ew <= 0.42 * fw and 0.08 * fh <= eh <= 0.35 * fh):
            continue
        parsed.append((ex + ew * 0.5, ey + eh * 0.5, ew * 0.52, eh * 0.42))

    if len(parsed) < 2:
        return ()

    mid_x = fx + fw * 0.5
    left_cands = [e for e in parsed if e[0] < mid_x]
    right_cands = [e for e in parsed if e[0] >= mid_x]
    if not left_cands or not right_cands:
        return ()

    best_pair: tuple[
        tuple[float, float, float, float],
        tuple[float, float, float, float],
    ] | None = None
    best_score = float("inf")
    for le in left_cands:
        for re in right_cands:
            y_diff = abs(le[1] - re[1])
            if y_diff > fh * 0.14:
                continue
            x_span = re[0] - le[0]
            if not (fw * 0.18 <= x_span <= fw * 0.72):
                continue
            size_diff = abs(le[2] - re[2]) / max(le[2], re[2], 1.0)
            if size_diff > 0.45:
                continue
            score = y_diff + size_diff * fh * 0.25
            if score < best_score:
                best_score = score
                best_pair = (le, re)

    if best_pair is None:
        return ()

    le, re = best_pair
    return (
        _EyeRegion(cx=le[0], cy=le[1], rx=max(4.0, le[2]), ry=max(3.0, le[3]), side="left"),
        _EyeRegion(cx=re[0], cy=re[1], rx=max(4.0, re[2]), ry=max(3.0, re[3]), side="right"),
    )


def _prepare_render_state(
    input_path: Path,
    motion: MotionPreset,
    options: LocalRenderOptions,
) -> _RenderState:
    """在工作线程中加载图像、预计算坐标网格/软权重与预分配全部可复用缓冲。"""
    image_rgb = _load_and_prepare_image(input_path, options.max_image_side)
    height, width = image_rgb.shape[:2]

    xs = np.arange(width, dtype=np.float32)
    ys = np.arange(height, dtype=np.float32)
    base_x, base_y = np.meshgrid(xs, ys)

    half_w = max(1.0, (width - 1) * 0.5)
    half_h = max(1.0, (height - 1) * 0.5)
    nx = ((base_x - half_w) / half_w).astype(np.float32, copy=False)
    ny = ((base_y - half_h) / half_h).astype(np.float32, copy=False)

    # 胸腹呼吸软权重：聚焦中下部核心区域，四周自然衰减至 0
    breathing_mask = (
        np.exp(-((nx / 0.65) ** 2 + ((ny - 0.18) / 0.58) ** 2)).astype(np.float32)
    )
    # 发丝/衣摆摇曳软权重：顶部固定锚点少动，两侧发丝与下摆更柔和
    vertical_sway = np.clip((ny + 0.65) / 1.65, 0.0, 1.0).astype(np.float32)
    edge_sway = np.clip(0.35 + 0.65 * np.abs(nx), 0.0, 1.0).astype(np.float32)
    sway_mask = (vertical_sway * edge_sway).astype(np.float32, copy=False)
    # 头部/点头权重：聚焦上半中央
    head_mask = (
        np.exp(-((nx / 0.58) ** 2 + ((ny + 0.25) / 0.62) ** 2)).astype(np.float32)
    )

    if options.enable_matting:
        parallax_mask = _compute_lightweight_foreground_mask(image_rgb, nx, ny)
    else:
        parallax_mask = _build_default_portrait_mask(nx, ny)

    face = _detect_frontal_face(image_rgb)

    return _RenderState(
        image_rgb=image_rgb,
        width=width,
        height=height,
        total_frames=options.total_frames,
        motion=motion,
        enable_matting=options.enable_matting,
        base_x=base_x,
        base_y=base_y,
        nx=nx,
        ny=ny,
        breathing_mask=breathing_mask,
        sway_mask=sway_mask,
        parallax_mask=parallax_mask,
        head_mask=head_mask,
        face=face,
        map_x=np.empty((height, width), dtype=np.float32),
        map_y=np.empty((height, width), dtype=np.float32),
        tmp_buf=np.empty((height, width), dtype=np.float32),
        frame_buf=np.empty((height, width, 3), dtype=np.uint8),
    )


def _apply_eye_closure(
    state: _RenderState,
    eye: _EyeRegion,
    closure: float,
) -> None:
    """仅在眼部局部 ROI 切片上施加平滑周期性闭合微变形（无黑块、零整帧分配）。"""
    if closure <= 1e-4:
        return
    h, w = state.height, state.width
    pad_x = eye.rx * 1.45
    pad_y = eye.ry * 1.85
    x0 = max(0, int(math.floor(eye.cx - pad_x)))
    x1 = min(w, int(math.ceil(eye.cx + pad_x)))
    y0 = max(0, int(math.floor(eye.cy - pad_y)))
    y1 = min(h, int(math.ceil(eye.cy + pad_y)))
    if x1 <= x0 or y1 <= y0:
        return

    xs = (np.arange(x0, x1, dtype=np.float32) - np.float32(eye.cx)) / np.float32(pad_x)
    ys = (np.arange(y0, y1, dtype=np.float32) - np.float32(eye.cy)) / np.float32(pad_y)
    dx_norm, dy_norm = np.meshgrid(xs, ys)
    r2 = dx_norm * dx_norm + dy_norm * dy_norm
    weight = np.clip(1.0 - r2, 0.0, 1.0)
    weight *= weight
    dy_px = (np.arange(y0, y1, dtype=np.float32) - np.float32(eye.cy))[:, None]
    # 逆向映射：沿垂直方向向外采样上下眼睑皮肤，形成自然闭合感。
    state.map_y[y0:y1, x0:x1] += dy_px * weight * np.float32(1.55 * closure)


def _apply_smile_lift(state: _RenderState, smile_amount: float) -> None:
    """在正脸下部/面颊区域施加极轻微的周期性微笑上扬微变形。"""
    if smile_amount <= 1e-4:
        return
    if state.face is not None:
        fx, fy, fw, fh = state.face.x, state.face.y, state.face.w, state.face.h
        cx = fx + fw * 0.5
        cy = fy + fh * 0.72
        rx = fw * 0.42
        ry = fh * 0.24
    else:
        cx = state.width * 0.5
        cy = state.height * 0.58
        rx = state.width * 0.16
        ry = state.height * 0.10

    x0 = max(0, int(math.floor(cx - rx)))
    x1 = min(state.width, int(math.ceil(cx + rx)))
    y0 = max(0, int(math.floor(cy - ry)))
    y1 = min(state.height, int(math.ceil(cy + ry)))
    if x1 <= x0 or y1 <= y0:
        return

    dx = (np.arange(x0, x1, dtype=np.float32) - np.float32(cx)) / np.float32(max(1.0, rx))
    dy = (np.arange(y0, y1, dtype=np.float32) - np.float32(cy)) / np.float32(max(1.0, ry))
    gx, gy = np.meshgrid(dx, dy)
    weight = np.clip(1.0 - (gx * gx + gy * gy), 0.0, 1.0)
    weight *= weight
    # 嘴角两侧微幅上扬（逆向映射 y += 正值表示向上拉起）
    corner_lift = np.float32(smile_amount * max(1.0, ry * 0.12))
    state.map_y[y0:y1, x0:x1] += weight * (gx * gx) * corner_lift
    # 微幅横向舒展
    state.map_x[y0:y1, x0:x1] -= weight * gx * np.float32(smile_amount * max(0.8, rx * 0.04))


def _render_frame(state: _RenderState, frame_idx: int) -> bytes:
    """复用预分配缓冲生成单帧 RGB24 字节串（在工作线程中执行）。"""
    phase = (frame_idx % state.total_frames) / float(state.total_frames)
    angle = 2.0 * math.pi * phase
    scale_ref = float(max(state.width, state.height))

    sin1 = math.sin(angle)
    cos1 = math.cos(angle)
    sin2 = math.sin(2.0 * angle)
    motion = state.motion

    # 动作参数配置（均严格周期闭环）
    breath_amp = 0.0060
    sway_amp = 0.0042
    parallax_x_amp = 0.0038
    parallax_y_amp = 0.0018
    nod_amp = 0.0
    sway_wave = math.sin(angle + 0.55)

    if motion == MotionPreset.BLINK:
        breath_amp = 0.0048
        sway_amp = 0.0032
        parallax_x_amp = 0.0024
    elif motion == MotionPreset.SMILE:
        breath_amp = 0.0068
        sway_amp = 0.0038
        parallax_x_amp = 0.0030
        parallax_y_amp = 0.0024
    elif motion == MotionPreset.NOD:
        breath_amp = 0.0052
        sway_amp = 0.0048
        parallax_x_amp = 0.0022
        nod_amp = 0.0115
        sway_wave = math.sin(angle - 0.50)
    elif motion == MotionPreset.WINK:
        breath_amp = 0.0056
        sway_amp = 0.0048
        parallax_x_amp = 0.0044
        parallax_y_amp = 0.0022

    # 1. 初始化为基准恒等网格
    np.copyto(state.map_x, state.base_x)
    np.copyto(state.map_y, state.base_y)

    # 2. 胸腹呼吸起伏（中心微幅竖向与径向呼吸缩放）
    breath_px = np.float32(sin1 * breath_amp * scale_ref)
    np.multiply(state.breathing_mask, breath_px, out=state.tmp_buf)
    np.add(state.map_y, state.tmp_buf, out=state.map_y)

    np.multiply(state.breathing_mask, state.nx, out=state.tmp_buf)
    np.multiply(state.tmp_buf, np.float32(-sin1 * breath_amp * 0.42 * scale_ref), out=state.tmp_buf)
    np.add(state.map_x, state.tmp_buf, out=state.map_x)

    # 3. 发丝/衣摆柔和摇曳
    sway_px = np.float32(sway_wave * sway_amp * scale_ref)
    np.multiply(state.sway_mask, sway_px, out=state.tmp_buf)
    np.add(state.map_x, state.tmp_buf, out=state.map_x)

    # 4. 2.5D 视差微移（开启轻量前景分离时背景呈现反相视差增强立体感）
    px_shift = np.float32(sin1 * parallax_x_amp * scale_ref)
    py_shift = np.float32((cos1 - 1.0) * 0.5 * parallax_y_amp * scale_ref)
    if state.enable_matting:
        # fg: +1.0, bg: -0.35 -> factor = 1.35 * mask - 0.35
        np.multiply(state.parallax_mask, np.float32(1.35), out=state.tmp_buf)
        np.subtract(state.tmp_buf, np.float32(0.35), out=state.tmp_buf)
        np.multiply(state.tmp_buf, px_shift, out=state.tmp_buf)
        np.add(state.map_x, state.tmp_buf, out=state.map_x)
        np.multiply(state.parallax_mask, np.float32(1.35), out=state.tmp_buf)
        np.subtract(state.tmp_buf, np.float32(0.35), out=state.tmp_buf)
        np.multiply(state.tmp_buf, py_shift, out=state.tmp_buf)
        np.add(state.map_y, state.tmp_buf, out=state.map_y)
    else:
        np.multiply(state.parallax_mask, px_shift, out=state.tmp_buf)
        np.add(state.map_x, state.tmp_buf, out=state.map_x)
        np.multiply(state.parallax_mask, py_shift, out=state.tmp_buf)
        np.add(state.map_y, state.tmp_buf, out=state.map_y)

    # 5. 点头动作
    if nod_amp > 0.0:
        nod_px = np.float32((sin1 + 0.25 * sin2) * nod_amp * scale_ref)
        np.multiply(state.head_mask, nod_px, out=state.tmp_buf)
        np.add(state.map_y, state.tmp_buf, out=state.map_y)

    # 6. 微笑局部上扬
    if motion == MotionPreset.SMILE:
        smile_pulse = 0.5 * (1.0 - cos1)
        _apply_smile_lift(state, smile_pulse)

    # 7. 正脸护栏下的自然眨眼 / 眨单眼
    if state.face is not None and state.face.eyes:
        if motion == MotionPreset.IDLE:
            closure = 0.72 * _smooth_bump(phase, center=0.55, half_width=0.11)
            for eye in state.face.eyes:
                _apply_eye_closure(state, eye, closure)
        elif motion == MotionPreset.BLINK:
            closure = _smooth_bump(phase, center=0.45, half_width=0.13)
            for eye in state.face.eyes:
                _apply_eye_closure(state, eye, closure)
        elif motion == MotionPreset.WINK:
            closure = _smooth_bump(phase, center=0.50, half_width=0.16)
            target_eye = next(
                (e for e in state.face.eyes if e.side == "right"),
                state.face.eyes[0],
            )
            _apply_eye_closure(state, target_eye, closure)

    # 8. 越界钳位并执行双线性重映射至预分配缓冲
    np.clip(state.map_x, 0.0, float(state.width - 1), out=state.map_x)
    np.clip(state.map_y, 0.0, float(state.height - 1), out=state.map_y)
    cv2.remap(
        state.image_rgb,
        state.map_x,
        state.map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
        dst=state.frame_buf,
    )
    return state.frame_buf.tobytes()


class Local25DEngine:
    """4C4G 纯本地 CPU 2.5D 降级渲染引擎。"""

    def __init__(
        self,
        *,
        media_processor: MediaProcessor | None = None,
        default_options: LocalRenderOptions | None = None,
    ) -> None:
        self._default_options = default_options or LocalRenderOptions()
        self._media_processor = media_processor or MediaProcessor(
            max_image_side=self._default_options.max_image_side,
            ffmpeg_threads=self._default_options.ffmpeg_threads,
        )
        self._render_semaphore = asyncio.Semaphore(1)

    async def render(
        self,
        input_path: Path | str,
        output_path: Path | str,
        *,
        motion: MotionPreset | str = MotionPreset.IDLE,
        output_format: OutputFormat | str = OutputFormat.MP4,
        options: LocalRenderOptions | None = None,
    ) -> Path:
        """将输入图流式渲染为周期循环 MP4 或 GIF，全程不阻塞 asyncio 主事件循环。"""
        parsed_motion = _parse_motion(motion)
        parsed_format = _parse_output_format(output_format)
        opts = options or self._default_options
        src_path = Path(input_path)
        dst_path = Path(output_path)

        async with self._render_semaphore:
            state = await asyncio.to_thread(
                _prepare_render_state,
                src_path,
                parsed_motion,
                opts,
            )

            async def _frame_stream() -> AsyncIterator[bytes]:
                for frame_idx in range(state.total_frames):
                    frame_bytes = await asyncio.to_thread(_render_frame, state, frame_idx)
                    yield frame_bytes

            if parsed_format == OutputFormat.MP4:
                return await self._media_processor.encode_mp4_from_frames(
                    _frame_stream(),
                    dst_path,
                    width=state.width,
                    height=state.height,
                    fps=opts.fps,
                    ffmpeg_threads=opts.ffmpeg_threads,
                )
            return await self._media_processor.encode_gif_from_frames(
                _frame_stream(),
                dst_path,
                width=state.width,
                height=state.height,
                fps=opts.fps,
                ffmpeg_threads=opts.ffmpeg_threads,
            )
