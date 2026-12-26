"""4C4G 纯本地 CPU 2.5D Live2D 风格降级渲染引擎（v2）。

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
- v2 动效与护栏：
  - 自适应软前景掩码（边界 Lab 背景色差 + Sobel 线条细节能量 + 温和肖像先验）与
    加权人物重心定位；`enable_matting=True` 时融合 GrabCut（`5%/3%/90%/95%`）；
  - 安全 Overscan + 呼吸推拉缩放 + 各向同性像素空间头身微倾摆（消除边缘镜像拉扯）；
  - 双频行波发丝/衣摆飘拂（三角和差预计算相位，零逐帧全图 sin/cos）；
  - 始终启用的前后景反相 2.5D 视差、胸腹呼吸与清晰区分的 5 种整数谐波无缝预设；
  - 双级联 Haar 正脸检测护栏（default -> alt2）保护眨眼与修复后的嘴角微笑上扬；
  - 可选柔和氛围光效（呼吸明暗脉动 + 18 颗自适应配色闭合循环微光粒子）。
"""

from __future__ import annotations

import asyncio
import hashlib
import math
import random
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from .media_utils import MediaProcessor
from .models import MotionPreset, OutputFormat

__all__ = [
    "Local25DEngine",
    "LocalRenderOptions",
]

_MIN_MOTION_STRENGTH = 0.4
_MAX_MOTION_STRENGTH = 2.0
_PARTICLE_COUNT = 18


@dataclass(slots=True)
class LocalRenderOptions:
    """本地 2.5D 引擎渲染参数。"""

    fps: int = 24
    duration_sec: float = 3.0
    max_image_side: int = 720
    enable_matting: bool = False
    motion_strength: float = 1.0
    enable_atmosphere: bool = True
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
            isinstance(self.motion_strength, bool)
            or not isinstance(self.motion_strength, int | float)
            or not math.isfinite(self.motion_strength)
            or not (_MIN_MOTION_STRENGTH <= float(self.motion_strength) <= _MAX_MOTION_STRENGTH)
        ):
            raise ValueError(
                f"motion_strength must be a finite number in "
                f"{_MIN_MOTION_STRENGTH}..{_MAX_MOTION_STRENGTH}."
            )
        self.motion_strength = float(self.motion_strength)
        if not isinstance(self.enable_atmosphere, bool):
            raise ValueError("enable_atmosphere must be a bool.")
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

    @property
    def cx(self) -> float:
        return self.x + self.w * 0.5

    @property
    def cy(self) -> float:
        return self.y + self.h * 0.5


@dataclass(slots=True)
class _Particle:
    """自适应配色、严格周期闭合的柔和微光粒子参数。"""

    x0: float
    y0: float
    amp_x: float
    amp_y: float
    freq_x: int
    freq_y: int
    phi_x: float
    phi_y: float
    radius: float
    base_alpha: float
    tw_freq: int
    tw_phase: float
    color_rgb: np.ndarray  # float32 shape (3,) in 0..1


@dataclass(slots=True)
class _RenderState:
    """单次渲染复用的预计算网格与预分配帧缓冲。"""

    image_rgb: np.ndarray
    width: int
    height: int
    total_frames: int
    motion: MotionPreset
    enable_matting: bool
    motion_strength: float
    enable_atmosphere: bool
    fg_cx: float
    fg_cy: float
    zoom_cx: float
    zoom_cy: float
    pivot_x: float
    pivot_y: float
    base_x: np.ndarray
    base_y: np.ndarray
    nx: np.ndarray
    ny: np.ndarray
    breathing_mask: np.ndarray
    breathing_x_mask: np.ndarray
    hair_flow_mask: np.ndarray
    parallax_mask: np.ndarray
    head_mask: np.ndarray
    upper_tilt_mask: np.ndarray
    cos_wp1: np.ndarray
    sin_wp1: np.ndarray
    cos_wp2: np.ndarray
    sin_wp2: np.ndarray
    atmo_glow_mask: np.ndarray | None
    particles: tuple[_Particle, ...]
    face: _FaceRegion | None
    map_x: np.ndarray
    map_y: np.ndarray
    tmp_buf: np.ndarray
    tmp_buf2: np.ndarray
    tmp_buf3: np.ndarray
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
    """平滑中心人像软前景权重（兼容保留，同时作为自适应掩码温和先验）。"""
    r2 = (nx / 0.72) ** 2 + ((ny - 0.05) / 0.92) ** 2
    mask = np.clip(1.0 - r2 * 0.58, 0.0, 1.0).astype(np.float32)
    np.multiply(mask, mask, out=mask)
    return mask


def _resize_to_thumb(image_rgb: np.ndarray, thumb_max: int = 160) -> np.ndarray:
    h, w = image_rgb.shape[:2]
    longest = max(w, h)
    if longest > thumb_max:
        scale = thumb_max / float(longest)
        tw = max(8, round(w * scale))
        th = max(8, round(h * scale))
        return cv2.resize(image_rgb, (tw, th), interpolation=cv2.INTER_AREA)
    return image_rgb


def _compute_adaptive_foreground_mask(
    image_rgb: np.ndarray,
    nx: np.ndarray,
    ny: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """在 `<= 160px` 缩略图上融合三项信号生成平滑自适应前景掩码与线条细节图。

    返回 `(adaptive_fg, detail_soft)`，均为 `(h, w)` 的 `float32` 数组，取值 `[0, 1]`。
    """
    h, w = image_rgb.shape[:2]
    if min(w, h) < 16:
        default_mask = _build_default_portrait_mask(nx, ny)
        return default_mask, np.full((h, w), 0.5, dtype=np.float32)

    thumb_rgb = _resize_to_thumb(image_rgb, thumb_max=160)
    th, tw = thumb_rgb.shape[:2]

    # 1. 边界背景色差（上边 6%、左右两侧 4%，排除底部常接触肩颈衣领）
    thumb_lab = cv2.cvtColor(thumb_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    top_h = max(1, int(round(th * 0.06)))
    side_w = max(1, int(round(tw * 0.04)))
    side_h = max(top_h, int(round(th * 0.78)))
    mid_x = max(1, tw // 2)

    left_samples = np.concatenate(
        [
            thumb_lab[:top_h, :mid_x].reshape(-1, 3),
            thumb_lab[:side_h, :side_w].reshape(-1, 3),
        ],
        axis=0,
    )
    right_samples = np.concatenate(
        [
            thumb_lab[:top_h, mid_x:].reshape(-1, 3),
            thumb_lab[:side_h, tw - side_w :].reshape(-1, 3),
        ],
        axis=0,
    )
    left_bg = np.median(left_samples, axis=0)
    right_bg = np.median(right_samples, axis=0)

    diff_left = np.linalg.norm(thumb_lab - left_bg, axis=2)
    diff_right = np.linalg.norm(thumb_lab - right_bg, axis=2)
    min_dist = np.minimum(diff_left, diff_right)
    dist_floor = float(np.percentile(min_dist, 12))
    dist_scale = max(24.0, float(np.percentile(min_dist, 92)) - dist_floor)
    color_fg = np.clip((min_dist - dist_floor) / dist_scale, 0.0, 1.0).astype(np.float32)

    # 2. 纹理/线稿细节能量（Sobel 梯度幅值柔和模糊归一化）
    thumb_gray = cv2.cvtColor(thumb_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    grad_x = cv2.Sobel(thumb_gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(thumb_gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.hypot(grad_x, grad_y)
    detail_k = max(5, min(15, int(min(tw, th) * 0.07)))
    if detail_k % 2 == 0:
        detail_k += 1
    mag_soft = cv2.GaussianBlur(grad_mag, (detail_k, detail_k), sigmaX=0.0)
    mag_scale = max(12.0, float(np.percentile(mag_soft, 95)))
    detail_small = np.clip(mag_soft / mag_scale, 0.0, 1.0).astype(np.float32)

    # 3. 融合视觉线索与温和肖像先验并大核平滑
    visual_fg = np.clip(0.58 * color_fg + 0.42 * detail_small, 0.0, 1.0)
    t_half_w = max(1.0, (tw - 1) * 0.5)
    t_half_h = max(1.0, (th - 1) * 0.5)
    tx = (np.arange(tw, dtype=np.float32) - t_half_w) / t_half_w
    ty = (np.arange(th, dtype=np.float32) - t_half_h) / t_half_h
    tnx, tny = np.meshgrid(tx, ty)
    portrait_prior = _build_default_portrait_mask(tnx, tny)

    fg_small = np.clip(0.32 * portrait_prior + 0.68 * visual_fg, 0.0, 1.0).astype(np.float32)
    smooth_k = max(9, min(25, int(min(tw, th) * 0.13)))
    if smooth_k % 2 == 0:
        smooth_k += 1
    fg_small = cv2.GaussianBlur(fg_small, (smooth_k, smooth_k), sigmaX=0.0)
    np.clip(fg_small, 0.0, 1.0, out=fg_small)

    fg_full = cv2.resize(fg_small, (w, h), interpolation=cv2.INTER_LINEAR)
    detail_full = cv2.resize(detail_small, (w, h), interpolation=cv2.INTER_LINEAR)
    np.clip(fg_full, 0.0, 1.0, out=fg_full)
    np.clip(detail_full, 0.0, 1.0, out=detail_full)
    return fg_full.astype(np.float32, copy=False), detail_full.astype(np.float32, copy=False)


def _compute_lightweight_foreground_mask(
    image_rgb: np.ndarray,
    nx: np.ndarray,
    ny: np.ndarray,
    adaptive_fg: np.ndarray | None = None,
) -> np.ndarray:
    """低分辨率（<= 160px）GrabCut 轻量前景软掩码，与自适应前景平滑融合。"""
    fallback_fg = (
        adaptive_fg if adaptive_fg is not None else _build_default_portrait_mask(nx, ny)
    )
    h, w = image_rgb.shape[:2]
    if min(w, h) < 16:
        return fallback_fg

    thumb_rgb = _resize_to_thumb(image_rgb, thumb_max=160)
    th, tw = thumb_rgb.shape[:2]

    try:
        thumb_bgr = cv2.cvtColor(thumb_rgb, cv2.COLOR_RGB2BGR)
        gc_mask = np.zeros((th, tw), dtype=np.uint8)
        bgd_model = np.zeros((1, 65), dtype=np.float64)
        fgd_model = np.zeros((1, 65), dtype=np.float64)
        # 宽松边距 (5% w, 3% h, 90% w, 95% h)，避免裁切左侧/顶部发丝
        rx = max(1, int(round(tw * 0.05)))
        ry = max(1, int(round(th * 0.03)))
        rw = max(2, int(round(tw * 0.90)))
        rh = max(2, int(round(th * 0.95)))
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
            return fallback_fg

        # 在 <= 160px 缩略图上先做大核高斯平滑再上采样：省 CPU 且消除硬边导致的 Jacobian 折叠
        smooth_k = max(15, min(35, int(min(tw, th) * 0.18)))
        if smooth_k % 2 == 0:
            smooth_k += 1
        fg_small = cv2.GaussianBlur(fg_small, (smooth_k, smooth_k), sigmaX=0.0)
        np.clip(fg_small, 0.0, 1.0, out=fg_small)
        fg_soft = cv2.resize(fg_small, (w, h), interpolation=cv2.INTER_LINEAR)
        np.clip(fg_soft, 0.0, 1.0, out=fg_soft)

        blended = 0.65 * fg_soft + 0.35 * fallback_fg
        np.clip(blended, 0.0, 1.0, out=blended)
        return blended.astype(np.float32, copy=False)
    except (cv2.error, ValueError, RuntimeError):
        return fallback_fg


def _compute_foreground_centroid(
    fg_mask: np.ndarray,
    base_x: np.ndarray,
    base_y: np.ndarray,
    face: _FaceRegion | None,
    width: int,
    height: int,
) -> tuple[float, float]:
    """计算前景加权人物重心（结合检出人脸中心并钳位至安全区域）。"""
    weight_sum = float(fg_mask.sum())
    if weight_sum > 1e-3:
        cx = float((fg_mask * base_x).sum() / weight_sum)
        cy = float((fg_mask * base_y).sum() / weight_sum)
    else:
        cx = width * 0.5
        cy = height * 0.48

    if face is not None:
        cx = 0.45 * cx + 0.55 * face.cx
        cy = 0.45 * cy + 0.55 * (face.cy + face.h * 0.12)

    cx = min(width * 0.72, max(width * 0.28, cx))
    cy = min(height * 0.64, max(height * 0.28, cy))
    return cx, cy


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


def _pick_best_face_candidate(
    candidates: np.ndarray | tuple[()],
    scale: float,
    width: int,
    height: int,
) -> tuple[int, int, int, int] | None:
    """对 Haar 检测候选框施加严格几何护栏并挑选最大合法正脸。"""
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

        w_ratio = fw / float(width)
        h_ratio = fh / float(height)
        if not (0.16 <= w_ratio <= 0.85 and 0.16 <= h_ratio <= 0.85):
            continue
        aspect = fw / float(max(1, fh))
        if not (0.72 <= aspect <= 1.35):
            continue
        cx_ratio = (fx + fw * 0.5) / float(width)
        cy_ratio = (fy + fh * 0.5) / float(height)
        if not (0.15 <= cx_ratio <= 0.85 and 0.08 <= cy_ratio <= 0.80):
            continue

        area = fw * fh
        if area > best_area:
            best_area = area
            best_face = (fx, fy, fw, fh)
    return best_face


def _detect_frontal_face(image_rgb: np.ndarray) -> _FaceRegion | None:
    """高置信度正脸与双眼检测护栏（优先 default，未命中时尝试 alt2）。"""
    h, w = image_rgb.shape[:2]
    if min(w, h) < 48:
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

    best_face: tuple[int, int, int, int] | None = None
    for cascade_name in (
        "haarcascade_frontalface_default.xml",
        "haarcascade_frontalface_alt2.xml",
    ):
        face_cascade = _load_cascade(cascade_name)
        if face_cascade is None:
            continue
        try:
            candidates = face_cascade.detectMultiScale(
                gray_eq,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(min_face_side, min_face_side),
            )
        except cv2.error:
            continue
        best_face = _pick_best_face_candidate(candidates, scale, w, h)
        if best_face is not None:
            break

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
            minSize=(
                max(8, int((roi_x1 - roi_x0) * 0.12)),
                max(6, int((roi_y1 - roi_y0) * 0.12)),
            ),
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


def _extract_particle_tint(image_rgb: np.ndarray, fg_mask: np.ndarray) -> np.ndarray:
    """从前景最亮 8% 像素提取主高光色并与白色柔和混合（0.62*white + 0.38*highlight）。"""
    fg_pixels = image_rgb[fg_mask > 0.35]
    if fg_pixels.shape[0] < 16:
        fg_pixels = image_rgb.reshape(-1, 3)
    if fg_pixels.shape[0] == 0:
        return np.array([1.0, 1.0, 1.0], dtype=np.float32)

    pixels_f = fg_pixels.astype(np.float32)
    lum = 0.299 * pixels_f[:, 0] + 0.587 * pixels_f[:, 1] + 0.114 * pixels_f[:, 2]
    threshold = float(np.percentile(lum, 92))
    bright = pixels_f[lum >= threshold]
    if bright.shape[0] == 0:
        highlight = np.array([255.0, 255.0, 255.0], dtype=np.float32)
    else:
        highlight = np.median(bright, axis=0)
    blended = np.clip(0.62 * 255.0 + 0.38 * highlight, 0.0, 255.0) / 255.0
    return blended.astype(np.float32)


def _build_particles(
    width: int,
    height: int,
    motion: MotionPreset,
    tint_rgb: np.ndarray,
    avoid_cx: float,
    avoid_cy: float,
    avoid_rx: float,
    avoid_ry: float,
) -> tuple[_Particle, ...]:
    """按 `(width, height, motion.value)` 确定性播种生成 18 颗避开五官的微光粒子。"""
    digest = hashlib.blake2b(
        f"{width}x{height}:{motion.value}".encode("ascii"),
        digest_size=8,
    ).digest()
    rng = random.Random(int.from_bytes(digest, "big"))
    scale_ref = float(max(width, height))
    radius_scale = scale_ref / 720.0

    particles: list[_Particle] = []
    for _ in range(_PARTICLE_COUNT):
        x0 = rng.uniform(0.06 * width, 0.94 * width)
        y0 = rng.uniform(0.06 * height, 0.92 * height)
        for _attempt in range(18):
            cand_x = rng.uniform(0.06 * width, 0.94 * width)
            cand_y = rng.uniform(0.06 * height, 0.92 * height)
            dx_n = (cand_x - avoid_cx) / max(1.0, avoid_rx)
            dy_n = (cand_y - avoid_cy) / max(1.0, avoid_ry)
            if dx_n * dx_n + dy_n * dy_n >= 1.15:
                x0, y0 = cand_x, cand_y
                break

        radius = max(1.6, rng.uniform(2.2, 7.2) * radius_scale)
        amp_x = rng.uniform(0.012, 0.036) * width
        amp_y = rng.uniform(0.012, 0.038) * height
        freq_x = rng.choice((1, 2))
        freq_y = rng.choice((1, 2))
        phi_x = rng.uniform(0.0, 2.0 * math.pi)
        phi_y = rng.uniform(0.0, 2.0 * math.pi)
        base_alpha = rng.uniform(0.16, 0.36)
        tw_freq = rng.choice((1, 2))
        tw_phase = rng.uniform(0.0, 2.0 * math.pi)

        # 微调每颗粒子亮色，呈现自然柔和闪烁层次
        tone_jitter = rng.uniform(0.90, 1.06)
        p_color = np.clip(tint_rgb * tone_jitter, 0.0, 1.0).astype(np.float32)

        particles.append(
            _Particle(
                x0=x0,
                y0=y0,
                amp_x=amp_x,
                amp_y=amp_y,
                freq_x=freq_x,
                freq_y=freq_y,
                phi_x=phi_x,
                phi_y=phi_y,
                radius=radius,
                base_alpha=base_alpha,
                tw_freq=tw_freq,
                tw_phase=tw_phase,
                color_rgb=p_color,
            )
        )
    return tuple(particles)


def _prepare_render_state(
    input_path: Path,
    motion: MotionPreset,
    options: LocalRenderOptions,
) -> _RenderState:
    """在工作线程中加载图像、预计算自适应掩码/物理场/波相位与全部可复用缓冲。"""
    image_rgb = _load_and_prepare_image(input_path, options.max_image_side)
    height, width = image_rgb.shape[:2]

    xs = np.arange(width, dtype=np.float32)
    ys = np.arange(height, dtype=np.float32)
    base_x, base_y = np.meshgrid(xs, ys)

    half_w = max(1.0, (width - 1) * 0.5)
    half_h = max(1.0, (height - 1) * 0.5)
    nx = ((base_x - half_w) / half_w).astype(np.float32, copy=False)
    ny = ((base_y - half_h) / half_h).astype(np.float32, copy=False)

    # 1. 正脸检测与自适应软前景掩码
    face = _detect_frontal_face(image_rgb)
    adaptive_fg, detail_soft = _compute_adaptive_foreground_mask(image_rgb, nx, ny)
    if options.enable_matting:
        fg_mask = _compute_lightweight_foreground_mask(
            image_rgb, nx, ny, adaptive_fg=adaptive_fg
        )
    else:
        fg_mask = adaptive_fg

    fg_cx, fg_cy = _compute_foreground_centroid(fg_mask, base_x, base_y, face, width, height)
    zoom_cx = fg_cx
    zoom_cy = max(height * 0.14, fg_cy - 0.08 * height)

    # 2. 颈胸微倾摆枢轴与上身旋转掩码
    if face is not None:
        pivot_x = float(min(width - 1.0, max(0.0, face.cx)))
        pivot_y = float(min(height - 1.0, face.y + face.h * 1.15))
    else:
        pivot_x = fg_cx
        pivot_y = float(min(height * 0.84, fg_cy + 0.24 * height))

    t_tilt = np.clip(
        (pivot_y - base_y + 0.22 * height) / max(1.0, 0.52 * height),
        0.0,
        1.0,
    ).astype(np.float32)
    t_tilt = t_tilt * t_tilt * (np.float32(3.0) - np.float32(2.0) * t_tilt)
    upper_tilt_mask = (
        (np.float32(0.18) + np.float32(0.82) * t_tilt)
        * (np.float32(0.25) + np.float32(0.75) * fg_mask)
    ).astype(np.float32, copy=False)

    # 3. 胸腹呼吸软权重（锚定在前景重心下方，横向舒展严格围绕 fg_cx 对称展开）
    breath_cy = min(height * 0.88, fg_cy + 0.24 * height)
    breathing_mask = (
        np.exp(
            -(
                ((base_x - fg_cx) / max(1.0, 0.34 * width)) ** 2
                + ((base_y - breath_cy) / max(1.0, 0.28 * height)) ** 2
            )
        )
        * (np.float32(0.35) + np.float32(0.65) * fg_mask)
    ).astype(np.float32, copy=False)
    breath_nx = (base_x - np.float32(fg_cx)) / np.float32(max(1.0, half_w))
    breathing_x_mask = (breathing_mask * breath_nx).astype(np.float32, copy=False)

    # 4. 头部/点头权重
    if face is not None:
        head_cx = face.cx
        head_cy = face.cy
        head_rx = max(width * 0.22, face.w * 1.15)
        head_ry = max(height * 0.22, face.h * 1.15)
    else:
        head_cx = fg_cx
        head_cy = max(height * 0.16, fg_cy - 0.16 * height)
        head_rx = max(1.0, 0.30 * width)
        head_ry = max(1.0, 0.32 * height)
    head_mask = (
        np.exp(-(((base_x - head_cx) / head_rx) ** 2 + ((base_y - head_cy) / head_ry) ** 2))
        * (np.float32(0.30) + np.float32(0.70) * fg_mask)
    ).astype(np.float32, copy=False)

    # 5. 双频行波发丝/衣摆流动权重（保护核心五官，突出两侧长发/发梢/衣领飘带）
    vert_flow = np.float32(0.45) + np.float32(0.55) * np.clip(
        (ny + np.float32(0.85)) / np.float32(1.85), 0.0, 1.0
    )
    lat_flow = np.float32(0.55) + np.float32(0.45) * np.clip(
        np.abs(base_x - np.float32(fg_cx)) / np.float32(max(1.0, 0.42 * width)),
        0.0,
        1.0,
    )
    margin_x = max(1.0, 0.05 * width)
    margin_y = max(1.0, 0.05 * height)
    edge_x = np.clip(
        np.minimum(base_x, np.float32(width - 1) - base_x) / np.float32(margin_x),
        0.0,
        1.0,
    )
    edge_y = np.clip(
        np.minimum(base_y, np.float32(height - 1) - base_y) / np.float32(margin_y),
        0.0,
        1.0,
    )
    edge_fade = np.float32(0.25) + np.float32(0.75) * np.minimum(edge_x, edge_y)

    if face is not None:
        prot_cx, prot_cy = face.cx, face.cy
        prot_rx = max(1.0, face.w * 0.58)
        prot_ry = max(1.0, face.h * 0.62)
        min_prot = np.float32(0.15)
    else:
        prot_cx = fg_cx
        prot_cy = max(height * 0.16, fg_cy - 0.12 * height)
        prot_rx = max(1.0, width * 0.17)
        prot_ry = max(1.0, height * 0.20)
        min_prot = np.float32(0.20)
    fp_r2 = ((base_x - np.float32(prot_cx)) / np.float32(prot_rx)) ** 2 + (
        (base_y - np.float32(prot_cy)) / np.float32(prot_ry)
    ) ** 2
    face_protect = np.float32(1.0) - (np.float32(1.0) - min_prot) * np.exp(
        -fp_r2 * np.float32(1.15)
    )

    hair_flow_mask = (
        np.sqrt(np.clip(fg_mask, 0.0, 1.0))
        * (np.float32(0.45) + np.float32(0.55) * detail_soft)
        * vert_flow
        * lat_flow
        * edge_fade
        * face_protect
        * np.float32(2.05)
    )
    np.clip(hair_flow_mask, 0.0, 1.0, out=hair_flow_mask)
    hair_flow_mask = hair_flow_mask.astype(np.float32, copy=False)

    # 预计算双频行波空间相位（零逐帧全图 np.sin / np.cos）
    phase1 = (np.float32(-2.8) * ny + np.float32(0.85) * nx).astype(np.float32, copy=False)
    phase2 = (np.float32(-5.2) * ny - np.float32(1.25) * nx).astype(np.float32, copy=False)
    cos_wp1 = np.cos(phase1).astype(np.float32, copy=False)
    sin_wp1 = np.sin(phase1).astype(np.float32, copy=False)
    cos_wp2 = np.cos(phase2).astype(np.float32, copy=False)
    sin_wp2 = np.sin(phase2).astype(np.float32, copy=False)

    # 6. 前后景反相 2.5D 视差因子（无论 enable_matting 开关均生效）
    if options.enable_matting:
        parallax_mask = (np.float32(1.32) * fg_mask - np.float32(0.32)).astype(
            np.float32, copy=False
        )
    else:
        parallax_mask = (np.float32(1.30) * fg_mask - np.float32(0.30)).astype(
            np.float32, copy=False
        )

    # 7. 可选柔和氛围光效（主体上中呼吸提亮 + 18 颗自适应配色粒子）
    atmo_glow_mask: np.ndarray | None = None
    particles: tuple[_Particle, ...] = ()
    if options.enable_atmosphere:
        glow_cy = max(height * 0.12, fg_cy - 0.14 * height)
        g_r2 = ((base_x - np.float32(fg_cx)) / np.float32(max(1.0, 0.44 * width))) ** 2 + (
            (base_y - np.float32(glow_cy)) / np.float32(max(1.0, 0.46 * height))
        ) ** 2
        glow_field = np.exp(-g_r2 * np.float32(1.1))
        # 主体上中部最高 +1.0，四周角落柔和呼应 -0.32
        atmo_glow_mask = (glow_field * np.float32(1.32) - np.float32(0.32)).astype(
            np.float32, copy=False
        )
        tint_rgb = _extract_particle_tint(image_rgb, fg_mask)
        particles = _build_particles(
            width,
            height,
            motion,
            tint_rgb,
            avoid_cx=prot_cx,
            avoid_cy=prot_cy,
            avoid_rx=max(width * 0.15, prot_rx * 1.15),
            avoid_ry=max(height * 0.18, prot_ry * 1.15),
        )

    return _RenderState(
        image_rgb=image_rgb,
        width=width,
        height=height,
        total_frames=options.total_frames,
        motion=motion,
        enable_matting=options.enable_matting,
        motion_strength=options.motion_strength,
        enable_atmosphere=options.enable_atmosphere,
        fg_cx=fg_cx,
        fg_cy=fg_cy,
        zoom_cx=zoom_cx,
        zoom_cy=zoom_cy,
        pivot_x=pivot_x,
        pivot_y=pivot_y,
        base_x=base_x,
        base_y=base_y,
        nx=nx,
        ny=ny,
        breathing_mask=breathing_mask,
        breathing_x_mask=breathing_x_mask,
        hair_flow_mask=hair_flow_mask,
        parallax_mask=parallax_mask,
        head_mask=head_mask,
        upper_tilt_mask=upper_tilt_mask,
        cos_wp1=cos_wp1,
        sin_wp1=sin_wp1,
        cos_wp2=cos_wp2,
        sin_wp2=sin_wp2,
        atmo_glow_mask=atmo_glow_mask,
        particles=particles,
        face=face,
        map_x=np.empty((height, width), dtype=np.float32),
        map_y=np.empty((height, width), dtype=np.float32),
        tmp_buf=np.empty((height, width), dtype=np.float32),
        tmp_buf2=np.empty((height, width), dtype=np.float32),
        tmp_buf3=np.empty((height, width), dtype=np.float32),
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
    """仅在检出正脸下部/面颊区域时施加清晰柔和的微笑嘴角上扬变形。"""
    if smile_amount <= 1e-4 or state.face is None:
        return

    fx, fy, fw, fh = state.face.x, state.face.y, state.face.w, state.face.h
    cx = fx + fw * 0.5
    cy = fy + fh * 0.72
    rx = fw * 0.42
    ry = fh * 0.24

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
    # 补偿 (1-r^2)^2 * gx^2 的 4/27 峰值衰减，恢复清晰自然的嘴角上扬曲线
    corner_weight = np.clip(weight * (gx * gx) * np.float32(6.75), 0.0, 1.0)
    corner_lift = np.float32(smile_amount * max(2.2, ry * 0.24))
    state.map_y[y0:y1, x0:x1] += corner_weight * corner_lift
    # 微幅横向舒展
    state.map_x[y0:y1, x0:x1] -= weight * gx * np.float32(smile_amount * max(0.8, rx * 0.05))


def _apply_atmosphere(state: _RenderState, angle: float, breath_glow: float) -> None:
    """在 `state.frame_buf` 原地叠加柔和光影呼吸与闭合循环微光粒子。"""
    # 1. 主体光影呼吸（峰值 +4.2% 提亮随吸气同步，角落轻呼应微暗）
    if state.atmo_glow_mask is not None and breath_glow > 1e-5:
        np.multiply(
            state.atmo_glow_mask,
            np.float32(0.042 * breath_glow),
            out=state.tmp_buf,
        )
        np.add(state.tmp_buf, np.float32(1.0), out=state.tmp_buf)
        for ch in range(3):
            channel = state.frame_buf[:, :, ch]
            np.multiply(channel, state.tmp_buf, out=state.tmp_buf2)
            np.clip(state.tmp_buf2, 0.0, 255.0, out=state.tmp_buf2)
            np.copyto(channel, state.tmp_buf2, casting="unsafe")

    # 2. 局部 ROI 高斯微光粒子 Screen 混合（零全图拷贝）
    h, w = state.height, state.width
    for p in state.particles:
        tw_sin = math.sin(p.tw_freq * angle + p.tw_phase)
        alpha = p.base_alpha * (0.20 + 0.80 * (tw_sin * tw_sin))
        if alpha <= 0.015:
            continue

        px = p.x0 + p.amp_x * math.sin(p.freq_x * angle + p.phi_x)
        py = p.y0 + p.amp_y * math.cos(p.freq_y * angle + p.phi_y)
        pad = p.radius * 2.6
        x0 = max(0, int(math.floor(px - pad)))
        x1 = min(w, int(math.ceil(px + pad)))
        y0 = max(0, int(math.floor(py - pad)))
        y1 = min(h, int(math.ceil(py + pad)))
        if x1 <= x0 or y1 <= y0:
            continue

        xs = np.arange(x0, x1, dtype=np.float32) - np.float32(px)
        ys = np.arange(y0, y1, dtype=np.float32) - np.float32(py)
        inv_2sigma2 = np.float32(1.0 / max(1e-3, 2.0 * p.radius * p.radius))
        gauss = np.exp(-((xs[None, :] ** 2) + (ys[:, None] ** 2)) * inv_2sigma2)
        patch_alpha = (gauss * np.float32(alpha))[:, :, None]

        roi = state.frame_buf[y0:y1, x0:x1]
        dst = roi.astype(np.float32) * np.float32(1.0 / 255.0)
        # Screen 混合：dst + alpha * (1 - dst) * color
        screened = dst + patch_alpha * (np.float32(1.0) - dst) * p.color_rgb[None, None, :]
        np.clip(screened * np.float32(255.0), 0.0, 255.0, out=screened)
        np.copyto(roi, screened, casting="unsafe")


def _render_frame(state: _RenderState, frame_idx: int) -> bytes:
    """复用预分配缓冲生成单帧 RGB24 字节串（在工作线程中执行）。"""
    phase = (frame_idx % state.total_frames) / float(state.total_frames)
    angle = 2.0 * math.pi * phase
    scale_ref = float(max(state.width, state.height))
    strength = state.motion_strength

    sin1 = math.sin(angle)
    cos1 = math.cos(angle)
    sin2 = math.sin(2.0 * angle)
    cos2 = math.cos(2.0 * angle)
    motion = state.motion

    # 5 种预设参数配置（全部基于整数倍谐波 / 周期凸起，100% 首尾无缝循环）
    breath_amp = 0.0135
    breath_wave = sin1
    zoom_amp = 0.014
    roll_deg = 1.35
    roll_wave = math.sin(angle - 0.35)
    sway_amp = 0.0115
    sway_offset = 0.55
    parallax_x_amp = 0.0115
    parallax_y_amp = 0.0055
    nod_px_norm = 0.0
    buoyancy_norm = 0.0

    if motion == MotionPreset.BLINK:
        blink_pulse = _smooth_bump(phase, center=0.45, half_width=0.13)
        breath_amp = 0.0115
        zoom_amp = 0.011
        roll_deg = 1.05
        sway_amp = 0.0095
        parallax_x_amp = 0.0085
        parallax_y_amp = 0.0045
        nod_px_norm = 0.0075 * blink_pulse
    elif motion == MotionPreset.SMILE:
        breath_amp = 0.0155
        breath_wave = 0.78 * sin1 + 0.28 * sin2
        zoom_amp = 0.018
        roll_deg = 1.75
        sway_amp = 0.0125
        parallax_x_amp = 0.0105
        parallax_y_amp = 0.0065
        buoyancy_norm = 0.0065 * (0.5 - 0.5 * cos2)
    elif motion == MotionPreset.NOD:
        breath_amp = 0.0115
        zoom_amp = 0.012
        roll_deg = 0.95
        sway_amp = 0.0135
        sway_offset = -0.50
        parallax_x_amp = 0.0085
        parallax_y_amp = 0.0075
        # 两次优雅柔和的点头节拍（首尾处平滑归零）
        nod_wave = 0.85 * _smooth_bump(phase, 0.28, 0.16) + 1.0 * _smooth_bump(phase, 0.66, 0.18)
        nod_px_norm = 0.022 * nod_wave
    elif motion == MotionPreset.WINK:
        breath_amp = 0.0125
        zoom_amp = 0.020
        roll_deg = 2.25
        roll_wave = 0.35 * sin1 + 0.85 * _smooth_bump(phase, center=0.48, half_width=0.22)
        sway_amp = 0.0135
        parallax_x_amp = 0.0135
        parallax_y_amp = 0.0060

    # 1. 安全 Overscan + 呼吸推拉缩放（彻底消除 BORDER_REFLECT_101 边缘镜像穿帮）
    base_overscan = 1.0 + 0.026 * strength
    zoom = base_overscan + zoom_amp * strength * (0.5 - 0.5 * cos1)
    inv_zoom = np.float32(1.0 / zoom)
    zx = np.float32(state.zoom_cx)
    zy = np.float32(state.zoom_cy)
    np.subtract(state.base_x, zx, out=state.map_x)
    np.multiply(state.map_x, inv_zoom, out=state.map_x)
    np.add(state.map_x, zx, out=state.map_x)
    np.subtract(state.base_y, zy, out=state.map_y)
    np.multiply(state.map_y, inv_zoom, out=state.map_y)
    np.add(state.map_y, zy, out=state.map_y)

    # 2. 各向同性像素空间头身微倾摆（二阶泰勒精确旋转，支持非正方形画幅零切变）
    effective_roll_scale = min(1.55, strength)
    roll_rad = math.radians(roll_deg * effective_roll_scale) * roll_wave
    if abs(roll_rad) > 1e-6:
        px = np.float32(state.pivot_x)
        py = np.float32(state.pivot_y)
        np.subtract(state.map_x, px, out=state.tmp_buf)  # dx
        np.subtract(state.map_y, py, out=state.tmp_buf2)  # dy
        np.multiply(state.upper_tilt_mask, np.float32(roll_rad), out=state.tmp_buf3)  # a
        # map_x = px + (1 - 0.5*a^2)*dx - a*dy
        np.multiply(state.tmp_buf3, state.tmp_buf2, out=state.map_y)
        np.subtract(state.map_x, state.map_y, out=state.map_x)
        # map_y = py + (1 - 0.5*a^2)*dy + a*dx
        np.multiply(state.tmp_buf3, state.tmp_buf, out=state.map_y)
        np.add(state.tmp_buf2, state.map_y, out=state.map_y)
        np.add(state.map_y, py, out=state.map_y)
        # 二阶修正 -0.5 * a^2
        np.multiply(state.tmp_buf3, state.tmp_buf3, out=state.tmp_buf3)
        np.multiply(state.tmp_buf3, np.float32(-0.5), out=state.tmp_buf3)
        np.multiply(state.tmp_buf3, state.tmp_buf, out=state.tmp_buf)
        np.add(state.map_x, state.tmp_buf, out=state.map_x)
        np.multiply(state.tmp_buf3, state.tmp_buf2, out=state.tmp_buf2)
        np.add(state.map_y, state.tmp_buf2, out=state.map_y)

    # 3. 胸腹呼吸起伏（竖向起伏 + 围绕人物重心对称的柔和横向舒展）
    breath_px = np.float32(breath_wave * breath_amp * strength * scale_ref)
    np.multiply(state.breathing_mask, breath_px, out=state.tmp_buf)
    np.add(state.map_y, state.tmp_buf, out=state.map_y)

    np.multiply(
        state.breathing_x_mask,
        np.float32(-breath_wave * breath_amp * 0.42 * strength * scale_ref),
        out=state.tmp_buf,
    )
    np.add(state.map_x, state.tmp_buf, out=state.map_x)

    # 4. 双频行波发丝/衣摆飘拂（横向主波 + 0.26 比例正交纵向微弧）
    sin_w1 = np.float32(math.sin(angle + sway_offset))
    cos_w1 = np.float32(math.cos(angle + sway_offset))
    sin_w2 = np.float32(math.sin(2.0 * angle + sway_offset))
    cos_w2 = np.float32(math.cos(2.0 * angle + sway_offset))
    sway_px = np.float32(sway_amp * strength * scale_ref)

    # w1 = sin(phase1 + angle + offset)
    np.multiply(state.sin_wp1, cos_w1, out=state.tmp_buf)
    np.multiply(state.cos_wp1, sin_w1, out=state.tmp_buf3)
    np.add(state.tmp_buf, state.tmp_buf3, out=state.tmp_buf)
    np.multiply(state.tmp_buf, np.float32(0.76), out=state.tmp_buf)

    # w2 = sin(phase2 + 2*angle + offset)
    np.multiply(state.sin_wp2, cos_w2, out=state.tmp_buf2)
    np.multiply(state.cos_wp2, sin_w2, out=state.tmp_buf3)
    np.add(state.tmp_buf2, state.tmp_buf3, out=state.tmp_buf2)
    np.multiply(state.tmp_buf2, np.float32(0.24), out=state.tmp_buf2)

    np.add(state.tmp_buf, state.tmp_buf2, out=state.tmp_buf)
    np.multiply(state.tmp_buf, state.hair_flow_mask, out=state.tmp_buf)
    np.multiply(state.tmp_buf, sway_px, out=state.tmp_buf)
    np.add(state.map_x, state.tmp_buf, out=state.map_x)

    # 正交纵向微弧：cos(phase + angle)
    np.multiply(state.cos_wp1, cos_w1, out=state.tmp_buf)
    np.multiply(state.sin_wp1, sin_w1, out=state.tmp_buf3)
    np.subtract(state.tmp_buf, state.tmp_buf3, out=state.tmp_buf)
    np.multiply(state.tmp_buf, np.float32(0.76), out=state.tmp_buf)

    np.multiply(state.cos_wp2, cos_w2, out=state.tmp_buf2)
    np.multiply(state.sin_wp2, sin_w2, out=state.tmp_buf3)
    np.subtract(state.tmp_buf2, state.tmp_buf3, out=state.tmp_buf2)
    np.multiply(state.tmp_buf2, np.float32(0.24), out=state.tmp_buf2)

    np.add(state.tmp_buf, state.tmp_buf2, out=state.tmp_buf)
    np.multiply(state.tmp_buf, state.hair_flow_mask, out=state.tmp_buf)
    np.multiply(state.tmp_buf, np.float32(sway_px * 0.26), out=state.tmp_buf)
    np.add(state.map_y, state.tmp_buf, out=state.map_y)

    # 5. 前后景反相 2.5D 视差（主体与背景反向微移）
    px_shift = np.float32(sin1 * parallax_x_amp * strength * scale_ref)
    py_shift = np.float32((cos1 - 1.0) * 0.5 * parallax_y_amp * strength * scale_ref)
    np.multiply(state.parallax_mask, px_shift, out=state.tmp_buf)
    np.add(state.map_x, state.tmp_buf, out=state.map_x)
    np.multiply(state.parallax_mask, py_shift, out=state.tmp_buf)
    np.add(state.map_y, state.tmp_buf, out=state.map_y)

    # 6. 头部点头 / 眨眼轻颔首 / 微笑愉悦上浮脉动
    # 逆向映射：map_y -= delta 表示图像内容向下点头，+= 表示向上浮起
    head_dy_norm = buoyancy_norm - nod_px_norm
    if abs(head_dy_norm) > 1e-6:
        head_px = np.float32(head_dy_norm * strength * scale_ref)
        np.multiply(state.head_mask, head_px, out=state.tmp_buf)
        np.add(state.map_y, state.tmp_buf, out=state.map_y)

    # 7. 微笑局部上扬（仅在检出正脸时执行）
    if motion == MotionPreset.SMILE:
        smile_pulse = 0.5 * (1.0 - cos1)
        _apply_smile_lift(state, smile_pulse)

    # 8. 正脸护栏下的自然眨眼 / 眨单眼
    if state.face is not None and state.face.eyes:
        if motion == MotionPreset.IDLE:
            closure = 0.78 * _smooth_bump(phase, center=0.55, half_width=0.11)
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

    # 9. 越界钳位并执行双线性重映射至预分配缓冲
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

    # 10. 可选自适应氛围光效（光影呼吸 + 闭合循环微光粒子）
    if state.enable_atmosphere:
        breath_glow = 0.5 * (1.0 - cos1)
        _apply_atmosphere(state, angle, breath_glow)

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
