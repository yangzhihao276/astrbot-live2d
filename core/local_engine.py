"""4C4G 纯本地 CPU 2.5D Live2D 风格渲染引擎（v3.5.1 双模生产版）。

架构说明：
- 模式 A（Anime v3.5.1 完整管线）：当 `detect_anime_face_and_eyes` 命中二次元人脸时启用：
  - 解剖学歪头坐标系 + 3 级分区（`face_core_mask`、发色自匹配 `hair_zone`、头身锚定 `depth_mask`）；
  - 双遍校准眼部 Rig + 真实原画上睫毛提取 + `Z=+10` 前刘海保护层（仅针对未遮挡清晰眼）；
  - 源图空间 ROI 局部非对称眨眼（在 `cv2.remap` 之前合成，零漂移零接缝）；
  - 5 种克制零畸变动作预设（`idle`、`blink`、`smile`、`nod`、`wink`）；
  - 预计算 `1/4` 分辨率 Bloom 呼吸、前景高光 4 芒星芒错相微闪、12 颗单向无缝循环微尘与 3 颗 bokeh。
- 模式 B（离线优雅降级管线）：无 ONNX 模型或未检出二次元人脸时无缝退回严格刚体保脸 2.5D 管线：
  - `face_core_mask` 内严格零非刚体形变（纯 2D 相似变换，零错切、零撕裂）；
  - Haar 正脸级联内存 `cv2.FileStorage` 定位兜底 + 保守上中大保护椭圆。
- 安全与性能红线：
  - 零 `astrbot`、`torch`、`onnxruntime` 依赖；
  - `asyncio.Semaphore(1)` 串行门控 + `asyncio.to_thread` 流式输出，720×720×72 峰值内存 << 350MB。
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

from .anime_detector import (
    AnimeBox,
    AnimeDetectionResult,
    detect_anime_face_and_eyes,
)
from .media_utils import MediaProcessor
from .models import MotionPreset, OutputFormat

__all__ = [
    "Local25DEngine",
    "LocalRenderOptions",
]

_MIN_MOTION_STRENGTH = 0.4
_MAX_MOTION_STRENGTH = 2.0
_DUST_COUNT = 12
_BOKEH_COUNT = 3
_MAX_STARBURSTS = 5
_REF_TOTAL_FRAMES = 72
_WINK_SEQ: tuple[float, ...] = (0.38, 0.86, 1.0, 1.0, 0.95, 0.66, 0.26, 0.04, 0.0)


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
    models_dir: Path | str | None = None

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
        if self.models_dir is not None and not isinstance(self.models_dir, str | Path):
            raise ValueError("models_dir must be a str, Path, or None.")

    @property
    def total_frames(self) -> int:
        """本次渲染总帧数（至少 2 帧以形成循环）。"""
        return max(2, round(self.fps * self.duration_sec))


@dataclass(slots=True)
class _FaceBox:
    """Haar 正脸兜底矩形框。"""

    x: int
    y: int
    w: int
    h: int

    @property
    def cx(self) -> float:
        return self.x + self.w * 0.5

    @property
    def cy(self) -> float:
        return self.y + self.h * 0.5


@dataclass(slots=True)
class _DustMote:
    """单向斜飘、严格周期无缝闭合的微尘或柔和 bokeh 参数。"""

    x_base: float
    y_base: float
    drift_x: float
    drift_y: float
    phase_off: float
    radius: float
    base_alpha: float
    tw_freq: int
    tw_phase: float
    color_rgb: np.ndarray  # float32 (3,) in 0..1
    is_bokeh: bool = False


@dataclass(slots=True)
class _Starburst:
    """前景高光 4 芒细锐星芒参数。"""

    cx: float
    cy: float
    arm_len: float
    base_alpha: float
    freq: int
    phase: float
    color_rgb: np.ndarray  # float32 (3,) in 0..1


@dataclass(slots=True)
class _EyeRig:
    """v3.5.1 双遍校准单眼 Rig（预提取真实原画睫毛与 `Z=+10` 前刘海遮挡层）。"""

    box: AnimeBox
    is_right: bool
    x0: int
    y0: int
    x1: int
    y1: int
    rx: float
    ry: float
    n_down: tuple[float, float]
    un: np.ndarray  # float32 (ph, pw)
    vn: np.ndarray  # float32 (ph, pw)
    patch_feather: np.ndarray  # float32 (ph, pw)
    orig_patch_f: np.ndarray  # float32 (ph, pw, 3) in 0..255
    bangs_fg_mask: np.ndarray  # float32 (ph, pw) in 0..1
    lash_line_open: np.ndarray  # float32 (pw_bin,) sampled across un in [-1.4, 1.4]
    lash_line_un_grid: np.ndarray  # float32 (ph, pw) evaluated v_lash_open(un)
    orig_lash_premul_rgb: np.ndarray  # float32 (ph, pw, 3) in 0..255
    orig_lash_alpha: np.ndarray  # float32 (ph, pw) in 0..1
    lash_rgb: np.ndarray  # float32 (3,) in 0..255
    lid_rgb: np.ndarray  # float32 (3,) in 0..255
    lower_rgb: np.ndarray  # float32 (3,) in 0..255


@dataclass(slots=True)
class _SmileRig:
    """局部克制自然微笑嘴角微扬参数（沿人脸局部轴）。"""

    x0: int
    y0: int
    x1: int
    y1: int
    base_patch_u8: np.ndarray
    map_x_base: np.ndarray  # float32 (ph, pw)
    map_y_base: np.ndarray  # float32 (ph, pw)
    lift_dx: np.ndarray  # float32 (ph, pw)
    lift_dy: np.ndarray  # float32 (ph, pw)


@dataclass(slots=True)
class _RenderState:
    """单次渲染复用的预计算掩码、眼部 Rig 与预分配缓冲。"""

    image_rgb: np.ndarray
    width: int
    height: int
    total_frames: int
    motion: MotionPreset
    motion_strength: float
    enable_atmosphere: bool
    anime_mode: bool
    # 模式 B（严格刚体保脸）及通用参数
    zoom_cx: float
    zoom_cy: float
    pivot_x: float
    pivot_y: float
    chin_y: float
    face: _FaceBox | None
    face_core_mask: np.ndarray
    nonrigid_mask: np.ndarray
    rigid_weight: np.ndarray
    chest_weight: np.ndarray
    hair_weight: np.ndarray
    hair_wave_y: np.ndarray
    base_x: np.ndarray
    base_y: np.ndarray
    # 模式 A（Anime v3.5.1）扩展字段
    anime_det: AnimeDetectionResult | None
    u_right: tuple[float, float]
    n_down: tuple[float, float]
    hair_zone: np.ndarray | None
    depth_mask: np.ndarray | None
    head_rot_w: np.ndarray | None
    top_fade: np.ndarray | None
    edge_fade: np.ndarray | None
    eye_rigs: tuple[_EyeRig, ...]
    smile_rig: _SmileRig | None
    work_src_rgb: np.ndarray | None
    # 氛围层（双模共用原生星芒/Bloom/单向微尘）
    bloom_q_norm: np.ndarray | None
    atmo_tint: np.ndarray
    starbursts: tuple[_Starburst, ...]
    dust_motes: tuple[_DustMote, ...]
    # 预分配复用帧缓冲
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


def _smoothstep_scalar(edge0: float, edge1: float, x: float) -> float:
    if edge1 == edge0:
        return 1.0 if x >= edge1 else 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def _smoothstep_arr(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    denom = edge1 - edge0
    if abs(denom) < 1e-6:
        return (x >= edge1).astype(np.float32)
    t = np.clip((x - np.float32(edge0)) / np.float32(denom), 0.0, 1.0)
    return (t * t * (np.float32(3.0) - np.float32(2.0) * t)).astype(np.float32)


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


def _get_cascade_path(filename: str) -> Path | None:
    cv_data = getattr(cv2, "data", None)
    haarcascades = getattr(cv_data, "haarcascades", None)
    if not haarcascades:
        return None
    candidate = Path(haarcascades) / filename
    return candidate if candidate.is_file() else None


def _load_cascade(filename: str) -> cv2.CascadeClassifier | None:
    """Unicode 路径安全地内存加载 OpenCV Haar 级联 XML（规避 Windows 中文路径读取失败）。"""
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
) -> _FaceBox | None:
    """对 Haar 候选框施加严格尺寸/比例/居中护栏，过滤噪声误检。"""
    if len(candidates) == 0:
        return None

    inv_scale = 1.0 / scale
    best_face: _FaceBox | None = None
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
            best_face = _FaceBox(x=fx, y=fy, w=fw, h=fh)
    return best_face


def _detect_frontal_face(image_rgb: np.ndarray) -> _FaceBox | None:
    """高置信度正脸定位（仅用于模式 B 硬保护椭圆；未命中时退回保守上中保护椭圆）。"""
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
            return best_face
    return None


def _build_rigid_face_protection(
    width: int,
    height: int,
    face: _FaceBox | None,
) -> tuple[np.ndarray, np.ndarray, float, float, float, float, float]:
    """构建模式 B 人脸硬刚体保护核心与安全外围非刚体权重。"""
    if face is not None:
        prot_cx = face.cx
        prot_cy = face.cy
        prot_rx = max(4.0, face.w * 0.5 * 1.35)
        prot_ry = max(4.0, face.h * 0.5 * 1.35)
        chin_y = float(min(height - 1.0, face.y + face.h))
    else:
        prot_cx = width * 0.50
        prot_cy = height * 0.36
        prot_rx = max(4.0, width * 0.28)
        prot_ry = max(4.0, height * 0.26)
        chin_y = float(min(height - 1.0, prot_cy + prot_ry * 0.85))

    core_u8 = np.zeros((height, width), dtype=np.uint8)
    cv2.ellipse(
        core_u8,
        (int(round(prot_cx)), int(round(prot_cy))),
        (max(1, int(round(prot_rx))), max(1, int(round(prot_ry)))),
        0.0,
        0.0,
        360.0,
        255,
        -1,
    )
    face_core_mask = (core_u8 > 127).astype(np.float32)

    feather_k = max(15, int(round(min(width, height) * 0.14)) | 1)
    feathered = cv2.GaussianBlur(face_core_mask, (feather_k, feather_k), sigmaX=0.0)
    feathered = np.maximum(feathered, face_core_mask)
    nonrigid_mask = np.clip(1.0 - feathered, 0.0, 1.0).astype(np.float32)
    nonrigid_mask[face_core_mask > 0.5] = 0.0
    return face_core_mask, nonrigid_mask, prot_cx, prot_cy, prot_rx, prot_ry, chin_y


# ---------------------------------------------------------------------------
# 氛围层：1/4 分辨率 Bloom 呼吸、前景 4 芒星芒与单向无缝循环微尘
# ---------------------------------------------------------------------------
def _extract_particle_tint(image_rgb: np.ndarray) -> np.ndarray:
    """从图像最亮 8% 像素提取柔和主高光色并与白色混合。"""
    pixels_f = image_rgb.reshape(-1, 3).astype(np.float32)
    if pixels_f.shape[0] == 0:
        return np.array([1.0, 1.0, 1.0], dtype=np.float32)
    if pixels_f.shape[0] > 4096:
        step = max(1, pixels_f.shape[0] // 4096)
        pixels_f = pixels_f[::step]
    lum = 0.299 * pixels_f[:, 0] + 0.587 * pixels_f[:, 1] + 0.114 * pixels_f[:, 2]
    threshold = float(np.percentile(lum, 92))
    bright = pixels_f[lum >= threshold]
    highlight = (
        np.array([255.0, 255.0, 255.0], dtype=np.float32)
        if bright.shape[0] == 0
        else np.median(bright, axis=0)
    )
    blended = np.clip(0.62 * 255.0 + 0.38 * highlight, 0.0, 255.0) / 255.0
    return blended.astype(np.float32)


def _build_atmosphere_assets(
    image_rgb: np.ndarray,
    motion: MotionPreset,
    avoid_cx: float,
    avoid_cy: float,
    avoid_rx: float,
    avoid_ry: float,
    eye_boxes: tuple[AnimeBox, ...] = (),
) -> tuple[np.ndarray, np.ndarray, tuple[_Starburst, ...], tuple[_DustMote, ...]]:
    """构建预计算 1/4 分辨率 Bloom、前景高光 4 芒星芒与单向无缝循环微尘。"""
    h, w = image_rgb.shape[:2]
    tint_rgb = _extract_particle_tint(image_rgb)
    atmo_tint = (
        np.array([1.05, 1.01, 0.95], dtype=np.float32)
        if motion == MotionPreset.SMILE
        else np.array([1.0, 1.0, 1.0], dtype=np.float32)
    )

    # 1. 1/4 分辨率柔和 Bloom 呼吸场（内存仅 ~1/16，大幅低于全分辨率）
    qw = max(8, w // 4)
    qh = max(8, h // 4)
    small = cv2.resize(image_rgb, (qw, qh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    lum_q = 0.299 * small[:, :, 0] + 0.587 * small[:, :, 1] + 0.114 * small[:, :, 2]
    hi_q = np.clip((lum_q - 0.55) / 0.45, 0.0, 1.0)
    bloom_hi = cv2.GaussianBlur(hi_q, (0, 0), sigmaX=max(2.0, min(qw, qh) * 0.07))
    # 叠加柔和中心径向光晕，确保暗背景合成图也能稳定呼吸提亮
    ys_q, xs_q = np.mgrid[0:qh, 0:qw].astype(np.float32)
    cx_q = avoid_cx * (qw / max(1.0, float(w)))
    cy_q = avoid_cy * (qh / max(1.0, float(h)))
    r2_q = ((xs_q - cx_q) / max(1.0, 0.55 * qw)) ** 2 + (
        (ys_q - cy_q) / max(1.0, 0.58 * qh)
    ) ** 2
    radial_q = np.exp(-r2_q * 1.15).astype(np.float32)
    bloom_q_norm = np.clip(0.55 * radial_q + 0.70 * bloom_hi, 0.0, 1.0).astype(np.float32)

    digest = hashlib.blake2b(
        f"v351:{w}x{h}:{motion.value}".encode("ascii"),
        digest_size=8,
    ).digest()
    rng = random.Random(int.from_bytes(digest, "big"))
    scale = float(max(w, h)) / 720.0

    # 2. 前景 4–5 处高光核心 4 芒星芒（严格避开眼睛区域）
    lum_full = (
        0.299 * small[:, :, 0] + 0.587 * small[:, :, 1] + 0.114 * small[:, :, 2]
    ).copy()
    for eb in eye_boxes:
        ex0 = max(0, int(math.floor((eb.x1 - 0.25 * eb.w) * qw / w)))
        ex1 = min(qw, int(math.ceil((eb.x2 + 0.25 * eb.w) * qw / w)))
        ey0 = max(0, int(math.floor((eb.y1 - 0.25 * eb.h) * qh / h)))
        ey1 = min(qh, int(math.ceil((eb.y2 + 0.25 * eb.h) * qh / h)))
        lum_full[ey0:ey1, ex0:ex1] = 0.0

    starbursts: list[_Starburst] = []
    min_dist_sq = (max(8.0, min(qw, qh) * 0.14)) ** 2
    cand_map = lum_full.copy()
    hi_thresh = float(np.percentile(cand_map, 90))
    for i in range(_MAX_STARBURSTS):
        flat_idx = int(np.argmax(cand_map))
        peak_val = float(cand_map.flat[flat_idx])
        if peak_val < max(0.35, hi_thresh * 0.75):
            break
        py_q, px_q = divmod(flat_idx, qw)
        sx = (px_q + 0.5) * (w / float(qw))
        sy = (py_q + 0.5) * (h / float(qh))
        starbursts.append(
            _Starburst(
                cx=sx,
                cy=sy,
                arm_len=max(6.0, rng.uniform(10.0, 19.0) * scale),
                base_alpha=rng.uniform(0.32, 0.55),
                freq=1 + (i % 2),
                phase=rng.uniform(0.0, 2.0 * math.pi),
                color_rgb=np.clip(tint_rgb * rng.uniform(0.95, 1.08), 0.0, 1.0).astype(
                    np.float32
                ),
            )
        )
        # 抑制邻域避免星芒聚团
        d2 = (xs_q - px_q) ** 2 + (ys_q - py_q) ** 2
        cand_map[d2 < min_dist_sq] = 0.0

    # 3. 12 颗单向斜飘细微光尘 + 3 颗极淡虚化前景 bokeh（严格周期无缝闭合）
    motes: list[_DustMote] = []
    for _ in range(_DUST_COUNT):
        x_base = rng.uniform(0.04 * w, 0.96 * w)
        y_base = rng.uniform(0.06 * h, 0.94 * h)
        for _attempt in range(18):
            cx_cand = rng.uniform(0.04 * w, 0.96 * w)
            cy_cand = rng.uniform(0.06 * h, 0.94 * h)
            dx_n = (cx_cand - avoid_cx) / max(1.0, avoid_rx * 0.85)
            dy_n = (cy_cand - avoid_cy) / max(1.0, avoid_ry * 0.85)
            if dx_n * dx_n + dy_n * dy_n >= 1.0:
                x_base, y_base = cx_cand, cy_cand
                break
        motes.append(
            _DustMote(
                x_base=x_base,
                y_base=y_base,
                drift_x=rng.uniform(0.06, 0.14) * w,
                drift_y=-rng.uniform(0.10, 0.22) * h,
                phase_off=rng.random(),
                radius=max(1.4, rng.uniform(2.0, 4.4) * scale),
                base_alpha=rng.uniform(0.20, 0.38),
                tw_freq=rng.choice((1, 2)),
                tw_phase=rng.uniform(0.0, 2.0 * math.pi),
                color_rgb=np.clip(tint_rgb * rng.uniform(0.92, 1.08), 0.0, 1.0).astype(
                    np.float32
                ),
                is_bokeh=False,
            )
        )
    for _ in range(_BOKEH_COUNT):
        motes.append(
            _DustMote(
                x_base=rng.uniform(0.08 * w, 0.92 * w),
                y_base=rng.uniform(0.12 * h, 0.88 * h),
                drift_x=rng.uniform(0.04, 0.09) * w,
                drift_y=-rng.uniform(0.07, 0.14) * h,
                phase_off=rng.random(),
                radius=max(6.0, rng.uniform(11.0, 18.0) * scale),
                base_alpha=rng.uniform(0.06, 0.12),
                tw_freq=1,
                tw_phase=rng.uniform(0.0, 2.0 * math.pi),
                color_rgb=np.clip(tint_rgb * 1.02, 0.0, 1.0).astype(np.float32),
                is_bokeh=True,
            )
        )

    return bloom_q_norm, atmo_tint, tuple(starbursts), tuple(motes)


# ---------------------------------------------------------------------------
# 模式 A：Anime v3.5.1 解剖学分区、双遍眼部 Rig 与源图 ROI 眨眼
# ---------------------------------------------------------------------------
def _kmeans2_lab(samples: np.ndarray, iters: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """轻量确定性 2-中心 Lab k-means，返回两个聚类中心 (2, 3)。"""
    if samples.shape[0] < 4:
        mean = np.mean(samples, axis=0) if samples.shape[0] > 0 else np.zeros(3, dtype=np.float32)
        return mean.astype(np.float32), mean.astype(np.float32)
    lum = samples[:, 0]
    c0 = samples[int(np.argmin(lum))].copy()
    c1 = samples[int(np.argmax(lum))].copy()
    for _ in range(iters):
        d0 = np.sum((samples - c0) ** 2, axis=1)
        d1 = np.sum((samples - c1) ** 2, axis=1)
        m0 = d0 <= d1
        if np.any(m0):
            c0 = samples[m0].mean(axis=0)
        if np.any(~m0):
            c1 = samples[~m0].mean(axis=0)
    return c0.astype(np.float32), c1.astype(np.float32)


def _filter_border_connected_4(mask_u8: np.ndarray) -> np.ndarray:
    """严格 4-连通外围拓扑过滤：仅保留触达上/左/右边缘的连通域（排除眼内孤立反光）。"""
    num_labels, labels = cv2.connectedComponents(mask_u8, connectivity=4)
    if num_labels <= 1:
        return np.zeros_like(mask_u8)
    border_labels = np.unique(
        np.concatenate([labels[0, :], labels[:, 0], labels[:, -1]])
    )
    keep_lut = np.zeros(num_labels, dtype=np.uint8)
    for lbl in border_labels:
        if lbl > 0:
            keep_lut[lbl] = 255
    return keep_lut[labels]


def _remove_small_components(mask_u8: np.ndarray, min_area: int = 14) -> np.ndarray:
    """剔除面积小于 `min_area` 的孤立噪点。"""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    if num_labels <= 1:
        return np.zeros_like(mask_u8)
    keep_lut = np.zeros(num_labels, dtype=np.uint8)
    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] >= min_area:
            keep_lut[lbl] = 255
    return keep_lut[labels]


def _build_anime_regions(
    image_rgb: np.ndarray,
    det: AnimeDetectionResult,
    enable_matting: bool,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    float,
    float,
    tuple[float, float],
    tuple[float, float],
]:
    """构建 v3.5.1 解剖学 3 级分区与宽平滑头颈掩码。"""
    assert det.face is not None
    h, w = image_rgb.shape[:2]
    face = det.face
    fcx, fcy = face.cx, face.cy
    fw = max(16.0, face.w)
    fh = max(16.0, face.h)
    theta = det.theta_rad
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    u_right = (cos_t, sin_t)
    n_down = (-sin_t, cos_t)

    neck_x = float(max(0.0, min(w - 1.0, fcx + n_down[0] * 0.58 * fh)))
    neck_y = float(max(0.0, min(h - 1.0, fcy + n_down[1] * 0.58 * fh)))

    xs = np.arange(w, dtype=np.float32)
    ys = np.arange(h, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    dx = gx - np.float32(fcx)
    dy = gy - np.float32(fcy)
    fu = dx * np.float32(u_right[0]) + dy * np.float32(u_right[1])
    fv = dx * np.float32(n_down[0]) + dy * np.float32(n_down[1])

    # 1. 旋转 face_core_mask（0.44*fw × 0.46*fh 椭圆，完全免疫发丝波浪）
    fe_r2 = (fu / np.float32(max(4.0, 0.44 * fw))) ** 2 + (
        fv / np.float32(max(4.0, 0.46 * fh))
    ) ** 2
    face_core_raw = (fe_r2 <= 1.0).astype(np.float32)
    face_core_mask = np.clip(
        cv2.GaussianBlur(face_core_raw, (0, 0), sigmaX=max(2.0, min(fw, fh) * 0.04)),
        0.0,
        1.0,
    ).astype(np.float32)
    face_core_mask = np.maximum(face_core_mask, (fe_r2 <= 0.85).astype(np.float32))

    # 2. 发色自匹配 hair_zone（2-中心 Lab + Sobel + 头冠发饰保护）
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    crown_mask = (
        (np.abs(fu) <= 0.62 * fw)
        & (fv >= -0.78 * fh)
        & (fv <= -0.34 * fh)
    )
    side_mask = (
        (np.abs(fu) >= 0.46 * fw)
        & (np.abs(fu) <= 0.88 * fw)
        & (fv >= -0.20 * fh)
        & (fv <= 0.45 * fh)
    )
    hair_samples = lab[crown_mask | side_mask]
    if hair_samples.shape[0] > 512:
        step = max(1, hair_samples.shape[0] // 512)
        hair_samples = hair_samples[::step]
    c0, c1 = _kmeans2_lab(hair_samples)
    d_c0 = np.sqrt(np.sum((lab - c0[None, None, :]) ** 2, axis=2))
    d_c1 = np.sqrt(np.sum((lab - c1[None, None, :]) ** 2, axis=2))
    d_hair = np.minimum(d_c0, d_c1)
    color_sim = np.exp(-((d_hair / 34.0) ** 2)).astype(np.float32)

    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    sx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    sobel_mag = np.hypot(sx, sy)
    detail_w = np.clip(sobel_mag / 65.0, 0.25, 1.0).astype(np.float32)

    head_env = (
        (fu / np.float32(max(8.0, 1.25 * fw))) ** 2
        + ((fv - np.float32(0.18 * fh)) / np.float32(max(8.0, 1.45 * fh))) ** 2
    )
    env_w = _smoothstep_arr(1.55, 0.55, head_env)
    crown_protect = (
        np.float32(0.15) + np.float32(0.85) * _smoothstep_arr(-0.42 * fh, -0.12 * fh, fv)
    ).astype(np.float32)
    # 压暗躯干中央与暗夜空背景
    torso_suppress = np.ones((h, w), dtype=np.float32)
    torso_mask = (np.abs(fu) < 0.42 * fw) & (fv > 0.72 * fh)
    torso_suppress[torso_mask] = 0.28
    dark_sky = (lab[:, :, 0] < 48.0) & (head_env > 0.90)
    torso_suppress[dark_sky] *= 0.20

    hair_raw = color_sim * detail_w * env_w * crown_protect * torso_suppress
    hair_zone = cv2.GaussianBlur(hair_raw, (0, 0), sigmaX=13.0).astype(np.float32)
    hair_zone *= np.float32(1.0) - face_core_mask * np.float32(0.98)
    hair_zone = np.clip(hair_zone, 0.0, 1.0).astype(np.float32)

    # 3. 头身锚定 depth_mask（头部椭圆 + 颈下躯干锥 + hair_zone + 角落背景色差）
    corner_pad = max(6, min(w, h) // 16)
    bg_samples = np.concatenate(
        [
            lab[:corner_pad, :corner_pad].reshape(-1, 3),
            lab[:corner_pad, -corner_pad:].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_med = np.median(bg_samples, axis=0).astype(np.float32)
    bg_diff = np.sqrt(np.sum((lab - bg_med[None, None, :]) ** 2, axis=2))
    fg_color = _smoothstep_arr(14.0, 42.0, bg_diff)

    head_depth = _smoothstep_arr(
        1.15,
        0.35,
        (fu / np.float32(max(8.0, 0.78 * fw))) ** 2
        + ((fv + np.float32(0.06 * fh)) / np.float32(max(8.0, 0.88 * fh))) ** 2,
    )
    torso_half_w = np.maximum(
        np.float32(0.45 * fw),
        np.float32(0.45 * fw) + np.maximum(0.0, fv) * 0.42,
    )
    torso_depth = (
        _smoothstep_arr(0.32 * fh, 0.85 * fh, fv)
        * _smoothstep_arr(1.25, 0.65, np.abs(fu) / torso_half_w)
    )
    depth_raw = np.maximum.reduce(
        [head_depth, torso_depth * 0.85, hair_zone * 0.90, fg_color * 0.60]
    )

    if enable_matting:
        try:
            ds = min(1.0, 160.0 / max(w, h))
            sw, sh = max(24, int(w * ds)), max(24, int(h * ds))
            small_bgr = cv2.resize(
                cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR),
                (sw, sh),
                interpolation=cv2.INTER_AREA,
            )
            gc_mask = np.zeros((sh, sw), dtype=np.uint8)
            rect_x = max(1, int(sw * 0.08))
            rect_y = max(1, int(sh * 0.04))
            rect_w = max(4, min(sw - rect_x - 1, int(sw * 0.84)))
            rect_h = max(4, min(sh - rect_y - 1, int(sh * 0.94)))
            bgd_model = np.zeros((1, 65), np.float64)
            fgd_model = np.zeros((1, 65), np.float64)
            cv2.grabCut(
                small_bgr,
                gc_mask,
                (rect_x, rect_y, rect_w, rect_h),
                bgd_model,
                fgd_model,
                2,
                cv2.GC_INIT_WITH_RECT,
            )
            fg_gc = np.where((gc_mask == 1) | (gc_mask == 3), 1.0, 0.0).astype(np.float32)
            fg_gc_full = cv2.resize(fg_gc, (w, h), interpolation=cv2.INTER_LINEAR)
            # 温和融合，确保不会硬切脸或破坏平滑梯度
            depth_raw = np.clip(
                0.75 * depth_raw + 0.25 * np.maximum(head_depth, fg_gc_full), 0.0, 1.0
            )
        except cv2.error:
            pass

    depth_mask = cv2.GaussianBlur(
        depth_raw.astype(np.float32), (0, 0), sigmaX=16.0
    ).astype(np.float32)
    depth_mask = np.clip(depth_mask, 0.0, 1.0)

    # 4. 宽平滑 head_rot_w（sigma=24，全头+发饰刚性同步无切变）
    head_rot_raw = np.maximum(
        head_depth,
        _smoothstep_arr(1.25, 0.45, (fv - np.float32(0.05 * fh)) / np.float32(max(8.0, 0.95 * fh))),
    )
    head_rot_w = cv2.GaussianBlur(
        head_rot_raw.astype(np.float32), (0, 0), sigmaX=24.0
    ).astype(np.float32)
    head_rot_w = np.clip(head_rot_w, 0.0, 1.0)
    head_rot_w = np.maximum(head_rot_w, face_core_mask * 0.99)

    top_fade = (np.float32(0.18) + np.float32(0.82) * _smoothstep_arr(0.0, 0.30 * h, gy)).astype(
        np.float32
    )
    ey_buf = _smoothstep_arr(0.0, 0.18 * h, gy) * _smoothstep_arr(0.0, 0.18 * h, float(h - 1) - gy)
    ex_buf = _smoothstep_arr(0.0, 0.16 * w, gx) * _smoothstep_arr(0.0, 0.16 * w, float(w - 1) - gx)
    edge_fade = (ex_buf * ey_buf).astype(np.float32)

    return (
        face_core_mask,
        hair_zone,
        depth_mask,
        head_rot_w,
        top_fade,
        edge_fade,
        neck_x,
        neck_y,
        u_right,
        n_down,
    )


def _calibrate_eye_rig(
    image_rgb: np.ndarray,
    eye: AnimeBox,
    *,
    is_right: bool,
    u_right: tuple[float, float],
    n_down: tuple[float, float],
    hair_lab_centers: tuple[np.ndarray, np.ndarray],
    d_eye: float,
    eye_count: int,
    face_w: float,
    theta_rad: float,
) -> _EyeRig | None:
    """v3.5.1 双遍校准眼部 Rig：提取精准 `bangs_fg_mask` 与真实原画上睫毛图层。"""
    h, w = image_rgb.shape[:2]
    # 将眼框四角投影到 (u_right, n_down)，规避大歪头时轴对齐 bbox 失真
    hw, hh = 0.5 * eye.w, 0.5 * eye.h
    proj_u = np.array(
        [
            abs((-hw) * u_right[0] + (-hh) * u_right[1]),
            abs(hw * u_right[0] + (-hh) * u_right[1]),
            abs((-hw) * u_right[0] + hh * u_right[1]),
            abs(hw * u_right[0] + hh * u_right[1]),
        ],
        dtype=np.float32,
    )
    if eye_count >= 2:
        rx_min = max(12.0, 0.44 * eye.w)
        rx_max = max(rx_min, 0.32 * d_eye)
        rx = float(np.clip(0.26 * d_eye, rx_min, rx_max))
        est_h = min(eye.h, eye.w) if abs(math.degrees(theta_rad)) > 20.0 else eye.h
        ry = float(max(5.0, np.clip(0.52 * est_h, 0.48 * rx, 0.68 * rx)))
    else:
        rx_min = max(12.0, 0.44 * eye.w)
        rx_max = max(rx_min, 0.24 * face_w)
        rx = float(np.clip(0.96 * float(proj_u.max()), rx_min, rx_max))
        ry = float(max(5.0, max(0.42 * rx, np.clip(0.56 * eye.h, 8.0, 0.54 * rx))))
    pad_r = math.hypot(2.2 * rx, 2.8 * ry) + 8.0

    x0 = max(0, int(math.floor(eye.cx - pad_r)))
    y0 = max(0, int(math.floor(eye.cy - pad_r)))
    x1 = min(w, int(math.ceil(eye.cx + pad_r)))
    y1 = min(h, int(math.ceil(eye.cy + pad_r)))
    if x1 - x0 < 12 or y1 - y0 < 12:
        return None

    orig_patch_u8 = image_rgb[y0:y1, x0:x1]
    orig_patch_f = orig_patch_u8.astype(np.float32)
    ph, pw = orig_patch_u8.shape[:2]

    xs = np.arange(x0, x1, dtype=np.float32) - np.float32(eye.cx)
    ys = np.arange(y0, y1, dtype=np.float32) - np.float32(eye.cy)
    gx, gy = np.meshgrid(xs, ys)
    u = gx * np.float32(u_right[0]) + gy * np.float32(u_right[1])
    v = gx * np.float32(n_down[0]) + gy * np.float32(n_down[1])
    un = u / np.float32(rx)
    vn = v / np.float32(ry)

    # 四边 6px smoothstep 羽化（零矩形接缝）
    lx = np.arange(pw, dtype=np.float32)
    ly = np.arange(ph, dtype=np.float32)
    fx = np.minimum(_smoothstep_arr(0.0, 6.0, lx), _smoothstep_arr(0.0, 6.0, float(pw - 1) - lx))
    fy = np.minimum(_smoothstep_arr(0.0, 6.0, ly), _smoothstep_arr(0.0, 6.0, float(ph - 1) - ly))
    patch_feather = (fy[:, None] * fx[None, :]).astype(np.float32)

    lab_p = cv2.cvtColor(orig_patch_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    lum = (
        0.299 * orig_patch_f[:, :, 0]
        + 0.587 * orig_patch_f[:, :, 1]
        + 0.114 * orig_patch_f[:, :, 2]
    )
    gray_p = lum.astype(np.float32)
    l_mean = cv2.blur(gray_p, (5, 5))
    l_sq = cv2.blur(gray_p * gray_p, (5, 5))
    l_std = np.sqrt(np.maximum(0.0, l_sq - l_mean * l_mean))
    gx_p = cv2.Sobel(gray_p, cv2.CV_32F, 1, 0, ksize=3)
    gy_p = cv2.Sobel(gray_p, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.hypot(gx_p, gy_p)

    # 采样 lash_rgb（上半部最暗 15% × 0.80）与避开刘海阴影的下颊干净肤色
    upper_eye_mask = (np.abs(un) <= 0.95) & (vn >= -1.05) & (vn <= 0.10)
    if np.count_nonzero(upper_eye_mask) >= 10:
        u_lum = lum[upper_eye_mask]
        q15 = float(np.percentile(u_lum, 15.0))
        dark_px = orig_patch_f[upper_eye_mask & (lum <= q15 + 1.0)]
        lash_rgb = (np.median(dark_px, axis=0) * 0.80).astype(np.float32)
    else:
        lash_rgb = np.array([42.0, 32.0, 36.0], dtype=np.float32)

    lower_cheek_mask = (np.abs(un) <= 1.15) & (vn >= 1.12) & (vn <= 1.95)
    upper_lid_mask = (np.abs(un) <= 0.95) & (vn >= -1.55) & (vn <= -0.95)
    if np.count_nonzero(lower_cheek_mask) >= 12:
        lc_px = orig_patch_f[lower_cheek_mask]
        lc_lum = lum[lower_cheek_mask]
        hi_sel = lc_lum >= float(np.percentile(lc_lum, 55.0))
        lower_rgb = np.median(lc_px[hi_sel] if np.any(hi_sel) else lc_px, axis=0).astype(np.float32)
    else:
        lower_rgb = np.array([242.0, 218.0, 206.0], dtype=np.float32)

    if np.count_nonzero(upper_lid_mask) >= 10:
        ul_px = orig_patch_f[upper_lid_mask]
        ul_lum = lum[upper_lid_mask]
        ul_hi = ul_lum >= float(np.percentile(ul_lum, 50.0))
        lid_candidate = np.median(
            ul_px[ul_hi] if np.any(ul_hi) else ul_px, axis=0
        ).astype(np.float32)
        # 若上眼皮被刘海阴影明显压暗，优先借用干净下颊肤色
        lid_lum = float(
            0.299 * lid_candidate[0] + 0.587 * lid_candidate[1] + 0.114 * lid_candidate[2]
        )
        low_lum = float(0.299 * lower_rgb[0] + 0.587 * lower_rgb[1] + 0.114 * lower_rgb[2])
        if lid_lum < low_lum - 18.0:
            lid_rgb = (0.35 * lid_candidate + 0.65 * lower_rgb).astype(np.float32)
        else:
            lid_rgb = lid_candidate
    else:
        lid_rgb = lower_rgb.copy()

    skin_lab = cv2.cvtColor(
        np.clip(lower_rgb, 0.0, 255.0).astype(np.uint8).reshape(1, 1, 3), cv2.COLOR_RGB2LAB
    ).astype(np.float32)[0, 0]
    lash_lab = cv2.cvtColor(
        np.clip(lash_rgb, 0.0, 255.0).astype(np.uint8).reshape(1, 1, 3), cv2.COLOR_RGB2LAB
    ).astype(np.float32)[0, 0]

    hc0, hc1 = hair_lab_centers
    d_hair = np.minimum(
        np.sqrt(np.sum((lab_p - hc0[None, None, :]) ** 2, axis=2)),
        np.sqrt(np.sum((lab_p - hc1[None, None, :]) ** 2, axis=2)),
    )
    d_skin = np.sqrt(np.sum((lab_p - skin_lab[None, None, :]) ** 2, axis=2))
    d_lash = np.sqrt(np.sum((lab_p - lash_lab[None, None, :]) ** 2, axis=2))

    # Pass 1: 粗提取 bangs_fg_mask（排除晶瞳高频纹理）
    iris_tex = (
        ((l_std > 12.0) | (gmag > 78.0))
        & (np.abs(un) <= 0.92)
        & (vn >= -0.35)
        & (vn <= 0.95)
    )
    bangs_cand1 = (
        (d_hair + 6.0 < d_skin)
        & (d_hair + 3.0 < d_lash)
        & (vn <= 1.25)
        & (~iris_tex)
    ).astype(np.uint8) * 255
    bangs_conn1 = _filter_border_connected_4(bangs_cand1)

    # 逐列加权拟合原画真实上睫毛基线 v_lash_open(un)
    num_bins = 29
    u_bins = np.linspace(-1.4, 1.4, num_bins, dtype=np.float32)
    v_lash_vals = -0.52 + 0.24 * (u_bins * u_bins)  # 先验柔和弧线
    skin_lum_f = float(0.299 * lower_rgb[0] + 0.587 * lower_rgb[1] + 0.114 * lower_rgb[2])
    darkness = np.maximum(0.0, skin_lum_f - lum)
    for bi in range(num_bins):
        ub = float(u_bins[bi])
        col_mask = (
            (np.abs(un - ub) <= 0.14)
            & (vn >= -0.95)
            & (vn <= 0.35)
            & (bangs_conn1 == 0)
        )
        if np.count_nonzero(col_mask) >= 4:
            w_col = darkness[col_mask]
            if float(np.sum(w_col)) > 1e-3:
                top_q = float(np.percentile(w_col, 72.0))
                sel = w_col >= top_q
                v_fit = float(np.average(vn[col_mask][sel], weights=w_col[sel] + 1e-3))
                v_lash_vals[bi] = max(-0.88, min(0.18, v_fit))

    # 轻度平滑基线弧度并插值至全补丁
    kernel = np.array([0.2, 0.6, 0.2], dtype=np.float32)
    v_lash_smooth = np.convolve(np.pad(v_lash_vals, (1, 1), mode="edge"), kernel, mode="valid")
    v_lash_grid = np.interp(un, u_bins, v_lash_smooth).astype(np.float32)

    # Pass 2: 剔除睫毛带内暖红棕睫毛像素 (R - B > 12) 与眼皮口袋区高青反光 / <14px 孤立斑点
    r_minus_b = orig_patch_f[:, :, 0] - orig_patch_f[:, :, 2]
    in_lash_band = (np.abs(vn - v_lash_grid) <= 0.34) & (np.abs(un) <= 1.25)
    warm_lash_reject = in_lash_band & (r_minus_b > 12.0)
    cyan_glare_reject = (
        (vn >= v_lash_grid - 0.58)
        & (vn <= v_lash_grid + 0.10)
        & (np.abs(un) <= 1.15)
        & ((orig_patch_f[:, :, 2] - orig_patch_f[:, :, 0]) > 22.0)
        & (lum > skin_lum_f * 0.90)
    )
    bangs_cand2 = (
        (bangs_cand1 > 0) & (~warm_lash_reject) & (~cyan_glare_reject)
    ).astype(np.uint8) * 255
    bangs_conn2 = _remove_small_components(_filter_border_connected_4(bangs_cand2), min_area=14)

    # 吸纳紧邻刘海的 1px 冷灰描边
    dil1 = cv2.dilate(bangs_conn2, np.ones((3, 3), dtype=np.uint8), iterations=1)
    cool_outline = (
        (dil1 > 0)
        & (bangs_conn2 == 0)
        & (lum < skin_lum_f * 0.78)
        & (r_minus_b < 8.0)
        & (~in_lash_band)
    )
    bangs_final_u8 = np.where(cool_outline, 255, bangs_conn2).astype(np.uint8)
    bangs_fg_mask = cv2.GaussianBlur(
        bangs_final_u8.astype(np.float32) / 255.0, (0, 0), sigmaX=0.65
    ).astype(np.float32)
    bangs_fg_mask = np.clip(bangs_fg_mask, 0.0, 1.0)

    # 提取 Premultiplied Alpha 真实原画上睫毛图层（严格排斥高饱和晶瞳与异色反光）
    lash_zone_mask = (
        (vn >= v_lash_grid - 0.42)
        & (vn <= v_lash_grid + 0.30)
        & (np.abs(un) <= 1.28)
    )
    rel_dark = np.clip((skin_lum_f - lum) / max(30.0, skin_lum_f * 0.65), 0.0, 1.0)
    warm_boost = np.clip((r_minus_b + 8.0) / 36.0, 0.65, 1.25)
    # 颜色相似度门控：防止亮青/蓝/绿等高饱和虹膜边缘被误提取为上睫毛并拖拽到闭眼线上
    lash_color_gate = _smoothstep_arr(48.0, 18.0, d_lash)
    lash_b_minus_r = float(lash_rgb[2] - lash_rgb[0])
    chroma_reject = (
        ((orig_patch_f[:, :, 2] - orig_patch_f[:, :, 0]) > (lash_b_minus_r + 22.0))
        | ((orig_patch_f[:, :, 1] - orig_patch_f[:, :, 0]) > 26.0)
    )
    exclude_iris = ((vn > v_lash_grid + 0.16) & (np.abs(un) <= 0.90)) | chroma_reject
    orig_lash_alpha = (
        rel_dark
        * warm_boost
        * lash_color_gate
        * lash_zone_mask.astype(np.float32)
        * (1.0 - bangs_fg_mask)
        * (~exclude_iris).astype(np.float32)
    )
    orig_lash_alpha = np.clip(orig_lash_alpha, 0.0, 1.0).astype(np.float32)
    orig_lash_premul_rgb = (orig_patch_f * orig_lash_alpha[:, :, None]).astype(np.float32)

    return _EyeRig(
        box=eye,
        is_right=is_right,
        x0=x0,
        y0=y0,
        x1=x1,
        y1=y1,
        rx=rx,
        ry=ry,
        n_down=n_down,
        un=un,
        vn=vn,
        patch_feather=patch_feather,
        orig_patch_f=orig_patch_f,
        bangs_fg_mask=bangs_fg_mask,
        lash_line_open=v_lash_smooth.astype(np.float32),
        lash_line_un_grid=v_lash_grid,
        orig_lash_premul_rgb=orig_lash_premul_rgb,
        orig_lash_alpha=orig_lash_alpha,
        lash_rgb=lash_rgb,
        lid_rgb=lid_rgb,
        lower_rgb=lower_rgb,
    )


def _apply_eye_on_u8(
    target_rgb: np.ndarray,
    rig: _EyeRig,
    cl: float,
    *,
    is_wink: bool = False,
) -> None:
    """在源图空间 ROI 合成 v3.5.1 非对称眨眼 + 原画上睫毛下移 + `Z=+10` 前刘海保护。"""
    if cl <= 0.005:
        return
    cl = max(0.0, min(1.0, float(cl)))

    # 78%/22% 非对称性由 v_meet 位置体显；决不能再乘 0.78/0.22，保证 cl=1.0 严格合拢
    v_meet_a = 0.36 if is_wink else 0.42
    v_meet_b = 0.46 if is_wink else 0.54
    v_meet = v_meet_a - v_meet_b * (rig.un * rig.un)
    v_open = rig.lash_line_un_grid
    v_lower_open = np.float32(0.86) - np.float32(0.32) * (rig.un * rig.un)
    v_arc = v_open + np.float32(cl) * (v_meet - v_open)
    v_lower_arc = v_lower_open + np.float32(cl) * (v_meet - v_lower_open)

    # 严格不等式：lash_alpha >= cover_alpha，杜绝“无眼空白过渡帧”
    cover_alpha = _smoothstep_scalar(0.22, 0.65, cl)
    lash_alpha = max(cover_alpha, _smoothstep_scalar(0.12, 0.45, cl))

    ph, pw = rig.orig_patch_f.shape[:2]
    xs_local, ys_local = np.meshgrid(
        np.arange(pw, dtype=np.float32),
        np.arange(ph, dtype=np.float32),
    )
    nx_f = np.float32(rig.n_down[0])
    ny_f = np.float32(rig.n_down[1])

    u_horiz = _smoothstep_arr(1.36, 0.88, np.abs(rig.un))
    upper_top = v_open - np.float32(0.62)
    upper_cover = (
        _smoothstep_arr(-0.18, 0.08, rig.vn - upper_top)
        * _smoothstep_arr(0.10, -0.04, rig.vn - v_arc)
        * u_horiz
        * np.float32(cover_alpha)
    )
    lower_cover = (
        _smoothstep_arr(-0.08, 0.08, rig.vn - v_lower_arc)
        * _smoothstep_arr(0.16, -0.05, rig.vn - (v_lower_open + np.float32(0.22)))
        * _smoothstep_arr(1.12, 0.55, np.abs(rig.un))
        * np.float32(0.55 * cover_alpha)
    )

    # 1. 非对称眼睑逆向皮肤形变（上眼皮向下采样真肤色，下眼皮向上微抬）
    span_u_dst = np.maximum(np.float32(0.20), v_arc - upper_top)
    t_u = np.clip((rig.vn - upper_top) / span_u_dst, 0.0, 1.0)
    span_u_src = np.maximum(np.float32(0.16), (v_open - np.float32(0.14)) - upper_top)
    src_vn_upper = upper_top + t_u * span_u_src
    dv_up_px = (src_vn_upper - rig.vn) * np.float32(rig.ry)
    up_mx = np.clip(xs_local + nx_f * dv_up_px, 0.0, float(pw - 1)).astype(np.float32)
    up_my = np.clip(ys_local + ny_f * dv_up_px, 0.0, float(ph - 1)).astype(np.float32)
    warped_upper = cv2.remap(
        rig.orig_patch_f,
        up_mx,
        up_my,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    low_bot = v_lower_open + np.float32(0.22)
    span_l_dst = np.maximum(np.float32(0.16), low_bot - v_lower_arc)
    t_l = np.clip((rig.vn - v_lower_arc) / span_l_dst, 0.0, 1.0)
    src_vn_lower = (v_lower_open + np.float32(0.08)) + t_l * np.float32(0.34)
    dv_lo_px = (src_vn_lower - rig.vn) * np.float32(rig.ry)
    lo_mx = np.clip(xs_local + nx_f * dv_lo_px, 0.0, float(pw - 1)).astype(np.float32)
    lo_my = np.clip(ys_local + ny_f * dv_lo_px, 0.0, float(ph - 1)).astype(np.float32)
    warped_lower = cv2.remap(
        rig.orig_patch_f,
        lo_mx,
        lo_my,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    out = rig.orig_patch_f.copy()

    # 2. 合成上下眼睑真肤色渐变 + 均色收口
    upper_skin = 0.50 * warped_upper + 0.50 * rig.lid_rgb[None, None, :]
    lower_skin = 0.55 * warped_lower + 0.45 * rig.lower_rgb[None, None, :]
    lid_w = np.clip(upper_cover, 0.0, 1.0)[:, :, None]
    out = out * (1.0 - lid_w) + upper_skin * lid_w
    low_w = np.clip(lower_cover, 0.0, 1.0)[:, :, None]
    out = out * (1.0 - low_w) + lower_skin * low_w

    # 3. cl > 0.72 时底部收口 closed_fill：确保 cl=1.0 时原眼白/瞳孔 100% 完全盖净
    if cl > 0.72:
        close_fill_alpha = _smoothstep_scalar(0.72, 0.96, cl)
        in_socket_u = _smoothstep_arr(1.24, 0.88, np.abs(rig.un))
        in_socket_v = _smoothstep_arr(-0.10, 0.06, rig.vn - upper_top) * _smoothstep_arr(
            0.14, -0.06, rig.vn - (v_lower_open + np.float32(0.14))
        )
        below_mix = _smoothstep_arr(-0.08, 0.18, rig.vn - v_arc)[:, :, None]
        fill_col = (
            rig.lid_rgb[None, None, :] * (1.0 - below_mix)
            + rig.lower_rgb[None, None, :] * below_mix
        )
        cf_w = (in_socket_u * in_socket_v * np.float32(close_fill_alpha))[:, :, None]
        out = out * (1.0 - cf_w) + fill_col * cf_w

    # 眼皮褶皱与柔和投影
    crease_dist = np.abs(rig.vn - (v_arc - np.float32(0.32)))
    crease_a = (
        np.exp(-((crease_dist / 0.11) ** 2))
        * _smoothstep_arr(1.05, 0.45, np.abs(rig.un))
        * np.float32(0.18 * cl)
    )[:, :, None]
    crease_col = rig.lid_rgb * 0.72 + rig.lash_rgb * 0.28
    out = out * (1.0 - crease_a) + crease_col[None, None, :] * crease_a

    # 4. 真实原画上睫毛围绕 v_arc 精确压缩（当 rig.vn == v_arc 时 src_vn == v_open 零偏移！）
    squeeze = max(0.55, 1.0 - 0.30 * cl)
    src_vn = v_open + (rig.vn - v_arc) / np.float32(squeeze)
    dv_px = (src_vn - rig.vn) * np.float32(rig.ry)
    remap_x = np.clip(xs_local + nx_f * dv_px, 0.0, float(pw - 1)).astype(np.float32)
    remap_y = np.clip(ys_local + ny_f * dv_px, 0.0, float(ph - 1)).astype(np.float32)
    warped_lash_rgb = cv2.remap(
        rig.orig_lash_premul_rgb,
        remap_x,
        remap_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0.0, 0.0, 0.0),
    )
    warped_lash_a = cv2.remap(
        rig.orig_lash_alpha,
        remap_x,
        remap_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    wl_a = np.clip(warped_lash_a * np.float32(lash_alpha) * u_horiz, 0.0, 1.0)
    out = (
        out * (1.0 - wl_a[:, :, None])
        + warped_lash_rgb * np.float32(lash_alpha) * u_horiz[:, :, None]
    )

    # 饱满衔接核心睫毛线（|u|<=0.86 饱满，0.86->1.12 收细，base_half_w=0.94，上限 0.86*lash_alpha）
    taper = np.float32(1.0) - np.float32(0.72) * _smoothstep_arr(0.86, 1.12, np.abs(rig.un))
    px_dist = np.abs(rig.vn - v_arc) * np.float32(rig.ry)
    core_half_w = np.float32(0.94 * max(0.85, rig.ry / 9.5)) * taper
    core_line = (
        np.exp(-((px_dist / np.maximum(0.45, core_half_w)) ** 2))
        * _smoothstep_arr(1.22, 0.96, np.abs(rig.un))
        * np.float32(0.86 * lash_alpha)
    )
    core_line = np.clip(core_line, 0.0, 0.86 * lash_alpha)[:, :, None]
    out = out * (1.0 - core_line) + rig.lash_rgb[None, None, :] * core_line

    # 局部作用范围门控 + 补丁边缘 6px 羽化 + 最顶层 Z=+10 未形变原图前刘海保护层！
    local_scope = (
        _smoothstep_arr(1.58, 1.25, np.abs(rig.un))
        * _smoothstep_arr(1.75, 1.35, np.abs(rig.vn))
    )
    eff_alpha = (rig.patch_feather * local_scope * (1.0 - rig.bangs_fg_mask))[:, :, None]
    current_roi = target_rgb[rig.y0 : rig.y1, rig.x0 : rig.x1].astype(np.float32)
    blended = current_roi * (1.0 - eff_alpha) + out * eff_alpha
    target_rgb[rig.y0 : rig.y1, rig.x0 : rig.x1] = np.rint(
        np.clip(blended, 0.0, 255.0)
    ).astype(np.uint8)


def _build_smile_rig(
    image_rgb: np.ndarray,
    det: AnimeDetectionResult,
    u_right: tuple[float, float],
    n_down: tuple[float, float],
) -> _SmileRig | None:
    """在人脸下部 0.24*fh 处构造极轻微自然微笑嘴角微扬 Rig。"""
    if det.face is None:
        return None
    h, w = image_rgb.shape[:2]
    face = det.face
    fw, fh = max(16.0, face.w), max(16.0, face.h)
    mx = face.cx + n_down[0] * 0.24 * fh
    my = face.cy + n_down[1] * 0.24 * fh
    rx = max(8.0, 0.24 * fw)
    ry = max(6.0, 0.14 * fh)
    pad = math.hypot(rx * 1.4, ry * 1.6) + 4.0
    x0 = max(0, int(math.floor(mx - pad)))
    y0 = max(0, int(math.floor(my - pad)))
    x1 = min(w, int(math.ceil(mx + pad)))
    y1 = min(h, int(math.ceil(my + pad)))
    if x1 - x0 < 10 or y1 - y0 < 8:
        return None

    base_patch = image_rgb[y0:y1, x0:x1].copy()
    ph, pw = base_patch.shape[:2]
    xs_l, ys_l = np.meshgrid(np.arange(pw, dtype=np.float32), np.arange(ph, dtype=np.float32))
    dx = (xs_l + np.float32(x0 - mx))
    dy = (ys_l + np.float32(y0 - my))
    un = (dx * np.float32(u_right[0]) + dy * np.float32(u_right[1])) / np.float32(rx)
    vn = (dx * np.float32(n_down[0]) + dy * np.float32(n_down[1])) / np.float32(ry)

    # 仅在嘴角两侧 (|un| ~ 0.65) 轻微向上提拉，零脸颊扭曲
    corner_l = np.exp(-(((un + 0.65) / 0.42) ** 2 + (vn / 0.62) ** 2))
    corner_r = np.exp(-(((un - 0.65) / 0.42) ** 2 + (vn / 0.62) ** 2))
    w_corner = (corner_l + corner_r).astype(np.float32)
    amp = max(0.8, min(2.4, 0.022 * fh))
    # 逆向映射：沿 +n_down 采样使嘴角向上扬起
    lift_dx = w_corner * np.float32(n_down[0] * amp)
    lift_dy = w_corner * np.float32(n_down[1] * amp)
    return _SmileRig(
        x0=x0,
        y0=y0,
        x1=x1,
        y1=y1,
        base_patch_u8=base_patch,
        map_x_base=xs_l,
        map_y_base=ys_l,
        lift_dx=lift_dx,
        lift_dy=lift_dy,
    )


def _sample_seq_closure(frame_pos: float, start: float, seq: tuple[float, ...]) -> float:
    """按参考 72 帧序列平滑插值眨眼闭合度（窗口外恒为 0）。"""
    rel = frame_pos - start
    if rel < 0.0 or rel >= float(len(seq) - 1):
        return 0.0
    i0 = int(math.floor(rel))
    frac = rel - float(i0)
    return seq[i0] * (1.0 - frac) + seq[i0 + 1] * frac


def _sample_anime_eye_closures(
    motion: MotionPreset,
    phase: float,
    eye_rigs: tuple[_EyeRig, ...],
) -> tuple[float, ...]:
    """计算 v3.5.1 预设下每只清晰眼的闭合度 `cl ∈ [0, 1]`。"""
    if not eye_rigs:
        return ()
    fp = (phase % 1.0) * float(_REF_TOTAL_FRAMES)

    if motion == MotionPreset.IDLE:
        seq = (0.35, 0.85, 1.0, 1.0, 0.90, 0.55, 0.22, 0.04, 0.0)
        cl = _sample_seq_closure(fp, 28.0, seq)
        return tuple(cl for _ in eye_rigs)

    if motion == MotionPreset.BLINK:
        seq = (0.38, 0.88, 1.0, 1.0, 0.90, 0.52, 0.18, 0.03, 0.0)
        cl1 = _sample_seq_closure(fp, 16.0, seq)
        cl2 = _sample_seq_closure(fp, 48.0, seq)
        cl = max(cl1, cl2)
        return tuple(cl for _ in eye_rigs)

    if motion == MotionPreset.SMILE:
        seq = (0.35, 0.82, 1.0, 1.0, 0.88, 0.50, 0.18, 0.02, 0.0)
        cl = _sample_seq_closure(fp, 26.0, seq)
        return tuple(cl for _ in eye_rigs)

    if motion == MotionPreset.NOD:
        seq = (0.28, 0.68, 0.92, 1.0, 1.0, 0.96, 0.82, 0.56, 0.30, 0.10, 0.02, 0.0)
        cl = _sample_seq_closure(fp, 16.0, seq)
        return tuple(cl for _ in eye_rigs)

    # MotionPreset.WINK: 优先右眼（或唯一清晰眼），另一只眼严格 0.0 清澈注视
    wink_cl = _sample_seq_closure(fp, 24.0, _WINK_SEQ)
    wink_idx = len(eye_rigs) - 1
    for i, rig in enumerate(eye_rigs):
        if rig.is_right:
            wink_idx = i
            break
    return tuple(wink_cl if i == wink_idx else 0.0 for i in range(len(eye_rigs)))


def _sample_anime_motion_params(
    motion: MotionPreset,
    phase: float,
) -> tuple[float, float, float, float, float, float, float, float]:
    """返回 Anime v3.5.1 零畸变动作参数：
    `(cam_zoom, rot_deg, nod_shift_px, pitch_comp, pan_x_px, pan_y_px, hair_sway_px, glow)`。
    """
    angle = 2.0 * math.pi * phase
    s0 = math.sin(angle)
    c0 = math.cos(angle)
    breath01 = 0.5 * (1.0 - c0)

    if motion == MotionPreset.IDLE:
        return (
            1.015 + 0.0025 * s0,
            0.65 * s0,
            0.9 * breath01,
            0.0,
            1.2 * s0,
            0.6 * math.sin(2.0 * angle),
            1.1 * s0,
            breath01,
        )
    if motion == MotionPreset.BLINK:
        return (
            1.016 + 0.0025 * s0,
            0.55 * s0,
            0.8 * breath01,
            0.0,
            1.0 * s0,
            0.5 * math.sin(2.0 * angle),
            1.0 * s0,
            breath01 * 0.9,
        )
    if motion == MotionPreset.SMILE:
        lift = breath01
        return (
            1.018 + 0.0032 * lift,
            0.72 * s0,
            -1.4 * lift,
            0.0,
            1.1 * s0,
            -0.8 * lift,
            1.2 * s0,
            lift,
        )
    if motion == MotionPreset.NOD:
        n1 = _smooth_bump(phase, center=0.28, half_width=0.14)
        n2 = _smooth_bump(phase, center=0.66, half_width=0.15)
        nod_val = 0.85 * n1 + 1.0 * n2
        return (
            1.022 + 0.004 * nod_val,
            0.40 * math.sin(2.0 * angle),
            3.6 * nod_val,
            0.008 * nod_val,
            0.8 * s0,
            0.4 * nod_val,
            1.0 * s0,
            0.4 + 0.6 * nod_val,
        )
    # MotionPreset.WINK: 沿用 idle 稳重呼吸节奏 + 极轻 +0.20° 歪头
    wink_pulse = _smooth_bump(phase, center=0.40, half_width=0.18)
    return (
        1.015 + 0.0025 * s0,
        0.65 * s0 + 0.20 * wink_pulse,
        0.9 * breath01,
        0.0,
        1.2 * s0,
        0.6 * math.sin(2.0 * angle),
        1.1 * s0,
        0.35 + 0.65 * wink_pulse,
    )


def _prepare_render_state(
    input_path: Path,
    motion: MotionPreset,
    options: LocalRenderOptions,
) -> _RenderState:
    """在工作线程中加载图像，自动选择模式 A（Anime v3.5.1）或模式 B（严格刚体保脸）。"""
    image_rgb = _load_and_prepare_image(input_path, options.max_image_side)
    height, width = image_rgb.shape[:2]

    xs = np.arange(width, dtype=np.float32)
    ys = np.arange(height, dtype=np.float32)
    base_x, base_y = np.meshgrid(xs, ys)

    anime_det = detect_anime_face_and_eyes(image_rgb, options.models_dir)
    if anime_det is not None and anime_det.face is not None:
        (
            face_core_mask,
            hair_zone,
            depth_mask,
            head_rot_w,
            top_fade,
            edge_fade,
            neck_x,
            neck_y,
            u_right,
            n_down,
        ) = _build_anime_regions(image_rgb, anime_det, options.enable_matting)

        face = anime_det.face
        lab_full = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        h_sel = hair_zone > 0.45
        h_samples = (
            lab_full[h_sel]
            if np.count_nonzero(h_sel) >= 16
            else lab_full[: max(8, height // 4)].reshape(-1, 3)
        )
        if h_samples.shape[0] > 512:
            h_samples = h_samples[:: max(1, h_samples.shape[0] // 512)]
        hair_centers = _kmeans2_lab(h_samples)

        eye_rigs_list: list[_EyeRig] = []
        eye_count = len(anime_det.eyes)
        if eye_count >= 2:
            le_b, re_b = anime_det.eyes[0].box, anime_det.eyes[1].box
            d_eye = max(16.0, math.hypot(re_b.cx - le_b.cx, re_b.cy - le_b.cy))
        else:
            d_eye = max(16.0, 0.42 * face.w)
        clear_eyes = [ed for ed in anime_det.eyes if not ed.occluded]
        mid_x = face.cx
        for idx, ed in enumerate(clear_eyes):
            # 2 眼按排序右眼为 is_right=True；单眼按相对脸心位置判定
            is_right = (
                (idx == len(clear_eyes) - 1) if len(clear_eyes) >= 2 else (ed.box.cx >= mid_x)
            )
            rig = _calibrate_eye_rig(
                image_rgb,
                ed.box,
                is_right=is_right,
                u_right=u_right,
                n_down=n_down,
                hair_lab_centers=hair_centers,
                d_eye=d_eye,
                eye_count=eye_count,
                face_w=face.w,
                theta_rad=anime_det.theta_rad,
            )
            if rig is not None:
                eye_rigs_list.append(rig)

        smile_rig = (
            _build_smile_rig(image_rgb, anime_det, u_right, n_down)
            if motion == MotionPreset.SMILE
            else None
        )

        bloom_q: np.ndarray | None = None
        atmo_tint = np.array([1.0, 1.0, 1.0], dtype=np.float32)
        starbursts: tuple[_Starburst, ...] = ()
        dust_motes: tuple[_DustMote, ...] = ()
        if options.enable_atmosphere:
            bloom_q, atmo_tint, starbursts, dust_motes = _build_atmosphere_assets(
                image_rgb,
                motion,
                avoid_cx=face.cx,
                avoid_cy=face.cy,
                avoid_rx=max(width * 0.14, face.w * 0.60),
                avoid_ry=max(height * 0.16, face.h * 0.65),
                eye_boxes=tuple(ed.box for ed in anime_det.eyes),
            )

        nonrigid_mask = np.clip(1.0 - face_core_mask, 0.0, 1.0).astype(np.float32)
        return _RenderState(
            image_rgb=image_rgb,
            width=width,
            height=height,
            total_frames=options.total_frames,
            motion=motion,
            motion_strength=options.motion_strength,
            enable_atmosphere=options.enable_atmosphere,
            anime_mode=True,
            zoom_cx=float(face.cx),
            zoom_cy=float(face.cy + 0.15 * face.h),
            pivot_x=neck_x,
            pivot_y=neck_y,
            chin_y=float(min(height - 1.0, face.y2)),
            face=None,
            face_core_mask=face_core_mask,
            nonrigid_mask=nonrigid_mask,
            rigid_weight=head_rot_w,
            chest_weight=depth_mask,
            hair_weight=hair_zone,
            hair_wave_y=(base_y / np.float32(max(float(height - 1), 1.0))).astype(np.float32),
            base_x=base_x,
            base_y=base_y,
            anime_det=anime_det,
            u_right=u_right,
            n_down=n_down,
            hair_zone=hair_zone,
            depth_mask=depth_mask,
            head_rot_w=head_rot_w,
            top_fade=top_fade,
            edge_fade=edge_fade,
            eye_rigs=tuple(eye_rigs_list),
            smile_rig=smile_rig,
            work_src_rgb=image_rgb.copy(),
            bloom_q_norm=bloom_q,
            atmo_tint=atmo_tint,
            starbursts=starbursts,
            dust_motes=dust_motes,
            map_x=np.empty((height, width), dtype=np.float32),
            map_y=np.empty((height, width), dtype=np.float32),
            tmp_buf=np.empty((height, width), dtype=np.float32),
            tmp_buf2=np.empty((height, width), dtype=np.float32),
            tmp_buf3=np.empty((height, width), dtype=np.float32),
            frame_buf=np.empty((height, width, 3), dtype=np.uint8),
        )

    # ------------------------------------------------------------------
    # 模式 B：离线无模型 / 无二次元脸 -> 严格刚体保脸 2.5D 管线（完全兼容 16a3afd）
    # ------------------------------------------------------------------
    face_haar = _detect_frontal_face(image_rgb)
    (
        face_core_mask,
        nonrigid_mask,
        prot_cx,
        prot_cy,
        prot_rx,
        prot_ry,
        chin_y,
    ) = _build_rigid_face_protection(width, height, face_haar)

    zoom_cx = float(width * 0.5)
    zoom_cy = float(height * 0.72)
    pivot_x = float(min(width - 1.0, max(0.0, prot_cx)))
    pivot_y = float(min(height - 1.0, max(chin_y, height * 0.52)))

    fade_start = max(chin_y, float(np.max(base_y[face_core_mask > 0.5])) + 1.0)
    fade_span = max(float(height) - fade_start, float(height) * 0.25)
    t_down = np.clip((base_y - np.float32(fade_start)) / np.float32(fade_span), 0.0, 1.0)
    t_down = t_down * t_down * (np.float32(3.0) - np.float32(2.0) * t_down)
    rigid_weight = (np.float32(1.0) - t_down).astype(np.float32)
    rigid_weight[base_y <= chin_y] = 1.0
    rigid_weight[face_core_mask > 0.5] = 1.0

    chest_start = chin_y + 0.06 * height
    chest_ramp = np.clip(
        (base_y - np.float32(chest_start)) / np.float32(max(0.20 * height, 1.0)),
        0.0,
        1.0,
    ).astype(np.float32)
    chest_ramp = chest_ramp * chest_ramp * (np.float32(3.0) - np.float32(2.0) * chest_ramp)
    chest_weight = (chest_ramp * nonrigid_mask).astype(np.float32)
    chest_weight[face_core_mask > 0.5] = 0.0

    margin_x = max(1.0, 0.04 * width)
    margin_y = max(1.0, 0.04 * height)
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
    hair_weight = (nonrigid_mask * np.minimum(edge_x, edge_y)).astype(np.float32)
    hair_weight[face_core_mask > 0.5] = 0.0

    yn = base_y / np.float32(max(float(height - 1), 1.0))
    hair_wave_y = (yn * np.float32(math.pi * 1.5)).astype(np.float32)

    bloom_q = None
    atmo_tint = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    starbursts = ()
    dust_motes = ()
    if options.enable_atmosphere:
        bloom_q, atmo_tint, starbursts, dust_motes = _build_atmosphere_assets(
            image_rgb,
            motion,
            avoid_cx=prot_cx,
            avoid_cy=prot_cy,
            avoid_rx=max(width * 0.16, prot_rx * 1.08),
            avoid_ry=max(height * 0.18, prot_ry * 1.08),
        )

    return _RenderState(
        image_rgb=image_rgb,
        width=width,
        height=height,
        total_frames=options.total_frames,
        motion=motion,
        motion_strength=options.motion_strength,
        enable_atmosphere=options.enable_atmosphere,
        anime_mode=False,
        zoom_cx=zoom_cx,
        zoom_cy=zoom_cy,
        pivot_x=pivot_x,
        pivot_y=pivot_y,
        chin_y=chin_y,
        face=face_haar,
        face_core_mask=face_core_mask,
        nonrigid_mask=nonrigid_mask,
        rigid_weight=rigid_weight,
        chest_weight=chest_weight,
        hair_weight=hair_weight,
        hair_wave_y=hair_wave_y,
        base_x=base_x,
        base_y=base_y,
        anime_det=None,
        u_right=(1.0, 0.0),
        n_down=(0.0, 1.0),
        hair_zone=None,
        depth_mask=None,
        head_rot_w=None,
        top_fade=None,
        edge_fade=None,
        eye_rigs=(),
        smile_rig=None,
        work_src_rgb=None,
        bloom_q_norm=bloom_q,
        atmo_tint=atmo_tint,
        starbursts=starbursts,
        dust_motes=dust_motes,
        map_x=np.empty((height, width), dtype=np.float32),
        map_y=np.empty((height, width), dtype=np.float32),
        tmp_buf=np.empty((height, width), dtype=np.float32),
        tmp_buf2=np.empty((height, width), dtype=np.float32),
        tmp_buf3=np.empty((height, width), dtype=np.float32),
        frame_buf=np.empty((height, width, 3), dtype=np.uint8),
    )


def _sample_local_motion_params(
    motion: MotionPreset,
    phase: float,
) -> tuple[float, float, float, float, float]:
    """模式 B：5 种严格闭环动作的纯刚体参数 `(zoom_delta, roll_deg, tx_norm, ty_norm, glow)`。"""
    angle = 2.0 * math.pi * phase
    sin1 = math.sin(angle)
    cos1 = math.cos(angle)
    sin2 = math.sin(2.0 * angle)
    breath01 = 0.5 * (1.0 - cos1)

    if motion == MotionPreset.IDLE:
        return (0.0045 * sin1, 0.60 * sin2, 0.0022 * sin1, 0.0028 * sin1, breath01)
    if motion == MotionPreset.BLINK:
        dip = max(
            _smooth_bump(phase, center=0.25, half_width=0.11),
            _smooth_bump(phase, center=0.68, half_width=0.11),
        )
        return (0.0040 * sin1, 0.50 * sin1, 0.0014 * sin1, 0.0055 * dip, breath01 * 0.85)
    if motion == MotionPreset.SMILE:
        lift = breath01
        return (0.0065 * lift, 0.95 * sin1, 0.0018 * sin1, -0.0068 * lift, lift)
    if motion == MotionPreset.NOD:
        n1 = _smooth_bump(phase, center=0.26, half_width=0.15)
        n2 = _smooth_bump(phase, center=0.64, half_width=0.16)
        nod_wave = 0.85 * n1 + 1.0 * n2
        return (0.0050 * nod_wave, 0.45 * sin2, 0.0010 * sin1, 0.0110 * nod_wave, 0.5 * nod_wave)
    wink_pulse = _smooth_bump(phase, center=0.45, half_width=0.24)
    return (
        0.0068 * wink_pulse,
        -1.80 * wink_pulse,
        0.0040 * wink_pulse,
        0.0020 * wink_pulse,
        0.35 + 0.65 * wink_pulse,
    )


def _apply_atmosphere(state: _RenderState, phase: float, angle: float, breath_glow: float) -> None:
    """在 `state.frame_buf` 原地叠加 1/4 Bloom 呼吸、前景 4 芒星芒与单向无缝微尘。"""
    h, w = state.height, state.width

    if state.bloom_q_norm is not None and breath_glow > 1e-4:
        bloom_full = cv2.resize(state.bloom_q_norm, (w, h), interpolation=cv2.INTER_LINEAR)
        gain = np.float32(0.055 * breath_glow)
        for ch in range(3):
            channel = state.frame_buf[:, :, ch]
            ch_gain = gain * state.atmo_tint[ch]
            np.multiply(bloom_full, ch_gain, out=state.tmp_buf)
            base_shift = state.atmo_tint[ch] * np.float32(0.016 * breath_glow) + np.float32(1.0)
            np.add(state.tmp_buf, base_shift, out=state.tmp_buf)
            np.multiply(channel, state.tmp_buf, out=state.tmp_buf2)
            np.clip(state.tmp_buf2, 0.0, 255.0, out=state.tmp_buf2)
            np.copyto(channel, state.tmp_buf2, casting="unsafe")

    # 前景高光 4 芒细锐星芒错相微闪
    for sb in state.starbursts:
        tw = math.sin(sb.freq * angle + sb.phase)
        alpha = sb.base_alpha * (0.15 + 0.85 * (tw * tw))
        if alpha <= 0.03:
            continue
        arm = sb.arm_len * (0.78 + 0.32 * tw * tw)
        pad = arm * 1.15
        x0 = max(0, int(math.floor(sb.cx - pad)))
        x1 = min(w, int(math.ceil(sb.cx + pad)))
        y0 = max(0, int(math.floor(sb.cy - pad)))
        y1 = min(h, int(math.ceil(sb.cy + pad)))
        if x1 <= x0 or y1 <= y0:
            continue
        xs = np.arange(x0, x1, dtype=np.float32) - np.float32(sb.cx)
        ys = np.arange(y0, y1, dtype=np.float32) - np.float32(sb.cy)
        ax_m = np.abs(xs)[None, :]
        ay_m = np.abs(ys)[:, None]
        core = np.exp(-((ax_m * ax_m + ay_m * ay_m) / np.float32(max(1.5, 0.14 * arm * arm))))
        ray_h = np.exp(-(ay_m / np.float32(1.15))) * np.exp(
            -(ax_m / np.float32(max(1.5, 0.42 * arm)))
        )
        ray_v = np.exp(-(ax_m / np.float32(1.15))) * np.exp(
            -(ay_m / np.float32(max(1.5, 0.42 * arm)))
        )
        pat = np.clip(
            (core + 0.85 * np.maximum(ray_h, ray_v)) * np.float32(alpha), 0.0, 1.0
        )[:, :, None]
        roi = state.frame_buf[y0:y1, x0:x1]
        dst = roi.astype(np.float32) * np.float32(1.0 / 255.0)
        screened = dst + pat * (np.float32(1.0) - dst) * sb.color_rgb[None, None, :]
        np.clip(screened * np.float32(255.0), 0.0, 255.0, out=screened)
        np.copyto(roi, screened, casting="unsafe")

    # 12 颗单向斜飘无缝微尘 + 3 颗 bokeh（首尾生命周期 fade_in/out 严格闭合于 0）
    for m in state.dust_motes:
        t = (phase + m.phase_off) % 1.0
        env = math.sin(math.pi * t) ** 2
        tw_sin = math.sin(m.tw_freq * angle + m.tw_phase)
        tw = 0.45 + 0.55 * (tw_sin * tw_sin)
        alpha = m.base_alpha * env * tw
        if alpha <= 0.015:
            continue
        px = (m.x_base + m.drift_x * (t - 0.5)) % float(w)
        py = (m.y_base + m.drift_y * (t - 0.5)) % float(h)
        pad = m.radius * (2.2 if m.is_bokeh else 2.5)
        x0 = max(0, int(math.floor(px - pad)))
        x1 = min(w, int(math.ceil(px + pad)))
        y0 = max(0, int(math.floor(py - pad)))
        y1 = min(h, int(math.ceil(py + pad)))
        if x1 <= x0 or y1 <= y0:
            continue
        xs = np.arange(x0, x1, dtype=np.float32) - np.float32(px)
        ys = np.arange(y0, y1, dtype=np.float32) - np.float32(py)
        r2 = (xs[None, :] ** 2) + (ys[:, None] ** 2)
        if m.is_bokeh:
            rn = np.sqrt(r2) / np.float32(max(1.0, m.radius))
            disc = _smoothstep_arr(1.25, 0.55, rn)
            patch_a = (disc * np.float32(alpha))[:, :, None]
        else:
            inv_2s2 = np.float32(1.0 / max(1e-3, 2.0 * (m.radius * 0.65) ** 2))
            patch_a = (np.exp(-r2 * inv_2s2) * np.float32(alpha))[:, :, None]
        roi = state.frame_buf[y0:y1, x0:x1]
        dst = roi.astype(np.float32) * np.float32(1.0 / 255.0)
        screened = dst + patch_a * (np.float32(1.0) - dst) * m.color_rgb[None, None, :]
        np.clip(screened * np.float32(255.0), 0.0, 255.0, out=screened)
        np.copyto(roi, screened, casting="unsafe")


def _compute_frame_maps(state: _RenderState, frame_idx: int) -> tuple[float, float]:
    """填充 `state.map_x` 与 `state.map_y`，返回 `(angle, breath_glow)`。"""
    phase = (frame_idx % state.total_frames) / float(state.total_frames)
    angle = 2.0 * math.pi * phase
    strength = state.motion_strength

    if state.anime_mode:
        assert (
            state.head_rot_w is not None
            and state.depth_mask is not None
            and state.hair_zone is not None
            and state.top_fade is not None
            and state.edge_fade is not None
        )
        cam_zoom, rot_deg, nod_shift, pitch_comp, pan_x, pan_y, hair_sway, breath_glow = (
            _sample_anime_motion_params(state.motion, phase)
        )
        scale_f = min(1.8, strength)
        # 1. 稳定摄像机轻微推拉 + 平移（确保足够 overscan，max_oob == 0）
        eff_zoom = 1.0 + (cam_zoom - 1.0) * scale_f + 0.012 * max(0.0, strength - 1.0)
        inv_zoom = np.float32(1.0 / max(1.005, eff_zoom))
        zx = np.float32(state.zoom_cx)
        zy = np.float32(state.zoom_cy)
        np.subtract(state.base_x, zx, out=state.map_x)
        np.multiply(state.map_x, inv_zoom, out=state.map_x)
        np.add(state.map_x, np.float32(state.zoom_cx - pan_x * scale_f), out=state.map_x)

        np.subtract(state.base_y, zy, out=state.map_y)
        np.multiply(state.map_y, inv_zoom, out=state.map_y)
        np.add(state.map_y, np.float32(state.zoom_cy - pan_y * scale_f), out=state.map_y)

        # 2. 宽平滑头颈旋转（以颈下 pivot 为中心，全头+发饰刚性同步）
        rot_rad = math.radians(rot_deg * min(1.4, strength))
        if abs(rot_rad) > 1e-6:
            px = np.float32(state.pivot_x)
            py = np.float32(state.pivot_y)
            np.subtract(state.map_x, px, out=state.tmp_buf)
            np.subtract(state.map_y, py, out=state.tmp_buf2)
            np.multiply(state.head_rot_w, np.float32(rot_rad), out=state.tmp_buf3)
            cos_a = np.cos(state.tmp_buf3)
            sin_a = np.sin(state.tmp_buf3)
            np.multiply(cos_a, state.tmp_buf, out=state.map_x)
            np.multiply(sin_a, state.tmp_buf2, out=state.tmp_buf3)
            np.subtract(state.map_x, state.tmp_buf3, out=state.map_x)
            np.add(state.map_x, px, out=state.map_x)

            np.multiply(sin_a, state.tmp_buf, out=state.map_y)
            np.multiply(cos_a, state.tmp_buf2, out=state.tmp_buf3)
            np.add(state.map_y, state.tmp_buf3, out=state.map_y)
            np.add(state.map_y, py, out=state.map_y)

        # 3. 沿人脸局部下轴的柔和点头平移与微俯仰压缩
        if abs(nod_shift) > 1e-5 or abs(pitch_comp) > 1e-5:
            res_scale = float(max(state.width, state.height)) / 720.0
            eff_nod = nod_shift * res_scale * scale_f
            eff_nx = np.float32(-state.n_down[0] * eff_nod)
            eff_ny = np.float32(-state.n_down[1] * eff_nod)
            np.multiply(state.head_rot_w, state.depth_mask, out=state.tmp_buf)
            np.multiply(state.tmp_buf, state.edge_fade, out=state.tmp_buf)
            np.multiply(state.tmp_buf, eff_nx, out=state.tmp_buf2)
            np.add(state.map_x, state.tmp_buf2, out=state.map_x)
            np.multiply(state.tmp_buf, eff_ny, out=state.tmp_buf2)
            np.add(state.map_y, state.tmp_buf2, out=state.map_y)

            if abs(pitch_comp) > 1e-5:
                np.subtract(state.base_y, np.float32(state.pivot_y), out=state.tmp_buf2)
                np.multiply(state.tmp_buf2, state.tmp_buf, out=state.tmp_buf2)
                np.multiply(state.tmp_buf2, np.float32(pitch_comp * scale_f), out=state.tmp_buf2)
                np.add(state.map_y, state.tmp_buf2, out=state.map_y)

        # 4. 低频单波垂发轻摆（乘 top_fade 保护头冠发饰，乘 1-face_core 零切脸）
        if abs(hair_sway) > 1e-5:
            res_scale = float(max(state.width, state.height)) / 720.0
            tip_amp = np.float32((1.0 + 1.4 * 0.5) * hair_sway * res_scale * min(1.3, strength))
            wave = np.sin(
                state.hair_wave_y * np.float32(math.pi * 1.15) + np.float32(angle - 0.55)
            )
            np.multiply(state.hair_zone, state.top_fade, out=state.tmp_buf)
            np.multiply(state.tmp_buf, state.edge_fade, out=state.tmp_buf)
            np.multiply(state.tmp_buf, wave, out=state.tmp_buf)
            np.multiply(state.tmp_buf, tip_amp, out=state.tmp_buf)
            np.add(state.map_x, state.tmp_buf, out=state.map_x)

        return angle, breath_glow

    # ------------------------------------------------------------------
    # 模式 B：严格纯 2D 相似变换保脸（face_core_mask 内零错切/零撕裂）
    # ------------------------------------------------------------------
    zoom_delta, roll_deg, tx_norm, ty_norm, breath_glow = _sample_local_motion_params(
        state.motion, phase
    )
    base_overscan = 1.0 + 0.018 * strength
    zoom = max(0.95, base_overscan + zoom_delta * strength)
    inv_zoom = np.float32(1.0 / zoom)
    zx = np.float32(state.zoom_cx)
    zy = np.float32(state.zoom_cy)
    np.subtract(state.base_x, zx, out=state.map_x)
    np.multiply(state.map_x, inv_zoom, out=state.map_x)
    np.add(state.map_x, zx, out=state.map_x)
    np.subtract(state.base_y, zy, out=state.map_y)
    np.multiply(state.map_y, inv_zoom, out=state.map_y)
    np.add(state.map_y, zy, out=state.map_y)

    roll_rad = math.radians(roll_deg * min(1.5, strength))
    if abs(roll_rad) > 1e-6:
        px = np.float32(state.pivot_x)
        py = np.float32(state.pivot_y)
        np.subtract(state.map_x, px, out=state.tmp_buf)
        np.subtract(state.map_y, py, out=state.tmp_buf2)
        np.multiply(state.rigid_weight, np.float32(roll_rad), out=state.tmp_buf3)
        cos_a = np.cos(state.tmp_buf3)
        sin_a = np.sin(state.tmp_buf3)
        np.multiply(cos_a, state.tmp_buf, out=state.map_x)
        np.multiply(sin_a, state.tmp_buf2, out=state.tmp_buf3)
        np.subtract(state.map_x, state.tmp_buf3, out=state.map_x)
        np.add(state.map_x, px, out=state.map_x)

        np.multiply(sin_a, state.tmp_buf, out=state.map_y)
        np.multiply(cos_a, state.tmp_buf2, out=state.tmp_buf3)
        np.add(state.map_y, state.tmp_buf3, out=state.map_y)
        np.add(state.map_y, py, out=state.map_y)

    tx_px = np.float32(-tx_norm * strength * state.width)
    ty_px = np.float32(-ty_norm * strength * state.height)
    if abs(float(tx_px)) > 1e-6:
        np.multiply(state.rigid_weight, tx_px, out=state.tmp_buf)
        np.add(state.map_x, state.tmp_buf, out=state.map_x)
    if abs(float(ty_px)) > 1e-6:
        np.multiply(state.rigid_weight, ty_px, out=state.tmp_buf)
        np.add(state.map_y, state.tmp_buf, out=state.map_y)

    chest_amp_y = min(2.0, 0.00275 * state.height) * strength
    chest_dy = np.float32(chest_amp_y * math.sin(angle))
    np.multiply(state.chest_weight, chest_dy, out=state.tmp_buf)
    np.add(state.map_y, state.tmp_buf, out=state.map_y)

    hair_amp_x = min(2.5, 0.0034 * state.width) * strength
    hair_amp_y = hair_amp_x * 0.25
    lag_angle = angle - 0.50
    cos_lag = np.float32(math.cos(lag_angle))
    sin_lag = np.float32(math.sin(lag_angle))
    np.add(state.hair_wave_y, np.float32(lag_angle), out=state.tmp_buf)
    np.sin(state.tmp_buf, out=state.tmp_buf)
    np.multiply(state.tmp_buf, state.hair_weight, out=state.tmp_buf)
    np.multiply(state.tmp_buf, np.float32(hair_amp_x), out=state.tmp_buf)
    np.add(state.map_x, state.tmp_buf, out=state.map_x)

    hair_dy_scalar = np.float32(hair_amp_y * float(cos_lag - sin_lag) * 0.5)
    np.multiply(state.hair_weight, hair_dy_scalar, out=state.tmp_buf)
    np.add(state.map_y, state.tmp_buf, out=state.map_y)

    return angle, breath_glow


def _render_frame(state: _RenderState, frame_idx: int) -> bytes:
    """复用预分配缓冲生成单帧 RGB24 字节串（在工作线程中执行）。"""
    phase = (frame_idx % state.total_frames) / float(state.total_frames)
    src_for_remap = state.image_rgb

    if state.anime_mode and state.work_src_rgb is not None:
        src_for_remap = state.work_src_rgb
        # 两遍处理活跃眼 ROI：先统一恢复原图，再依次叠加闭眼，杜绝重叠补丁相互擦除
        if state.eye_rigs:
            closures = _sample_anime_eye_closures(state.motion, phase, state.eye_rigs)
            is_wink = state.motion == MotionPreset.WINK
            for rig in state.eye_rigs:
                src_for_remap[rig.y0 : rig.y1, rig.x0 : rig.x1] = state.image_rgb[
                    rig.y0 : rig.y1, rig.x0 : rig.x1
                ]
            for rig, cl in zip(state.eye_rigs, closures, strict=True):
                if cl > 0.005:
                    _apply_eye_on_u8(src_for_remap, rig, cl, is_wink=is_wink)

        if state.smile_rig is not None:
            sr = state.smile_rig
            smile_w = 0.5 * (1.0 - math.cos(2.0 * math.pi * phase))
            if smile_w > 0.01:
                s_mx = sr.map_x_base + sr.lift_dx * np.float32(smile_w)
                s_my = sr.map_y_base + sr.lift_dy * np.float32(smile_w)
                src_for_remap[sr.y0 : sr.y1, sr.x0 : sr.x1] = cv2.remap(
                    sr.base_patch_u8,
                    s_mx,
                    s_my,
                    interpolation=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REFLECT_101,
                )
            else:
                src_for_remap[sr.y0 : sr.y1, sr.x0 : sr.x1] = sr.base_patch_u8

    angle, breath_glow = _compute_frame_maps(state, frame_idx)

    np.clip(state.map_x, 0.0, float(state.width - 1), out=state.map_x)
    np.clip(state.map_y, 0.0, float(state.height - 1), out=state.map_y)
    cv2.remap(
        src_for_remap,
        state.map_x,
        state.map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
        dst=state.frame_buf,
    )

    if state.enable_atmosphere:
        _apply_atmosphere(state, phase, angle, breath_glow)

    return state.frame_buf.tobytes()


class Local25DEngine:
    """4C4G 纯本地 CPU 2.5D 渲染引擎（v3.5.1 双模生产版）。"""

    def __init__(
        self,
        *,
        media_processor: MediaProcessor | None = None,
        default_options: LocalRenderOptions | None = None,
        models_dir: Path | str | None = None,
    ) -> None:
        base_opts = default_options or LocalRenderOptions(models_dir=models_dir)
        resolved_models_dir = (
            base_opts.models_dir if base_opts.models_dir is not None else models_dir
        )
        if base_opts.models_dir is None and resolved_models_dir is not None:
            base_opts = LocalRenderOptions(
                fps=base_opts.fps,
                duration_sec=base_opts.duration_sec,
                max_image_side=base_opts.max_image_side,
                enable_matting=base_opts.enable_matting,
                motion_strength=base_opts.motion_strength,
                enable_atmosphere=base_opts.enable_atmosphere,
                ffmpeg_threads=base_opts.ffmpeg_threads,
                models_dir=resolved_models_dir,
            )
        self.models_dir: Path | str | None = resolved_models_dir
        self._default_options = base_opts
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
        if opts.models_dir is None and self.models_dir is not None:
            opts = LocalRenderOptions(
                fps=opts.fps,
                duration_sec=opts.duration_sec,
                max_image_side=opts.max_image_side,
                enable_matting=opts.enable_matting,
                motion_strength=opts.motion_strength,
                enable_atmosphere=opts.enable_atmosphere,
                ffmpeg_threads=opts.ffmpeg_threads,
                models_dir=self.models_dir,
            )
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
