"""4C4G 纯本地 CPU 2.5D Live2D 风格降级渲染引擎（v3 严格刚体保脸版）。

职责说明：
- 严禁依赖 `astrbot` 或 PyTorch 等重型框架，仅基于 `numpy` + `opencv-python-headless` + `Pillow`
  生成严格周期闭环（首尾无缝衔接）的平滑 2.5D 循环动效。
- 内存与并发红线：
  - 持有独立 `asyncio.Semaphore(1)` 串行门控；
  - 输入图像在 `asyncio.to_thread` 中按 `max_image_side` 等比缩放并向下对齐至偶数（>= 2）；
  - 全程采用 `float32` 预分配并复用 `map_x`/`map_y`/临时缓冲，禁止将 72 帧缓存入列表；
  - 逐帧通过 `asyncio.to_thread` 渲染并流式送入 `MediaProcessor`（FFmpeg `stdin`），
    720x720 72 帧峰值内存远低于 350MB。
- v3 零畸变保脸架构：
  - 彻底移除 Sobel 梯度乘子、`hair_flow_mask * 2.05` 放大、边界色差反相视差、
    Haar 眼部径向挤压、硬编码微笑位点拉扯与 GrabCut 切脸风险；
  - 人脸定位采用内存 `cv2.FileStorage` 加载 Haar 正脸级联，命中时外扩 `1.35x` 椭圆，
    未命中时采用保守上中大保护椭圆（`cx=0.50, cy=0.36, rx=0.28, ry=0.26`）构造
    `face_core_mask`；
  - 硬不变量：`face_core_mask` 内部所有非刚体形变权重（发梢摆动、胸肩呼吸）严格等于 `0.0`，
    且头部/上半身微倾采用全脸一致的精确纯刚体旋转 + 等比呼吸缩放 + 刚体悬浮微移
    （数学上为严格 2D 相似变换，零错切、零撕裂、零五官畸变）。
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
    enable_matting: bool = False  # 仅作签名兼容保留；v3 已禁用 GrabCut 防切脸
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
class _FaceBox:
    """检出的高置信度正脸矩形框。"""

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
    """单次渲染复用的预计算刚体保护掩码与预分配缓冲。"""

    image_rgb: np.ndarray
    width: int
    height: int
    total_frames: int
    motion: MotionPreset
    motion_strength: float
    enable_atmosphere: bool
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
    atmo_glow_mask: np.ndarray | None
    atmo_tint: np.ndarray
    particles: tuple[_Particle, ...]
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
    """高置信度正脸定位（仅用于确定硬保护椭圆；未命中时退回保守上中保护椭圆）。"""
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
    """构建人脸硬刚体保护核心与安全外围非刚体权重。

    返回 `(face_core_mask, nonrigid_mask, prot_cx, prot_cy, prot_rx, prot_ry, chin_y)`。
    硬不变量：`nonrigid_mask[face_core_mask > 0.5]` 严格等于 `0.0`。
    """
    if face is not None:
        prot_cx = face.cx
        prot_cy = face.cy
        prot_rx = max(4.0, face.w * 0.5 * 1.35)
        prot_ry = max(4.0, face.h * 0.5 * 1.35)
        chin_y = float(min(height - 1.0, face.y + face.h))
    else:
        # 未检出正脸（如 28° 歪头二次元立绘）：保守上中大保护椭圆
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
    # 硬不变量：脸部保护核心内严格零非刚体形变
    nonrigid_mask[face_core_mask > 0.5] = 0.0
    return face_core_mask, nonrigid_mask, prot_cx, prot_cy, prot_rx, prot_ry, chin_y


def _extract_particle_tint(image_rgb: np.ndarray) -> np.ndarray:
    """从图像最亮 8% 像素提取柔和主高光色并与白色混合。"""
    pixels_f = image_rgb.reshape(-1, 3).astype(np.float32)
    if pixels_f.shape[0] == 0:
        return np.array([1.0, 1.0, 1.0], dtype=np.float32)
    # 采样避免大图排序耗时
    if pixels_f.shape[0] > 4096:
        step = max(1, pixels_f.shape[0] // 4096)
        pixels_f = pixels_f[::step]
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
    """按 `(width, height, motion.value)` 确定性播种生成 18 颗严格避开保护脸区的微光粒子。"""
    digest = hashlib.blake2b(
        f"{width}x{height}:{motion.value}".encode("ascii"),
        digest_size=8,
    ).digest()
    rng = random.Random(int.from_bytes(digest, "big"))
    radius_scale = float(max(width, height)) / 720.0

    particles: list[_Particle] = []
    for _ in range(_PARTICLE_COUNT):
        x0 = rng.uniform(0.05 * width, 0.95 * width)
        y0 = rng.uniform(0.05 * height, 0.94 * height)
        for _attempt in range(24):
            cand_x = rng.uniform(0.05 * width, 0.95 * width)
            cand_y = rng.uniform(0.05 * height, 0.94 * height)
            dx_n = (cand_x - avoid_cx) / max(1.0, avoid_rx)
            dy_n = (cand_y - avoid_cy) / max(1.0, avoid_ry)
            if dx_n * dx_n + dy_n * dy_n >= 1.20:
                x0, y0 = cand_x, cand_y
                break

        radius = max(1.6, rng.uniform(2.2, 6.8) * radius_scale)
        amp_x = rng.uniform(0.010, 0.032) * width
        amp_y = rng.uniform(0.010, 0.034) * height
        freq_x = rng.choice((1, 2))
        freq_y = rng.choice((1, 2))
        phi_x = rng.uniform(0.0, 2.0 * math.pi)
        phi_y = rng.uniform(0.0, 2.0 * math.pi)
        base_alpha = rng.uniform(0.14, 0.30)
        tw_freq = rng.choice((1, 2))
        tw_phase = rng.uniform(0.0, 2.0 * math.pi)

        tone_jitter = rng.uniform(0.92, 1.06)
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
    """在工作线程中加载图像并预计算严格保脸刚体权重与复用缓冲。"""
    image_rgb = _load_and_prepare_image(input_path, options.max_image_side)
    height, width = image_rgb.shape[:2]

    xs = np.arange(width, dtype=np.float32)
    ys = np.arange(height, dtype=np.float32)
    base_x, base_y = np.meshgrid(xs, ys)

    # 1. 高置信度正脸定位（未命中退回保守上中保护椭圆）+ 硬保护掩码
    face = _detect_frontal_face(image_rgb)
    (
        face_core_mask,
        nonrigid_mask,
        prot_cx,
        prot_cy,
        prot_rx,
        prot_ry,
        chin_y,
    ) = _build_rigid_face_protection(width, height, face)

    # 2. 呼吸缩放锚点与刚体旋转枢轴（位于下巴下方，模拟自然颈肩倾摆）
    zoom_cx = float(width * 0.5)
    zoom_cy = float(height * 0.72)
    pivot_x = float(min(width - 1.0, max(0.0, prot_cx)))
    pivot_y = float(min(height - 1.0, max(chin_y, height * 0.52)))

    # 3. 上半身/全脸一致纯刚体权重：
    #    y <= chin_y 或 face_core_mask > 0.5 处严格等于 1.0（绝不在脸内产生角速度错切！），
    #    仅在下巴以下平滑衰减至底部。
    fade_start = max(chin_y, float(np.max(base_y[face_core_mask > 0.5])) + 1.0)
    fade_span = max(float(height) - fade_start, float(height) * 0.25)
    t_down = np.clip((base_y - np.float32(fade_start)) / np.float32(fade_span), 0.0, 1.0)
    t_down = t_down * t_down * (np.float32(3.0) - np.float32(2.0) * t_down)
    rigid_weight = (np.float32(1.0) - t_down).astype(np.float32)
    rigid_weight[base_y <= chin_y] = 1.0
    rigid_weight[face_core_mask > 0.5] = 1.0

    # 4. 严格下巴以下的胸肩呼吸权重（并乘 nonrigid_mask 保证脸核严格为零）
    chest_start = chin_y + 0.06 * height
    chest_ramp = np.clip(
        (base_y - np.float32(chest_start)) / np.float32(max(0.20 * height, 1.0)),
        0.0,
        1.0,
    ).astype(np.float32)
    chest_ramp = chest_ramp * chest_ramp * (np.float32(3.0) - np.float32(2.0) * chest_ramp)
    chest_weight = (chest_ramp * nonrigid_mask).astype(np.float32)
    chest_weight[face_core_mask > 0.5] = 0.0

    # 5. 严格外围发梢/衣摆低频摆动权重（移除 Sobel 梯度乘子与 *2.05 放大！）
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
    edge_fade = np.minimum(edge_x, edge_y)
    hair_weight = (nonrigid_mask * edge_fade).astype(np.float32)
    hair_weight[face_core_mask > 0.5] = 0.0

    yn = base_y / np.float32(max(float(height - 1), 1.0))
    hair_wave_y = (yn * np.float32(math.pi * 1.5)).astype(np.float32)

    # 6. 可选柔和氛围光效（smile 使用略暖光感，其余保持清透中性高光）
    atmo_glow_mask: np.ndarray | None = None
    atmo_tint = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    particles: tuple[_Particle, ...] = ()
    if options.enable_atmosphere:
        g_r2 = ((base_x - np.float32(prot_cx)) / np.float32(max(1.0, 0.48 * width))) ** 2 + (
            (base_y - np.float32(prot_cy)) / np.float32(max(1.0, 0.50 * height))
        ) ** 2
        glow_field = np.exp(-g_r2 * np.float32(1.05))
        atmo_glow_mask = (glow_field * np.float32(1.20) - np.float32(0.20)).astype(
            np.float32, copy=False
        )
        if motion == MotionPreset.SMILE:
            atmo_tint = np.array([1.06, 1.01, 0.94], dtype=np.float32)
        tint_rgb = _extract_particle_tint(image_rgb)
        particles = _build_particles(
            width,
            height,
            motion,
            tint_rgb,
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
        zoom_cx=zoom_cx,
        zoom_cy=zoom_cy,
        pivot_x=pivot_x,
        pivot_y=pivot_y,
        chin_y=chin_y,
        face=face,
        face_core_mask=face_core_mask,
        nonrigid_mask=nonrigid_mask,
        rigid_weight=rigid_weight,
        chest_weight=chest_weight,
        hair_weight=hair_weight,
        hair_wave_y=hair_wave_y,
        base_x=base_x,
        base_y=base_y,
        atmo_glow_mask=atmo_glow_mask,
        atmo_tint=atmo_tint,
        particles=particles,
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
    """返回 5 种严格闭环动作的纯刚体参数 `(zoom_delta, roll_deg, tx_norm, ty_norm, glow)`。

    符号约定（逆向映射）：
    - `zoom_delta > 0`: 轻柔推近放大（呼吸吸气/wink 靠近）；
    - `tx_norm > 0`: 内容向右轻移（`map_x -= tx_px`）；
    - `ty_norm > 0`: 内容向下轻移（`map_y -= ty_px`，如柔和点头）。
    """
    angle = 2.0 * math.pi * phase
    sin1 = math.sin(angle)
    cos1 = math.cos(angle)
    sin2 = math.sin(2.0 * angle)
    breath01 = 0.5 * (1.0 - cos1)

    if motion == MotionPreset.IDLE:
        return (
            0.0045 * sin1,
            0.60 * sin2,
            0.0022 * sin1,
            0.0028 * math.sin(angle),
            breath01,
        )
    if motion == MotionPreset.BLINK:
        dip1 = _smooth_bump(phase, center=0.25, half_width=0.11)
        dip2 = _smooth_bump(phase, center=0.68, half_width=0.11)
        dip = max(dip1, dip2)
        return (
            0.0040 * sin1,
            0.50 * sin1,
            0.0014 * sin1,
            0.0055 * dip,
            breath01 * 0.85,
        )
    if motion == MotionPreset.SMILE:
        lift = breath01
        return (
            0.0065 * lift,
            0.95 * sin1,
            0.0018 * sin1,
            -0.0068 * lift,
            lift,
        )
    if motion == MotionPreset.NOD:
        n1 = _smooth_bump(phase, center=0.26, half_width=0.15)
        n2 = _smooth_bump(phase, center=0.64, half_width=0.16)
        nod_wave = 0.85 * n1 + 1.0 * n2
        return (
            0.0050 * nod_wave,
            0.45 * sin2,
            0.0010 * sin1,
            0.0110 * nod_wave,
            0.5 * nod_wave,
        )
    # MotionPreset.WINK
    wink_pulse = _smooth_bump(phase, center=0.45, half_width=0.24)
    return (
        0.0068 * wink_pulse,
        -1.80 * wink_pulse,
        0.0040 * wink_pulse,
        0.0020 * wink_pulse,
        0.35 + 0.65 * wink_pulse,
    )


def _apply_atmosphere(state: _RenderState, angle: float, breath_glow: float) -> None:
    """在 `state.frame_buf` 原地叠加柔和光影呼吸与避开脸区的闭合循环微光粒子。"""
    if state.atmo_glow_mask is not None and breath_glow > 1e-5:
        gain = np.float32(0.036 * breath_glow)
        for ch in range(3):
            channel = state.frame_buf[:, :, ch]
            ch_gain = gain * state.atmo_tint[ch]
            np.multiply(state.atmo_glow_mask, ch_gain, out=state.tmp_buf)
            base_shift = state.atmo_tint[ch] * np.float32(0.015 * breath_glow) + np.float32(1.0)
            np.add(state.tmp_buf, base_shift, out=state.tmp_buf)
            np.multiply(channel, state.tmp_buf, out=state.tmp_buf2)
            np.clip(state.tmp_buf2, 0.0, 255.0, out=state.tmp_buf2)
            np.copyto(channel, state.tmp_buf2, casting="unsafe")

    h, w = state.height, state.width
    for p in state.particles:
        tw_sin = math.sin(p.tw_freq * angle + p.tw_phase)
        alpha = p.base_alpha * (0.20 + 0.80 * (tw_sin * tw_sin))
        if alpha <= 0.015:
            continue

        px = p.x0 + p.amp_x * math.sin(p.freq_x * angle + p.phi_x)
        py = p.y0 + p.amp_y * math.cos(p.freq_y * angle + p.phi_y)
        pad = p.radius * 2.5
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
        screened = dst + patch_alpha * (np.float32(1.0) - dst) * p.color_rgb[None, None, :]
        np.clip(screened * np.float32(255.0), 0.0, 255.0, out=screened)
        np.copyto(roi, screened, casting="unsafe")


def _compute_frame_maps(state: _RenderState, frame_idx: int) -> tuple[float, float]:
    """填充 `state.map_x` 与 `state.map_y`，返回 `(angle, breath_glow)`。

    数学保证：在 `face_core_mask > 0.5` 内，`rigid_weight == 1.0` 且
    `chest_weight == hair_weight == 0.0`，因此映射严格等价于纯 2D 相似变换
    （各向同性呼吸缩放 + 精确纯刚体旋转 + 纯刚体平移），绝无五官错切与撕裂。
    """
    phase = (frame_idx % state.total_frames) / float(state.total_frames)
    angle = 2.0 * math.pi * phase
    strength = state.motion_strength

    zoom_delta, roll_deg, tx_norm, ty_norm, breath_glow = _sample_local_motion_params(
        state.motion, phase
    )

    # 1. 安全 Overscan + 全图纯刚体等比微呼吸缩放（±0.4%~0.7% @ strength=1.0）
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

    # 2. 全脸一致的精确纯刚体旋转（脸内 rigid_weight 恒为 1.0，零角速度错切）
    roll_rad = math.radians(roll_deg * min(1.5, strength))
    if abs(roll_rad) > 1e-6:
        px = np.float32(state.pivot_x)
        py = np.float32(state.pivot_y)
        np.subtract(state.map_x, px, out=state.tmp_buf)  # dx
        np.subtract(state.map_y, py, out=state.tmp_buf2)  # dy
        np.multiply(state.rigid_weight, np.float32(roll_rad), out=state.tmp_buf3)  # theta
        cos_a = np.cos(state.tmp_buf3)
        sin_a = np.sin(state.tmp_buf3)
        # map_x = px + cos(theta)*dx - sin(theta)*dy
        # map_y = py + sin(theta)*dx + cos(theta)*dy
        np.multiply(cos_a, state.tmp_buf, out=state.map_x)
        np.multiply(sin_a, state.tmp_buf2, out=state.tmp_buf3)
        np.subtract(state.map_x, state.tmp_buf3, out=state.map_x)
        np.add(state.map_x, px, out=state.map_x)

        np.multiply(sin_a, state.tmp_buf, out=state.map_y)
        np.multiply(cos_a, state.tmp_buf2, out=state.tmp_buf3)
        np.add(state.map_y, state.tmp_buf3, out=state.map_y)
        np.add(state.map_y, py, out=state.map_y)

    # 3. 纯刚体悬浮微移 / 柔和点头平移（逆向映射取负号）
    tx_px = np.float32(-tx_norm * strength * state.width)
    ty_px = np.float32(-ty_norm * strength * state.height)
    if abs(float(tx_px)) > 1e-6:
        np.multiply(state.rigid_weight, tx_px, out=state.tmp_buf)
        np.add(state.map_x, state.tmp_buf, out=state.map_x)
    if abs(float(ty_px)) > 1e-6:
        np.multiply(state.rigid_weight, ty_px, out=state.tmp_buf)
        np.add(state.map_y, state.tmp_buf, out=state.map_y)

    # 4. 严格下巴以下的胸肩呼吸（<= 2.0 px @ 720p, strength=1.0；脸核内严格 0.0）
    chest_amp_y = min(2.0, 0.00275 * state.height) * strength
    chest_dy = np.float32(chest_amp_y * math.sin(angle))
    np.multiply(state.chest_weight, chest_dy, out=state.tmp_buf)
    np.add(state.map_y, state.tmp_buf, out=state.map_y)

    # 5. 严格外围发梢/衣摆低频单波微摆（<= 2.5 px @ 720p, strength=1.0；脸核内严格 0.0）
    hair_amp_x = min(2.5, 0.0034 * state.width) * strength
    hair_amp_y = hair_amp_x * 0.25
    lag_angle = angle - 0.50
    cos_lag = np.float32(math.cos(lag_angle))
    sin_lag = np.float32(math.sin(lag_angle))
    # sin(wave_y + lag) = sin(wave_y)*cos(lag) + cos(wave_y)*sin(lag)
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
    angle, breath_glow = _compute_frame_maps(state, frame_idx)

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

    if state.enable_atmosphere:
        _apply_atmosphere(state, angle, breath_glow)

    return state.frame_buf.tobytes()


class Local25DEngine:
    """4C4G 纯本地 CPU 2.5D 降级渲染引擎（v3 严格刚体保脸版）。"""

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
