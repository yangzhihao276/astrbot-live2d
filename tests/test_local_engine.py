"""Wave 2 单测：`Local25DEngine` 4C4G 纯 CPU 2.5D 渲染引擎、非阻塞、峰值内存与降级集成。"""

from __future__ import annotations

import asyncio
import io
import time
import tracemalloc
from collections.abc import AsyncIterable, Iterable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from PIL import Image

from core.config import PluginConfig
from core.local_engine import (
    Local25DEngine,
    LocalRenderOptions,
    _compute_frame_maps,
    _detect_frontal_face,
    _prepare_render_state,
)
from core.media_utils import MediaProcessor, TempStorageCleaner
from core.models import EngineKind, MotionPreset, OutputFormat
from core.queue_manager import QueueManager


class RecordingMediaProcessor(MediaProcessor):
    """捕获流式编码参数的测试替身（不依赖本机 FFmpeg，且绝不缓存全部帧）。"""

    def __init__(
        self,
        *,
        delay_per_frame_sec: float = 0.0,
        keep_boundary_frames: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.delay_per_frame_sec = delay_per_frame_sec
        self.keep_boundary_frames = keep_boundary_frames
        self.calls: list[dict[str, Any]] = []
        self.active = 0
        self.max_concurrent = 0

    async def _consume(
        self,
        fmt: str,
        frames: Iterable[bytes | Any] | AsyncIterable[bytes | Any],
        output_path: Path | str,
        *,
        width: int,
        height: int,
        fps: int,
        ffmpeg_threads: int | None,
    ) -> Path:
        self.active += 1
        self.max_concurrent = max(self.max_concurrent, self.active)
        expected_bytes = width * height * 3
        count = 0
        first_frame: bytes | None = None
        last_frame: bytes | None = None
        mid_frame: bytes | None = None
        try:
            async for frame in _to_async_iter(frames):
                raw = bytes(frame)
                assert len(raw) == expected_bytes
                if self.keep_boundary_frames:
                    if count == 0:
                        first_frame = raw
                    if count == 35:
                        mid_frame = raw
                    last_frame = raw
                count += 1
                if self.delay_per_frame_sec > 0:
                    await asyncio.sleep(self.delay_per_frame_sec)

            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"mock-" + fmt.encode("ascii"))
            self.calls.append(
                {
                    "format": fmt,
                    "output_path": out,
                    "width": width,
                    "height": height,
                    "fps": fps,
                    "ffmpeg_threads": ffmpeg_threads,
                    "frame_count": count,
                    "first_frame": first_frame,
                    "mid_frame": mid_frame,
                    "last_frame": last_frame,
                }
            )
            return out
        finally:
            self.active -= 1

    async def encode_mp4_from_frames(
        self,
        frames: Iterable[bytes | Any] | AsyncIterable[bytes | Any],
        output_path: Path | str,
        *,
        width: int,
        height: int,
        fps: int = 24,
        timeout_sec: float = 60.0,
        ffmpeg_threads: int | None = None,
    ) -> Path:
        del timeout_sec
        return await self._consume(
            "mp4",
            frames,
            output_path,
            width=width,
            height=height,
            fps=fps,
            ffmpeg_threads=ffmpeg_threads,
        )

    async def encode_gif_from_frames(
        self,
        frames: Iterable[bytes | Any] | AsyncIterable[bytes | Any],
        output_path: Path | str,
        *,
        width: int,
        height: int,
        fps: int = 24,
        timeout_sec: float = 60.0,
        ffmpeg_threads: int | None = None,
    ) -> Path:
        del timeout_sec
        return await self._consume(
            "gif",
            frames,
            output_path,
            width=width,
            height=height,
            fps=fps,
            ffmpeg_threads=ffmpeg_threads,
        )


async def _to_async_iter(frames: Iterable[Any] | AsyncIterable[Any]):
    if isinstance(frames, AsyncIterable):
        async for item in frames:
            yield item
    else:
        for item in frames:
            yield item


def _save_synthetic_portrait(path: Path, width: int = 320, height: int = 320) -> Path:
    """生成带背景纹理、肩部轮廓与正脸特征的合成人像图。"""
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    # 渐变背景
    y_grad = np.linspace(30, 90, height, dtype=np.uint8)[:, None]
    x_grad = np.linspace(50, 140, width, dtype=np.uint8)[None, :]
    canvas[:, :, 0] = x_grad
    canvas[:, :, 1] = y_grad
    canvas[:, :, 2] = 160

    cx, cy = width // 2, int(height * 0.44)
    # 头发/肩部
    cv2.ellipse(
        canvas,
        (cx, int(height * 0.88)),
        (int(width * 0.34), int(height * 0.24)),
        0,
        0,
        360,
        (70, 90, 150),
        -1,
    )
    cv2.ellipse(
        canvas,
        (cx, cy),
        (int(width * 0.25), int(height * 0.30)),
        0,
        0,
        360,
        (55, 45, 70),
        -1,
    )
    # 脸部
    cv2.ellipse(
        canvas,
        (cx, cy),
        (int(width * 0.19), int(height * 0.23)),
        0,
        0,
        360,
        (242, 214, 196),
        -1,
    )
    # 双眼与眉毛
    eye_dx = int(width * 0.07)
    eye_y = cy - int(height * 0.03)
    for sx in (-1, 1):
        ex = cx + sx * eye_dx
        cv2.line(canvas, (ex - 16, eye_y - 18), (ex + 16, eye_y - 18), (45, 35, 40), 4)
        cv2.ellipse(canvas, (ex, eye_y), (16, 10), 0, 0, 360, (255, 255, 255), -1)
        cv2.circle(canvas, (ex, eye_y), 7, (35, 40, 80), -1)
    # 鼻子与嘴唇
    cv2.line(canvas, (cx, cy + 4), (cx - 4, cy + 26), (200, 165, 145), 3)
    cv2.ellipse(canvas, (cx, cy + int(height * 0.09)), (18, 7), 0, 0, 180, (200, 110, 120), 3)

    Image.fromarray(canvas).save(path, format="PNG")
    return path


def _save_non_frontal_background(path: Path, width: int = 320, height: int = 320) -> Path:
    """生成无正脸的渐变与色块图（模拟背影/过肩侧颜/静物场景）。"""
    yy, xx = np.mgrid[0:height, 0:width]
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[:, :, 0] = (xx * 255 // max(1, width - 1)).astype(np.uint8)
    arr[:, :, 1] = (yy * 255 // max(1, height - 1)).astype(np.uint8)
    arr[:, :, 2] = 120
    # 侧边矩形干扰物
    cv2.rectangle(arr, (10, 10), (width // 3, height - 20), (40, 60, 80), -1)
    Image.fromarray(arr).save(path, format="PNG")
    return path


def _mean_abs_diff(a: bytes, b: bytes) -> float:
    arr_a = np.frombuffer(a, dtype=np.uint8).astype(np.float32)
    arr_b = np.frombuffer(b, dtype=np.uint8).astype(np.float32)
    return float(np.mean(np.abs(arr_a - arr_b)))


def test_local_render_options_validation() -> None:
    opts = LocalRenderOptions()
    assert opts.fps == 24
    assert opts.duration_sec == 3.0
    assert opts.max_image_side == 720
    assert opts.enable_matting is False
    assert opts.motion_strength == pytest.approx(1.0)
    assert opts.enable_atmosphere is True
    assert opts.ffmpeg_threads == 2
    assert opts.total_frames == 72

    with pytest.raises(ValueError):
        LocalRenderOptions(fps=0)
    with pytest.raises(ValueError):
        LocalRenderOptions(duration_sec=0)
    with pytest.raises(ValueError):
        LocalRenderOptions(max_image_side=1)
    with pytest.raises(ValueError):
        LocalRenderOptions(motion_strength=0.39)
    with pytest.raises(ValueError):
        LocalRenderOptions(motion_strength=2.01)
    with pytest.raises(ValueError):
        LocalRenderOptions(motion_strength=float("nan"))
    with pytest.raises(ValueError):
        LocalRenderOptions(motion_strength=float("inf"))
    with pytest.raises(ValueError):
        LocalRenderOptions(motion_strength=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        LocalRenderOptions(enable_atmosphere="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        LocalRenderOptions(ffmpeg_threads=3)
    with pytest.raises(ValueError):
        LocalRenderOptions(ffmpeg_threads=0)


@pytest.mark.parametrize(
    "motion,output_format",
    [
        (MotionPreset.IDLE, OutputFormat.MP4),
        (MotionPreset.BLINK, OutputFormat.MP4),
        (MotionPreset.SMILE, OutputFormat.MP4),
        (MotionPreset.NOD, OutputFormat.MP4),
        (MotionPreset.WINK, OutputFormat.GIF),
    ],
)
async def test_all_five_motions_loop_and_format_routing(
    tmp_path: Path,
    motion: MotionPreset,
    output_format: OutputFormat,
) -> None:
    src = _save_synthetic_portrait(tmp_path / "portrait.png", 256, 256)
    out = tmp_path / f"out_{motion.value}.{output_format.value}"
    recorder = RecordingMediaProcessor(keep_boundary_frames=True)
    engine = Local25DEngine(media_processor=recorder)

    rendered = await engine.render(
        src,
        out,
        motion=motion,
        output_format=output_format,
    )

    assert rendered == out and out.is_file()
    assert len(recorder.calls) == 1
    call = recorder.calls[0]
    assert call["format"] == output_format.value
    assert call["frame_count"] == 72
    assert call["width"] == 256 and call["height"] == 256
    assert call["ffmpeg_threads"] == 2

    # Frames should visibly move around mid-cycle and loop smoothly back near frame 0.
    mid_diff = _mean_abs_diff(call["first_frame"], call["mid_frame"])
    loop_diff = _mean_abs_diff(call["first_frame"], call["last_frame"])
    assert mid_diff > 0.05, f"Expected visible motion for {motion.value}, got diff={mid_diff}"
    assert loop_diff < mid_diff or loop_diff < 1.5, (
        f"Expected smooth loop closure for {motion.value}: "
        f"loop_diff={loop_diff}, mid_diff={mid_diff}"
    )


async def test_non_frontal_image_graceful_fallback_without_error(tmp_path: Path) -> None:
    src = _save_non_frontal_background(tmp_path / "side_or_bg.png", 240, 240)
    img_rgb = np.asarray(Image.open(src).convert("RGB"))
    assert _detect_frontal_face(img_rgb) is None

    recorder = RecordingMediaProcessor()
    engine = Local25DEngine(media_processor=recorder)
    for motion in (MotionPreset.IDLE, MotionPreset.BLINK, MotionPreset.WINK):
        out = tmp_path / f"bg_{motion.value}.mp4"
        await engine.render(src, out, motion=motion, output_format=OutputFormat.MP4)
        assert out.is_file()
    assert len(recorder.calls) == 3


async def test_enable_matting_branch_and_odd_resize(tmp_path: Path) -> None:
    src = _save_synthetic_portrait(tmp_path / "odd_big.png", 721, 503)
    recorder = RecordingMediaProcessor()
    engine = Local25DEngine(media_processor=recorder)
    opts = LocalRenderOptions(
        fps=12,
        duration_sec=1.0,
        max_image_side=720,
        enable_matting=True,
        ffmpeg_threads=2,
    )
    out = tmp_path / "matted.mp4"
    await engine.render(src, out, motion=MotionPreset.NOD, options=opts)

    call = recorder.calls[0]
    assert call["width"] <= 720 and call["height"] <= 720
    assert call["width"] % 2 == 0 and call["height"] % 2 == 0
    assert call["width"] == 720 and call["height"] == 502
    assert call["frame_count"] == 12


async def test_semaphore_serializes_concurrent_renders(tmp_path: Path) -> None:
    src = _save_synthetic_portrait(tmp_path / "portrait.png", 160, 160)
    recorder = RecordingMediaProcessor(delay_per_frame_sec=0.005)
    engine = Local25DEngine(media_processor=recorder)
    opts = LocalRenderOptions(fps=6, duration_sec=1.0)

    await asyncio.gather(
        engine.render(src, tmp_path / "r1.mp4", options=opts),
        engine.render(src, tmp_path / "r2.mp4", options=opts),
    )

    assert len(recorder.calls) == 2
    assert recorder.max_concurrent == 1


async def test_720p_72frames_non_blocking_event_loop_and_peak_memory(tmp_path: Path) -> None:
    src = _save_synthetic_portrait(tmp_path / "full_720.png", 720, 720)
    recorder = RecordingMediaProcessor()
    engine = Local25DEngine(media_processor=recorder)
    opts = LocalRenderOptions(fps=24, duration_sec=3.0, max_image_side=720)

    stop = asyncio.Event()
    ticks = 0
    max_lag_ms = 0.0

    async def heartbeat() -> None:
        nonlocal ticks, max_lag_ms
        interval = 0.015
        while not stop.is_set():
            t0 = time.perf_counter()
            await asyncio.sleep(interval)
            lag_ms = max(0.0, (time.perf_counter() - t0 - interval) * 1000.0)
            ticks += 1
            if lag_ms > max_lag_ms:
                max_lag_ms = lag_ms

    hb_task = asyncio.create_task(heartbeat())
    tracemalloc.start()
    try:
        t_start = time.perf_counter()
        await engine.render(
            src,
            tmp_path / "full_720.mp4",
            motion=MotionPreset.IDLE,
            output_format=OutputFormat.MP4,
            options=opts,
        )
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
        stop.set()
        await hb_task

    peak_mb = peak_bytes / (1024.0 * 1024.0)
    print(
        f"[BENCH 720x720x72] elapsed={elapsed_ms:.1f}ms, "
        f"tracemalloc_peak={peak_mb:.2f}MB, ticks={ticks}, max_lag={max_lag_ms:.2f}ms"
    )

    assert recorder.calls[0]["frame_count"] == 72
    assert recorder.calls[0]["width"] == 720 and recorder.calls[0]["height"] == 720
    assert peak_mb < 350.0, f"Peak memory exceeded 350MB budget: {peak_mb:.2f}MB"
    assert ticks >= 2, f"Event loop heartbeat barely ran during render: ticks={ticks}"
    assert max_lag_ms < 250.0, f"Event loop blocked too long: max_lag_ms={max_lag_ms:.2f}ms"


async def test_motion_strength_scales_visible_displacement(tmp_path: Path) -> None:
    src = _save_synthetic_portrait(tmp_path / "portrait_strength.png", 256, 256)
    rec_low = RecordingMediaProcessor(keep_boundary_frames=True)
    rec_default = RecordingMediaProcessor(keep_boundary_frames=True)
    rec_high = RecordingMediaProcessor(keep_boundary_frames=True)
    eng_low = Local25DEngine(media_processor=rec_low)
    eng_default = Local25DEngine(media_processor=rec_default)
    eng_high = Local25DEngine(media_processor=rec_high)

    await eng_low.render(
        src,
        tmp_path / "low.mp4",
        motion=MotionPreset.IDLE,
        options=LocalRenderOptions(motion_strength=0.5, enable_atmosphere=False),
    )
    await eng_default.render(
        src,
        tmp_path / "default.mp4",
        motion=MotionPreset.IDLE,
        options=LocalRenderOptions(motion_strength=1.0, enable_atmosphere=False),
    )
    await eng_high.render(
        src,
        tmp_path / "high.mp4",
        motion=MotionPreset.IDLE,
        options=LocalRenderOptions(motion_strength=1.5, enable_atmosphere=False),
    )

    diff_low = _mean_abs_diff(rec_low.calls[0]["first_frame"], rec_low.calls[0]["mid_frame"])
    diff_default = _mean_abs_diff(
        rec_default.calls[0]["first_frame"], rec_default.calls[0]["mid_frame"]
    )
    diff_high = _mean_abs_diff(rec_high.calls[0]["first_frame"], rec_high.calls[0]["mid_frame"])
    assert diff_default > diff_low
    assert diff_high > diff_default * 1.15


async def test_atmosphere_toggle_and_loop_closure(tmp_path: Path) -> None:
    src = _save_synthetic_portrait(tmp_path / "portrait_atmo.png", 256, 256)
    rec_on = RecordingMediaProcessor(keep_boundary_frames=True)
    rec_off = RecordingMediaProcessor(keep_boundary_frames=True)
    eng_on = Local25DEngine(media_processor=rec_on)
    eng_off = Local25DEngine(media_processor=rec_off)

    await eng_on.render(
        src,
        tmp_path / "atmo_on.mp4",
        motion=MotionPreset.IDLE,
        options=LocalRenderOptions(enable_atmosphere=True),
    )
    await eng_off.render(
        src,
        tmp_path / "atmo_off.mp4",
        motion=MotionPreset.IDLE,
        options=LocalRenderOptions(enable_atmosphere=False),
    )

    mid_diff_on_off = _mean_abs_diff(rec_on.calls[0]["mid_frame"], rec_off.calls[0]["mid_frame"])
    loop_diff_on = _mean_abs_diff(rec_on.calls[0]["first_frame"], rec_on.calls[0]["last_frame"])
    mid_diff_on = _mean_abs_diff(rec_on.calls[0]["first_frame"], rec_on.calls[0]["mid_frame"])
    assert mid_diff_on_off > 0.25
    assert loop_diff_on < mid_diff_on


def _save_anime_contrast_sample(
    path: Path,
    *,
    bg_color: tuple[int, int, int],
    width: int = 320,
    height: int = 320,
) -> Path:
    """生成浅色脸颊 + 深色五官的合成二次元立绘（可切换浅/深背景测试反相视差撕裂）。"""
    canvas = np.full((height, width, 3), bg_color, dtype=np.uint8)
    cx, cy = width // 2, int(height * 0.38)
    # 外围长发与肩部衣领
    cv2.ellipse(
        canvas,
        (cx, int(height * 0.88)),
        (int(width * 0.34), int(height * 0.24)),
        0,
        0,
        360,
        (70, 95, 165),
        -1,
    )
    cv2.ellipse(
        canvas,
        (cx, cy + 12),
        (int(width * 0.27), int(height * 0.34)),
        0,
        0,
        360,
        (48, 42, 68),
        -1,
    )
    # 浅色脸颊
    cv2.ellipse(
        canvas,
        (cx, cy),
        (int(width * 0.17), int(height * 0.20)),
        0,
        0,
        360,
        (250, 232, 220),
        -1,
    )
    # 高对比深色五官（旧版 Sobel 梯度乘子与反相视差会在此处产生最严重撕裂）
    eye_dx = int(width * 0.065)
    eye_y = cy - int(height * 0.02)
    for sx in (-1, 1):
        ex = cx + sx * eye_dx
        cv2.ellipse(canvas, (ex, eye_y), (14, 12), 0, 0, 360, (24, 24, 38), -1)
        cv2.circle(canvas, (ex - 4, eye_y - 3), 3, (255, 255, 255), -1)
    cv2.ellipse(canvas, (cx, cy + int(height * 0.085)), (10, 4), 0, 0, 180, (120, 60, 70), 2)
    Image.fromarray(canvas).save(path, format="PNG")
    return path


@pytest.mark.parametrize(
    "bg_color",
    [
        (242, 246, 252),  # 浅色背景 + 浅色人脸 + 深色五官
        (26, 30, 44),     # 深色背景 + 浅色人脸 + 深色五官
    ],
)
@pytest.mark.parametrize(
    "motion",
    [
        MotionPreset.IDLE,
        MotionPreset.BLINK,
        MotionPreset.SMILE,
        MotionPreset.NOD,
        MotionPreset.WINK,
    ],
)
def test_rigid_face_protection_zero_shear_and_tearing(
    tmp_path: Path,
    bg_color: tuple[int, int, int],
    motion: MotionPreset,
) -> None:
    """硬保证：浅/深背景及 5 种动作下，脸部保护核心内严格为纯 2D 相似变换（零错切/撕裂）。"""
    tag = "light" if bg_color[0] > 128 else "dark"
    src = _save_anime_contrast_sample(
        tmp_path / f"anime_{tag}.png", bg_color=bg_color, width=280, height=280
    )
    opts = LocalRenderOptions(fps=12, duration_sec=2.0, enable_atmosphere=False)
    state = _prepare_render_state(src, motion, opts)

    # 非刚体权重在 face_core_mask 内严格为 0.0；刚体权重严格恒为 1.0
    core = state.face_core_mask > 0.5
    assert bool(np.any(core))
    assert float(np.max(state.nonrigid_mask[core])) == 0.0
    assert float(np.max(state.chest_weight[core])) == 0.0
    assert float(np.max(state.hair_weight[core])) == 0.0
    assert float(np.min(state.rigid_weight[core])) == 1.0
    assert float(np.max(state.rigid_weight[core])) == 1.0

    # 验证映射场在 face_core_mask 内符合精确 2D 相似变换 (误差 < 1e-3 px)
    ys, xs = np.nonzero(core)
    xs_f = xs.astype(np.float64)
    ys_f = ys.astype(np.float64)
    design = np.zeros((2 * len(xs_f), 4), dtype=np.float64)
    design[: len(xs_f), 0] = xs_f
    design[: len(xs_f), 1] = -ys_f
    design[: len(xs_f), 2] = 1.0
    design[len(xs_f) :, 0] = ys_f
    design[len(xs_f) :, 1] = xs_f
    design[len(xs_f) :, 3] = 1.0

    for frame_idx in (0, 5, 11, 17, 23):
        _compute_frame_maps(state, frame_idx)
        mx = state.map_x[core].astype(np.float64)
        my = state.map_y[core].astype(np.float64)
        rhs = np.concatenate([mx, my])
        params, _, _, _ = np.linalg.lstsq(design, rhs, rcond=None)
        pred = design @ params
        max_residual = float(np.max(np.abs(rhs - pred)))
        assert max_residual < 1e-3, (
            f"Non-rigid distortion detected inside face_core_mask "
            f"(bg={tag}, motion={motion.value}, frame={frame_idx}): residual={max_residual:.6f}px"
        )


@pytest.mark.parametrize(
    ("enable_matting", "motion_strength"),
    [
        (True, 1.0),
        (True, 2.0),
        (False, 2.0),
    ],
)
def test_matting_and_max_strength_keep_positive_jacobian(
    tmp_path: Path,
    enable_matting: bool,
    motion_strength: float,
) -> None:
    """回归保护：enable_matting=True 与满档 motion_strength=2.0 下映射场不得出现局部折叠。"""
    src = _save_synthetic_portrait(tmp_path / "portrait_jac.png", 320, 240)
    opts = LocalRenderOptions(
        fps=12,
        duration_sec=2.0,
        enable_matting=enable_matting,
        motion_strength=motion_strength,
        enable_atmosphere=False,
    )
    state = _prepare_render_state(src, MotionPreset.WINK, opts)

    min_det = float("inf")
    for frame_idx in range(state.total_frames):
        _compute_frame_maps(state, frame_idx)
        dmx_dy, dmx_dx = np.gradient(state.map_x)
        dmy_dy, dmy_dx = np.gradient(state.map_y)
        det = dmx_dx * dmy_dy - dmx_dy * dmy_dx
        min_det = min(min_det, float(det.min()))

    assert min_det > 0.0, (
        f"Detected local folding (det={min_det:.4f}) for "
        f"enable_matting={enable_matting}, motion_strength={motion_strength}"
    )
    if motion_strength <= 1.0:
        assert min_det > 0.5, f"Expected smooth Jacobian > 0.5, got {min_det:.4f}"


async def test_queue_manager_fallback_integration_with_real_local_engine(tmp_path: Path) -> None:
    src = _save_synthetic_portrait(tmp_path / "input.png", 256, 256)
    buf = io.BytesIO()
    Image.open(src).save(buf, format="PNG")

    config = PluginConfig.from_dict(
        {
            "worker_token": "test-worker-token-unit-only",
            "enable_local_fallback": True,
            "max_image_side": 720,
            "local_enable_matting": False,
            "ffmpeg_threads": 2,
            "user_cooldown_sec": 0,
            "daily_limit_per_user": 0,
        }
    )
    storage = TempStorageCleaner(tmp_path / "storage", ttl_sec=600)
    recorder = RecordingMediaProcessor()
    engine = Local25DEngine(media_processor=recorder)
    qm = QueueManager(config, storage, local_engine=engine, media_processor=recorder)

    # No worker heartbeat -> offline fallback to real Local25DEngine
    result = await qm.submit_task(
        user_id="unit-user",
        image_bytes=buf.getvalue(),
        motion=MotionPreset.SMILE,
        output_format=OutputFormat.MP4,
    )

    assert result.engine == EngineKind.LOCAL_25D
    assert result.fallback_reason == "worker_offline"
    assert result.output_format == OutputFormat.MP4
    assert Path(result.file_path).is_file()
    assert len(recorder.calls) == 1
    assert recorder.calls[0]["frame_count"] == 72


def test_local_render_options_models_dir_validation(tmp_path: Path) -> None:
    assert LocalRenderOptions(models_dir=None).models_dir is None
    assert LocalRenderOptions(models_dir=str(tmp_path)).models_dir == str(tmp_path)
    assert LocalRenderOptions(models_dir=tmp_path).models_dir == tmp_path
    with pytest.raises(ValueError, match="models_dir"):
        LocalRenderOptions(models_dir=12345)  # type: ignore[arg-type]


def _save_anime_with_bangs_sample(path: Path, width: int = 360, height: int = 360) -> Path:
    """构造带银发前刘海遮挡上眼角、暖深睫毛与晶瞳的合成二次元立绘。"""
    canvas = np.full((height, width, 3), (38, 42, 66), dtype=np.uint8)
    # 头发背景与肩部
    cv2.ellipse(canvas, (180, 325), (120, 90), 0, 0, 360, (70, 90, 145), -1)
    cv2.ellipse(canvas, (180, 155), (102, 122), 0, 0, 360, (208, 214, 228), -1)
    # 温暖肤色脸部
    cv2.ellipse(canvas, (180, 165), (72, 82), 0, 0, 360, (248, 224, 206), -1)
    # 清晰双眼：左眼 (148, 154)，右眼 (212, 154)
    for ex in (148, 212):
        # 眼白
        cv2.ellipse(canvas, (ex, 154), (20, 14), 0, 0, 360, (250, 248, 250), -1)
        # 晶瞳
        cv2.circle(canvas, (ex, 156), 10, (58, 92, 168), -1)
        cv2.circle(canvas, (ex, 156), 5, (28, 38, 86), -1)
        cv2.circle(canvas, (ex - 4, 151), 3, (255, 255, 255), -1)
        # 暖深酒棕上睫毛弧线
        cv2.ellipse(canvas, (ex, 150), (21, 9), 0, 190, 350, (68, 38, 40), 4)
    # 从上方边缘垂入左眼左上部的银色前刘海（必须受 Z=+10 保护）
    bangs_poly = np.array(
        [[110, 60], [160, 60], [150, 148], [136, 158], [128, 146]], dtype=np.int32
    )
    cv2.fillPoly(canvas, [bangs_poly], (212, 218, 232))
    # 右侧头顶发冠银发
    crown_poly = np.array([[160, 60], [260, 60], [248, 125], [166, 120]], dtype=np.int32)
    cv2.fillPoly(canvas, [crown_poly], (210, 216, 230))
    # 嘴角
    cv2.ellipse(canvas, (180, 206), (12, 4), 0, 0, 180, (165, 92, 95), 2)
    Image.fromarray(canvas).save(path, format="PNG")
    return path


def _make_mock_anime_det(*, occluded_left: bool = False) -> Any:
    from core.anime_detector import AnimeBox, AnimeDetectionResult, AnimeEyeDetection

    face = AnimeBox(108.0, 82.0, 252.0, 248.0, 0.96)
    left_eye = AnimeEyeDetection(
        box=AnimeBox(128.0, 140.0, 168.0, 168.0, 0.93),
        occluded=occluded_left,
    )
    right_eye = AnimeEyeDetection(
        box=AnimeBox(192.0, 140.0, 232.0, 168.0, 0.94),
        occluded=False,
    )
    return AnimeDetectionResult(
        face=face,
        eyes=(left_eye, right_eye),
        theta_rad=0.0,
        eye_mode="two_eye_occluded" if occluded_left else "two_eye",
    )


@pytest.mark.parametrize(
    "motion",
    [
        MotionPreset.IDLE,
        MotionPreset.BLINK,
        MotionPreset.SMILE,
        MotionPreset.NOD,
        MotionPreset.WINK,
    ],
)
def test_anime_v351_presets_jacobian_oob_and_loop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    motion: MotionPreset,
) -> None:
    import core.local_engine as le

    src = _save_anime_with_bangs_sample(tmp_path / "anime_v351.png")
    monkeypatch.setattr(le, "detect_anime_face_and_eyes", lambda *_a, **_kw: _make_mock_anime_det())

    for strength, min_det_req in ((1.0, 0.80), (2.0, 0.50)):
        opts = LocalRenderOptions(
            fps=24,
            duration_sec=3.0,
            motion_strength=strength,
            enable_atmosphere=False,
        )
        state = _prepare_render_state(src, motion, opts)
        assert state.anime_mode is True
        assert len(state.eye_rigs) == 2

        min_det = float("inf")
        max_oob = 0
        for frame_idx in range(state.total_frames):
            _compute_frame_maps(state, frame_idx)
            dmx_dy, dmx_dx = np.gradient(state.map_x)
            dmy_dy, dmy_dx = np.gradient(state.map_y)
            det = dmx_dx * dmy_dy - dmx_dy * dmy_dx
            min_det = min(min_det, float(det.min()))
            oob_x = np.count_nonzero((state.map_x < 0.0) | (state.map_x > state.width - 1.0))
            oob_y = np.count_nonzero((state.map_y < 0.0) | (state.map_y > state.height - 1.0))
            max_oob = max(max_oob, int(oob_x + oob_y))

        assert min_det >= min_det_req, (
            f"motion={motion.value}, strength={strength}: min_det={min_det:.4f} < {min_det_req}"
        )
        # Verify coordinates stay within bounds before clamping at default strength
        if strength <= 1.0:
            assert max_oob == 0, (
                f"motion={motion.value}, strength={strength}: unexpected max_oob={max_oob}"
            )


def test_anime_v351_blink_preserves_bangs_and_wink_isolates_eye(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import core.local_engine as le

    src = _save_anime_with_bangs_sample(tmp_path / "anime_blink.png")
    monkeypatch.setattr(le, "detect_anime_face_and_eyes", lambda *_a, **_kw: _make_mock_anime_det())

    opts = LocalRenderOptions(fps=24, duration_sec=3.0, enable_atmosphere=False)

    # 1. IDLE blink closes eyes at frame 30 while preserving Z=+10 silver bangs
    idle_state = _prepare_render_state(src, MotionPreset.IDLE, opts)
    assert idle_state.work_src_rgb is not None
    # Trigger source-space eye application for frame 30 (peak closure)
    le._render_frame(idle_state, 30)
    left_rig = idle_state.eye_rigs[0]
    after_roi = idle_state.work_src_rgb[left_rig.y0 : left_rig.y1, left_rig.x0 : left_rig.x1]
    before_roi = idle_state.image_rgb[left_rig.y0 : left_rig.y1, left_rig.x0 : left_rig.x1]
    roi_diff = np.abs(after_roi.astype(np.float32) - before_roi.astype(np.float32)).mean(axis=2)

    # Eye interior definitely changed
    eye_center_mask = (np.abs(left_rig.un) < 0.65) & (left_rig.vn > -0.1) & (left_rig.vn < 0.65)
    assert float(np.mean(roi_diff[eye_center_mask])) > 12.0

    # Detected Z=+10 bangs pixels inside left eye's own region stay strictly preserved
    bangs_opaque = (
        (left_rig.bangs_fg_mask > 0.99)
        & (np.abs(left_rig.un) <= 1.25)
        & (left_rig.vn <= 0.65)
    )
    bangs_core = (
        (left_rig.bangs_fg_mask > 0.90)
        & (np.abs(left_rig.un) <= 1.25)
        & (left_rig.vn <= 0.65)
    )
    assert bool(np.any(bangs_opaque))
    assert float(np.max(roi_diff[bangs_opaque])) < 1.0
    assert float(np.mean(roi_diff[bangs_core])) < 0.2

    # 2. WINK modifies only right eye; left eye source ROI remains strictly untouched
    wink_state = _prepare_render_state(src, MotionPreset.WINK, opts)
    assert wink_state.work_src_rgb is not None
    le._render_frame(wink_state, 26)  # peak wink closure
    l_rig, r_rig = wink_state.eye_rigs[0], wink_state.eye_rigs[1]
    l_diff = np.abs(
        wink_state.work_src_rgb[l_rig.y0 : l_rig.y1, l_rig.x0 : l_rig.x1].astype(np.float32)
        - wink_state.image_rgb[l_rig.y0 : l_rig.y1, l_rig.x0 : l_rig.x1].astype(np.float32)
    )
    r_diff = np.abs(
        wink_state.work_src_rgb[r_rig.y0 : r_rig.y1, r_rig.x0 : r_rig.x1].astype(np.float32)
        - wink_state.image_rgb[r_rig.y0 : r_rig.y1, r_rig.x0 : r_rig.x1].astype(np.float32)
    )
    l_own_mask = (np.abs(l_rig.un) <= 1.25) & (np.abs(l_rig.vn) <= 1.25)
    assert float(l_diff[l_own_mask].max()) == 0.0
    assert float(r_diff.mean()) > 1.5


def test_anime_v351_occluded_eye_skipped_and_atmosphere_toggle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import core.local_engine as le

    src = _save_anime_with_bangs_sample(tmp_path / "anime_occ.png")
    monkeypatch.setattr(
        le,
        "detect_anime_face_and_eyes",
        lambda *_a, **_kw: _make_mock_anime_det(occluded_left=True),
    )

    state_on = _prepare_render_state(
        src, MotionPreset.IDLE, LocalRenderOptions(enable_atmosphere=True)
    )
    state_off = _prepare_render_state(
        src, MotionPreset.IDLE, LocalRenderOptions(enable_atmosphere=False)
    )
    assert len(state_on.eye_rigs) == 1
    assert state_on.eye_rigs[0].is_right is True

    frame_on = le._render_frame(state_on, 24)
    frame_off = le._render_frame(state_off, 24)
    assert _mean_abs_diff(frame_on, frame_off) > 0.25


def test_anime_v351_full_closure_no_exposed_pupil_or_double_lash(tmp_path: Path) -> None:
    """回归：cl=1.0 时亮青色瞳孔 100% 闭合无外露，且原画上睫毛精确落于 v_arc（零双睫毛）。"""
    import core.local_engine as le
    from core.anime_detector import AnimeBox

    canvas = np.full((220, 260, 3), (246, 220, 202), dtype=np.uint8)
    # 黑色背景边框提供不同色距以避免误把肤色当头发
    canvas[:24, :] = (50, 56, 78)
    ex, ey = 130, 110
    # 白色眼白 + 极高对比亮青蓝色瞳孔 + 深棕上睫毛弧线
    cv2.ellipse(canvas, (ex, ey), (32, 22), 0, 0, 360, (252, 252, 254), -1)
    cv2.circle(canvas, (ex, ey + 2), 16, (20, 220, 245), -1)
    cv2.ellipse(canvas, (ex, ey - 12), (33, 8), 0, 190, 350, (42, 24, 26), 5)

    eye_box = AnimeBox(float(ex - 34), float(ey - 22), float(ex + 34), float(ey + 22), 0.96)
    hair_lab_centers = (
        np.array([65.0, 128.0, 116.0], dtype=np.float32),
        np.array([68.0, 128.0, 116.0], dtype=np.float32),
    )
    rig = le._calibrate_eye_rig(
        canvas,
        eye_box,
        is_right=True,
        u_right=(1.0, 0.0),
        n_down=(0.0, 1.0),
        hair_lab_centers=hair_lab_centers,
        d_eye=118.0,
        eye_count=2,
        face_w=190.0,
        theta_rad=0.0,
    )
    assert rig is not None

    out_rgb = canvas.copy()
    le._apply_eye_on_u8(out_rgb, rig, 1.0, is_wink=False)
    roi = out_rgb[rig.y0 : rig.y1, rig.x0 : rig.x1].astype(np.float32)

    # 1. 原瞳孔正下方区域 (vn in [0.1, 0.55], |un| < 0.7) 不得再有亮青蓝色残留
    below_pupil = (np.abs(rig.un) < 0.70) & (rig.vn >= 0.10) & (rig.vn <= 0.55)
    assert bool(np.any(below_pupil))
    cyan_excess = roi[:, :, 2] - roi[:, :, 0]  # B - R (青蓝远大于暖肤色)
    assert float(np.max(cyan_excess[below_pupil])) < 10.0, (
        f"Exposed cyan pupil detected at cl=1.0: max(B-R)={float(np.max(cyan_excess[below_pupil]))}"
    )

    # 2. 中央列 (|un| < 0.25) 最暗睫毛像素必须精确落在闭合线 v_meet=0.42 附近（无上移双睫毛）
    lum = 0.299 * roi[:, :, 0] + 0.587 * roi[:, :, 1] + 0.114 * roi[:, :, 2]
    mid_col = (np.abs(rig.un) < 0.25) & (rig.vn >= -0.95) & (rig.vn <= 0.95)
    dark_vn = rig.vn[mid_col][lum[mid_col] < 120.0]
    assert dark_vn.size >= 1
    assert 0.22 <= float(np.mean(dark_vn)) <= 0.62
    assert float(np.std(dark_vn)) < 0.18, f"Possible double eyelash detected: std={np.std(dark_vn)}"
