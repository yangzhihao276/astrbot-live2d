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
    _detect_frontal_face,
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
    assert opts.ffmpeg_threads == 2
    assert opts.total_frames == 72

    with pytest.raises(ValueError):
        LocalRenderOptions(fps=0)
    with pytest.raises(ValueError):
        LocalRenderOptions(duration_sec=0)
    with pytest.raises(ValueError):
        LocalRenderOptions(max_image_side=1)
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
