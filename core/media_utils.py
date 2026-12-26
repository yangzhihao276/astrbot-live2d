"""媒体预处理、HMAC 短期链接签名、TTL 清理与 FFmpeg 异步封装（Wave 1 / Wave 2）。

职责说明：
- `MediaSigner`：按 `docs/02_worker_protocol.md` 域分离派生子密钥，生成并常量时间校验
  `/media/{media_id}?sig=...&exp=...` 短期链接，防过期、防篡改、防路径穿越。
- `MediaProcessor`：Wave 1 实现图像格式白名单校验、解压炸弹像素上限拦截、EXIF 方向校正与
  `<= max_image_side` 等比缩放（提供 `asyncio.to_thread` 异步封装）；Wave 2 补齐 FFmpeg
  异步流式 MP4/GIF 封装方法。
- `TempStorageCleaner`：管理 `inputs/` 与 `media/` 临时目录和 `MediaRecord` 索引，支持
  路径安全校验与按 `temp_file_ttl_sec` 定时后台清理。
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import hmac
import io
import logging
import math
import os
import re
import secrets
import time
from collections.abc import AsyncIterable, AsyncIterator, Callable, Iterable
from pathlib import Path
from typing import Any

from core.models import MediaRecord, OutputFormat, WorkerErrorCode

__all__ = [
    "ALLOWED_IMAGE_FORMATS",
    "FFmpegEncodingError",
    "FFmpegNotFoundError",
    "ImageValidationError",
    "MAX_IMAGE_PIXELS",
    "MAX_UPLOAD_BYTES",
    "MEDIA_ID_PATTERN",
    "MEDIA_KEY_CONTEXT",
    "MediaProcessor",
    "MediaSigner",
    "TempStorageCleaner",
]

logger = logging.getLogger("astrbot_live2d.media_utils")

MEDIA_KEY_CONTEXT = b"astrbot-live2d-media-v1"
MEDIA_ID_PATTERN = re.compile(r"^[a-zA-Z0-9_-]+$")
MAX_UPLOAD_BYTES = 32 * 1024 * 1024
MAX_IMAGE_PIXELS = 16_000_000
ALLOWED_IMAGE_FORMATS = frozenset({"PNG", "JPEG", "WEBP", "BMP"})
_INT_PATTERN = re.compile(r"^-?\d+$")


class ImageValidationError(ValueError):
    """输入图像校验失败（空载荷、超限、格式非法、解压炸弹或损坏）时抛出。"""


class FFmpegNotFoundError(RuntimeError):
    """未安装或无法找到 `ffmpeg` 可执行文件时抛出。"""


class FFmpegEncodingError(RuntimeError):
    """FFmpeg 编码失败（空帧流、管道中断、超时或非零退出码）时抛出。"""

    def __init__(
        self,
        message: str,
        *,
        returncode: int | None = None,
        stderr: str = "",
    ) -> None:
        self.returncode = returncode
        self.stderr = stderr
        super().__init__(message)


_MAX_STDERR_BYTES = 64 * 1024


def _validate_encode_params(
    *,
    width: int,
    height: int,
    fps: int,
    timeout_sec: float,
    threads: int,
    require_even: bool,
) -> None:
    if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
        raise ValueError("width must be a positive integer.")
    if isinstance(height, bool) or not isinstance(height, int) or height <= 0:
        raise ValueError("height must be a positive integer.")
    if require_even and (width % 2 != 0 or height % 2 != 0):
        raise ValueError(
            f"MP4 (yuv420p) requires even dimensions, got {width}x{height}."
        )
    if isinstance(fps, bool) or not isinstance(fps, int) or fps <= 0:
        raise ValueError("fps must be a positive integer.")
    if (
        isinstance(timeout_sec, bool)
        or not isinstance(timeout_sec, int | float)
        or not math.isfinite(timeout_sec)
        or timeout_sec <= 0
    ):
        raise ValueError("timeout_sec must be a positive finite number.")
    if isinstance(threads, bool) or not isinstance(threads, int) or not (1 <= threads <= 2):
        raise ValueError("ffmpeg_threads must be in 1..2.")


def _frame_to_rgb24_bytes(
    frame: bytes | bytearray | memoryview | Any,
    *,
    width: int,
    height: int,
    expected_bytes: int,
) -> bytes:
    if isinstance(frame, bytes):
        data = frame
    elif isinstance(frame, bytearray | memoryview):
        data = bytes(frame)
    elif hasattr(frame, "tobytes") and hasattr(frame, "shape") and hasattr(frame, "dtype"):
        shape = tuple(frame.shape)
        if shape != (height, width, 3):
            raise ValueError(
                f"Expected frame ndarray shape {(height, width, 3)}, got {shape}."
            )
        if str(frame.dtype) != "uint8":
            raise ValueError(f"Expected frame ndarray dtype uint8, got {frame.dtype}.")
        data = frame.tobytes()
    else:
        raise TypeError(
            "Frame must be bytes, bytearray, memoryview, or uint8 numpy.ndarray."
        )

    if len(data) != expected_bytes:
        raise ValueError(
            f"Expected RGB24 frame of {expected_bytes} bytes ({width}x{height}x3), "
            f"got {len(data)} bytes."
        )
    return data


async def _iter_frames(
    frames: Iterable[bytes | Any] | AsyncIterable[bytes | Any],
) -> AsyncIterator[bytes | Any]:
    if isinstance(frames, bytes | bytearray | memoryview | str):
        raise TypeError(
            "frames must be an iterable or async iterable of frames, not raw bytes/str."
        )
    if isinstance(frames, AsyncIterable):
        async for frame in frames:
            yield frame
        return
    if isinstance(frames, Iterable):
        for frame in frames:
            yield frame
        return
    raise TypeError("frames must be an Iterable or AsyncIterable.")


async def _drain_stderr_limited(stderr_stream: asyncio.StreamReader | None) -> bytes:
    if stderr_stream is None:
        return b""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await stderr_stream.read(4096)
        if not chunk:
            break
        if total < _MAX_STDERR_BYTES:
            keep = chunk[: _MAX_STDERR_BYTES - total]
            chunks.append(keep)
            total += len(keep)
    return b"".join(chunks)


async def _terminate_subprocess(proc: asyncio.subprocess.Process | None) -> None:
    if proc is None:
        return
    if proc.stdin is not None:
        with contextlib.suppress(OSError, RuntimeError, AttributeError):
            proc.stdin.close()
    if proc.returncode is None:
        with contextlib.suppress(ProcessLookupError, OSError):
            proc.terminate()
        try:
            await asyncio.wait_for(proc.wait(), timeout=2.0)
        except TimeoutError:
            with contextlib.suppress(ProcessLookupError, OSError):
                proc.kill()
            with contextlib.suppress(TimeoutError, ProcessLookupError, OSError):
                await asyncio.wait_for(proc.wait(), timeout=2.0)
        except (ProcessLookupError, OSError):
            pass


def _derive_media_key(worker_token: str) -> bytes | None:
    if not worker_token:
        return None
    return hmac.new(
        worker_token.encode(),
        MEDIA_KEY_CONTEXT,
        hashlib.sha256,
    ).digest()


def _format_to_ext_and_mime(output_format: OutputFormat | str) -> tuple[str, str]:
    fmt = (
        output_format
        if isinstance(output_format, OutputFormat)
        else OutputFormat(str(output_format).strip().lower())
    )
    if fmt == OutputFormat.MP4:
        return ".mp4", "video/mp4"
    return ".gif", "image/gif"


class MediaSigner:
    """媒体短期访问链接 HMAC-SHA256 签名与验签器。"""

    def __init__(self, worker_token: str) -> None:
        if not isinstance(worker_token, str):
            raise ValueError("worker_token must be a string.")
        self._media_key: bytes | None = _derive_media_key(worker_token)

    @property
    def is_configured(self) -> bool:
        """是否已配置非空 `worker_token`（可用于签名与验签）。"""
        return self._media_key is not None

    @staticmethod
    def generate_media_id() -> str:
        """生成高熵、不可枚举的随机 `media_id`。"""
        return f"m_{secrets.token_hex(12)}"

    def sign(self, media_id: str, exp: int) -> str:
        """为指定 `media_id` 与整数过期时间戳 `exp` 生成 HMAC-SHA256 十六进制签名。"""
        if self._media_key is None:
            raise ValueError("Cannot sign media URL when worker_token is empty.")
        if not isinstance(media_id, str) or not MEDIA_ID_PATTERN.fullmatch(media_id):
            raise ValueError("Invalid media_id format.")
        if isinstance(exp, bool) or not isinstance(exp, int):
            raise ValueError("exp must be an integer Unix timestamp.")
        payload = f"{media_id}:{exp}".encode()
        return hmac.new(self._media_key, payload, hashlib.sha256).hexdigest()

    def verify(
        self,
        media_id: str,
        sig: str | None,
        exp: str | int | None,
        *,
        now: float | None = None,
    ) -> tuple[bool, int, WorkerErrorCode | None]:
        """按协议严格顺序校验媒体签名参数。

        校验顺序：
        1. 空 token / 缺 `sig` / 缺或非整数 `exp` -> `(False, 403, ERR_INVALID_SIGNATURE)`
        2. `now > exp_int` -> `(False, 410, ERR_MEDIA_EXPIRED)`
        3. `hmac.compare_digest` 校验签名 -> 失败 `(False, 403, ERR_INVALID_SIGNATURE)`
        4. `MEDIA_ID_PATTERN.fullmatch(media_id)` -> 非法 `(False, 404, ERR_MEDIA_EXPIRED)`
        5. 全部通过 -> `(True, 200, None)`
        """
        if self._media_key is None or not sig or not isinstance(sig, str):
            return False, 403, WorkerErrorCode.INVALID_SIGNATURE

        exp_int: int
        if isinstance(exp, bool) or exp is None:
            return False, 403, WorkerErrorCode.INVALID_SIGNATURE
        if isinstance(exp, int):
            exp_int = exp
        elif isinstance(exp, str) and _INT_PATTERN.fullmatch(exp):
            exp_int = int(exp)
        else:
            return False, 403, WorkerErrorCode.INVALID_SIGNATURE

        current_time = time.time() if now is None else now
        if current_time > exp_int:
            return False, 410, WorkerErrorCode.MEDIA_EXPIRED

        if not isinstance(media_id, str):
            return False, 403, WorkerErrorCode.INVALID_SIGNATURE

        expected_sig = hmac.new(
            self._media_key,
            f"{media_id}:{exp_int}".encode(),
            hashlib.sha256,
        ).hexdigest()
        if not hmac.compare_digest(expected_sig, sig):
            return False, 403, WorkerErrorCode.INVALID_SIGNATURE

        if not MEDIA_ID_PATTERN.fullmatch(media_id):
            return False, 404, WorkerErrorCode.MEDIA_EXPIRED

        return True, 200, None

    def build_signed_url(
        self,
        base_url: str,
        media_id: str,
        ttl_sec: int,
        *,
        now: float | None = None,
    ) -> str:
        """构建完整短期签名媒体 HTTPS URL。"""
        normalized_base = base_url.strip().rstrip("/")
        if not normalized_base:
            raise ValueError("base_url must not be empty.")
        if isinstance(ttl_sec, bool) or not isinstance(ttl_sec, int) or ttl_sec <= 0:
            raise ValueError("ttl_sec must be a positive integer.")
        current_time = time.time() if now is None else now
        exp = int(current_time) + ttl_sec
        sig = self.sign(media_id, exp)
        return f"{normalized_base}/media/{media_id}?sig={sig}&exp={exp}"

    def __repr__(self) -> str:
        return f"MediaSigner(configured={self.is_configured})"


class MediaProcessor:
    """图像安全预处理（Wave 1）与 FFmpeg 异步转码器（Wave 2）。"""

    def __init__(
        self,
        *,
        max_image_side: int = 720,
        ffmpeg_threads: int = 2,
        ffmpeg_bin: str = "ffmpeg",
    ) -> None:
        if isinstance(max_image_side, bool) or not isinstance(max_image_side, int):
            raise ValueError("max_image_side must be an integer.")
        if max_image_side <= 0:
            raise ValueError("max_image_side must be > 0.")
        if isinstance(ffmpeg_threads, bool) or not isinstance(ffmpeg_threads, int):
            raise ValueError("ffmpeg_threads must be an integer.")
        if not (1 <= ffmpeg_threads <= 2):
            raise ValueError("ffmpeg_threads must be in 1..2.")
        self.max_image_side = max_image_side
        self.ffmpeg_threads = ffmpeg_threads
        self.ffmpeg_bin = ffmpeg_bin

    @staticmethod
    def validate_and_resize_image(
        raw_bytes: bytes,
        *,
        max_image_side: int = 720,
        max_pixels: int = MAX_IMAGE_PIXELS,
    ) -> tuple[bytes, str]:
        """校验输入图像安全性并按最长边 `max_image_side` 等比缩放后重新编码输出。"""
        if not isinstance(raw_bytes, bytes | bytearray) or len(raw_bytes) == 0:
            raise ImageValidationError("Input image payload is empty.")
        if len(raw_bytes) > MAX_UPLOAD_BYTES:
            raise ImageValidationError(
                f"Input image exceeds maximum upload size ({MAX_UPLOAD_BYTES} bytes)."
            )
        if isinstance(max_image_side, bool) or max_image_side <= 0:
            raise ValueError("max_image_side must be a positive integer.")
        if isinstance(max_pixels, bool) or max_pixels <= 0:
            raise ValueError("max_pixels must be a positive integer.")

        from PIL import Image, ImageOps, UnidentifiedImageError

        try:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                fmt = (img.format or "").upper()
                if fmt not in ALLOWED_IMAGE_FORMATS:
                    raise ImageValidationError(
                        f"Unsupported image format: {fmt or 'unknown'}. "
                        f"Allowed: {sorted(ALLOWED_IMAGE_FORMATS)}."
                    )

                width, height = img.size
                if width <= 0 or height <= 0:
                    raise ImageValidationError("Image dimensions must be positive.")
                if width * height > max_pixels:
                    raise ImageValidationError(
                        f"Image pixel count ({width}x{height}={width * height}) exceeds "
                        f"safety limit ({max_pixels})."
                    )

                normalized = ImageOps.exif_transpose(img)
                if normalized is None:
                    raise ImageValidationError("Failed to decode input image.")

                cur_w, cur_h = normalized.size
                if cur_w * cur_h > max_pixels:
                    raise ImageValidationError(
                        f"Transposed image pixel count ({cur_w * cur_h}) exceeds "
                        f"safety limit ({max_pixels})."
                    )

                longest = max(cur_w, cur_h)
                if longest > max_image_side:
                    scale = max_image_side / float(longest)
                    new_w = max(1, min(max_image_side, round(cur_w * scale)))
                    new_h = max(1, min(max_image_side, round(cur_h * scale)))
                    normalized = normalized.resize((new_w, new_h), Image.Resampling.LANCZOS)

                has_alpha = normalized.mode in {"RGBA", "LA"} or (
                    normalized.mode == "P" and "transparency" in normalized.info
                )
                out_buf = io.BytesIO()
                if fmt == "JPEG" and not has_alpha:
                    if normalized.mode != "RGB":
                        normalized = normalized.convert("RGB")
                    normalized.save(out_buf, format="JPEG", quality=92, optimize=True)
                    return out_buf.getvalue(), "image/jpeg"

                target_mode = "RGBA" if has_alpha else "RGB"
                if normalized.mode != target_mode:
                    normalized = normalized.convert(target_mode)
                normalized.save(out_buf, format="PNG", optimize=True)
                return out_buf.getvalue(), "image/png"
        except ImageValidationError:
            raise
        except (
            Image.DecompressionBombError,
            UnidentifiedImageError,
            OSError,
            SyntaxError,
            ValueError,
        ) as exc:
            raise ImageValidationError(f"Invalid or corrupted image: {exc}") from exc

    async def prepare_image_async(
        self,
        raw_bytes: bytes,
        *,
        max_image_side: int | None = None,
        max_pixels: int = MAX_IMAGE_PIXELS,
    ) -> tuple[bytes, str]:
        """在后台线程执行图像校验与等比缩放，避免阻塞 asyncio 主事件循环。"""
        target_side = self.max_image_side if max_image_side is None else max_image_side
        return await asyncio.to_thread(
            self.validate_and_resize_image,
            raw_bytes,
            max_image_side=target_side,
            max_pixels=max_pixels,
        )

    async def _encode_rawvideo_frames(
        self,
        frames: Iterable[bytes | Any] | AsyncIterable[bytes | Any],
        output_path: Path | str,
        *,
        width: int,
        height: int,
        fps: int,
        timeout_sec: float,
        ffmpeg_threads: int | None,
        output_format: str,
    ) -> Path:
        threads = self.ffmpeg_threads if ffmpeg_threads is None else ffmpeg_threads
        is_mp4 = output_format == "mp4"
        _validate_encode_params(
            width=width,
            height=height,
            fps=fps,
            timeout_sec=timeout_sec,
            threads=threads,
            require_even=is_mp4,
        )

        out_path = Path(output_path)
        await asyncio.to_thread(out_path.parent.mkdir, parents=True, exist_ok=True)
        suffix = ".mp4" if is_mp4 else ".gif"
        temp_output = out_path.parent / f".{out_path.name}.{secrets.token_hex(6)}.tmp{suffix}"
        expected_bytes = width * height * 3

        cmd: list[str] = [
            self.ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "pipe:0",
            "-threads",
            str(threads),
        ]
        if is_mp4:
            cmd.extend(
                [
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "23",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    "-f",
                    "mp4",
                    str(temp_output),
                ]
            )
        else:
            cmd.extend(
                [
                    "-filter_complex",
                    (
                        "split[s0][s1];"
                        "[s0]palettegen=max_colors=128:stats_mode=diff[p];"
                        "[s1][p]paletteuse=dither=bayer:bayer_scale=3"
                    ),
                    "-loop",
                    "0",
                    "-f",
                    "gif",
                    str(temp_output),
                ]
            )

        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
            )
        except FileNotFoundError as exc:
            raise FFmpegNotFoundError(
                f"FFmpeg executable not found: {self.ffmpeg_bin!r}"
            ) from exc

        stderr_task: asyncio.Task[bytes] | None = asyncio.create_task(
            _drain_stderr_limited(proc.stderr)
        )
        committed = False
        try:
            async def _stream_and_wait() -> tuple[int, str, bool]:
                assert proc.stdin is not None
                frame_count = 0
                pipe_broken = False
                async for frame in _iter_frames(frames):
                    raw = _frame_to_rgb24_bytes(
                        frame,
                        width=width,
                        height=height,
                        expected_bytes=expected_bytes,
                    )
                    frame_count += 1
                    try:
                        proc.stdin.write(raw)
                        await proc.stdin.drain()
                    except (BrokenPipeError, ConnectionResetError):
                        pipe_broken = True
                        break

                if frame_count == 0:
                    raise FFmpegEncodingError(
                        "No frames provided for FFmpeg encoding.",
                        returncode=None,
                        stderr="",
                    )

                with contextlib.suppress(OSError, RuntimeError, AttributeError):
                    proc.stdin.close()
                if hasattr(proc.stdin, "wait_closed"):
                    with contextlib.suppress(OSError, RuntimeError, AttributeError):
                        await proc.stdin.wait_closed()

                rc = await proc.wait()
                stderr_raw = await stderr_task if stderr_task is not None else b""
                return rc, stderr_raw.decode("utf-8", errors="replace").strip(), pipe_broken

            try:
                returncode, stderr_text, pipe_broken = await asyncio.wait_for(
                    _stream_and_wait(),
                    timeout=timeout_sec,
                )
            except TimeoutError as exc:
                await _terminate_subprocess(proc)
                partial_stderr = ""
                if stderr_task is not None:
                    with contextlib.suppress(TimeoutError, asyncio.CancelledError, OSError):
                        stderr_raw = await asyncio.wait_for(stderr_task, timeout=1.0)
                        partial_stderr = stderr_raw.decode("utf-8", errors="replace").strip()
                raise FFmpegEncodingError(
                    f"FFmpeg {output_format.upper()} encoding timed out after {timeout_sec}s.",
                    returncode=proc.returncode,
                    stderr=partial_stderr,
                ) from exc

            if pipe_broken:
                raise FFmpegEncodingError(
                    f"FFmpeg stdin pipe closed unexpectedly during "
                    f"{output_format.upper()} encoding.",
                    returncode=returncode,
                    stderr=stderr_text,
                )

            if returncode != 0:
                detail = f": {stderr_text}" if stderr_text else ""
                raise FFmpegEncodingError(
                    f"FFmpeg {output_format.upper()} encoding failed "
                    f"with exit code {returncode}{detail}",
                    returncode=returncode,
                    stderr=stderr_text,
                )

            exists_and_non_empty = await asyncio.to_thread(
                lambda p: p.is_file() and p.stat().st_size > 0,
                temp_output,
            )
            if not exists_and_non_empty:
                raise FFmpegEncodingError(
                    f"FFmpeg {output_format.upper()} encoding produced an empty or missing file.",
                    returncode=returncode,
                    stderr=stderr_text,
                )

            await asyncio.to_thread(os.replace, temp_output, out_path)
            committed = True
            return out_path
        finally:
            if stderr_task is not None and not stderr_task.done():
                stderr_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await stderr_task
            if not committed:
                if proc.returncode is None:
                    with contextlib.suppress(ProcessLookupError, OSError):
                        proc.kill()
                    with contextlib.suppress(asyncio.CancelledError, TimeoutError, OSError):
                        await asyncio.wait_for(proc.wait(), timeout=2.0)
                with contextlib.suppress(OSError):
                    temp_output.unlink(missing_ok=True)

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
        """流式写入 FFmpeg 编码 H.264 `yuv420p` 循环 MP4。"""
        return await self._encode_rawvideo_frames(
            frames,
            output_path,
            width=width,
            height=height,
            fps=fps,
            timeout_sec=timeout_sec,
            ffmpeg_threads=ffmpeg_threads,
            output_format="mp4",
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
        """单通道流式两阶段调色板 FFmpeg 编码无限循环 GIF。"""
        return await self._encode_rawvideo_frames(
            frames,
            output_path,
            width=width,
            height=height,
            fps=fps,
            timeout_sec=timeout_sec,
            ffmpeg_threads=ffmpeg_threads,
            output_format="gif",
        )


class TempStorageCleaner:
    """临时输入与媒体文件存储索引及 TTL 定期清理器。"""

    def __init__(
        self,
        base_dir: Path | str,
        ttl_sec: int = 1800,
        *,
        time_fn: Callable[[], float] | None = None,
    ) -> None:
        if isinstance(ttl_sec, bool) or not isinstance(ttl_sec, int) or ttl_sec <= 0:
            raise ValueError("ttl_sec must be a positive integer.")
        self.base_dir = Path(base_dir).resolve()
        self.inputs_dir = self.base_dir / "inputs"
        self.media_dir = self.base_dir / "media"
        self.ttl_sec = ttl_sec
        self._time_fn = time_fn or time.time

        self.inputs_dir.mkdir(parents=True, exist_ok=True)
        self.media_dir.mkdir(parents=True, exist_ok=True)

        self._records: dict[str, MediaRecord] = {}
        self._stop_event: asyncio.Event | None = None
        self._task: asyncio.Task[None] | None = None

    @staticmethod
    def _validate_safe_id(value: str, label: str) -> str:
        if not isinstance(value, str) or not MEDIA_ID_PATTERN.fullmatch(value):
            raise ValueError(f"Invalid {label}: contains disallowed characters.")
        return value

    @staticmethod
    def _ensure_within(path: Path, parent: Path) -> Path:
        parent_resolved = parent.resolve()
        resolved = path.resolve()
        if resolved == parent_resolved or not resolved.is_relative_to(parent_resolved):
            raise ValueError(f"Path traversal blocked: {path!s} escapes {parent_resolved!s}.")
        return resolved

    def save_input_image(
        self,
        task_id: str,
        data: bytes,
        content_type: str = "image/png",
    ) -> Path:
        """将校验缩放后的输入图安全写入 `inputs/` 目录。"""
        safe_task_id = self._validate_safe_id(task_id, "task_id")
        ext = ".jpg" if content_type == "image/jpeg" else ".png"
        target = self._ensure_within(self.inputs_dir / f"{safe_task_id}{ext}", self.inputs_dir)
        target.write_bytes(data)
        return target

    async def save_input_image_async(
        self,
        task_id: str,
        data: bytes,
        content_type: str = "image/png",
    ) -> Path:
        """在后台线程保存输入图，避免阻塞事件循环。"""
        return await asyncio.to_thread(self.save_input_image, task_id, data, content_type)

    def allocate_media_path(self, media_id: str, output_format: OutputFormat | str) -> Path:
        """为成品媒体分配受保护的 `media/` 子目录文件路径。"""
        safe_id = self._validate_safe_id(media_id, "media_id")
        ext, _ = _format_to_ext_and_mime(output_format)
        return self._ensure_within(self.media_dir / f"{safe_id}{ext}", self.media_dir)

    def allocate_temp_upload_path(self, token: str, output_format: OutputFormat | str) -> Path:
        """为流式上传分配临时 `.part` 落盘路径（同样限制在 `media/` 目录内）。"""
        safe_token = self._validate_safe_id(token, "upload_token")
        ext, _ = _format_to_ext_and_mime(output_format)
        return self._ensure_within(self.media_dir / f".{safe_token}{ext}.part", self.media_dir)

    def register_media(
        self,
        media_id: str,
        file_path: Path | str,
        content_type: str,
        *,
        ttl_sec: int | None = None,
        now: float | None = None,
    ) -> MediaRecord:
        """登记已落盘的媒体文件索引。"""
        safe_id = self._validate_safe_id(media_id, "media_id")
        resolved = self._ensure_within(Path(file_path), self.media_dir)
        effective_ttl = self.ttl_sec if ttl_sec is None else ttl_sec
        if isinstance(effective_ttl, bool) or effective_ttl <= 0:
            raise ValueError("ttl_sec must be positive.")
        current_now = self._time_fn() if now is None else now
        record = MediaRecord(
            media_id=safe_id,
            file_path=str(resolved),
            content_type=content_type,
            expires_at=current_now + effective_ttl,
            created_at=current_now,
        )
        self._records[safe_id] = record
        return record

    def save_media_bytes(
        self,
        media_id: str,
        data: bytes,
        output_format: OutputFormat | str,
        *,
        content_type: str | None = None,
        ttl_sec: int | None = None,
        now: float | None = None,
    ) -> MediaRecord:
        """直接将媒体字节写入 `media/` 目录并登记索引。"""
        _, default_mime = _format_to_ext_and_mime(output_format)
        target = self.allocate_media_path(media_id, output_format)
        target.write_bytes(data)
        return self.register_media(
            media_id=media_id,
            file_path=target,
            content_type=content_type or default_mime,
            ttl_sec=ttl_sec,
            now=now,
        )

    def get_media_record(
        self,
        media_id: str,
        *,
        now: float | None = None,
    ) -> MediaRecord | None:
        """按 `media_id` 查询未过期且磁盘存在的媒体记录；非法 ID 或不存在一律返回 `None`。"""
        if not isinstance(media_id, str) or not MEDIA_ID_PATTERN.fullmatch(media_id):
            return None
        record = self._records.get(media_id)
        if record is None:
            return None
        current_now = self._time_fn() if now is None else now
        if record.is_expired(current_now):
            return None
        try:
            resolved = self._ensure_within(Path(record.file_path), self.media_dir)
        except ValueError:
            self._records.pop(media_id, None)
            return None
        if not resolved.is_file():
            self._records.pop(media_id, None)
            return None
        return record

    def remove_file_quietly(self, path: Path | str) -> bool:
        """安全删除 `base_dir` 下的单个文件，若越界或不存在则返回 `False`。"""
        try:
            resolved = self._ensure_within(Path(path), self.base_dir)
        except ValueError:
            return False
        try:
            resolved.unlink()
            return True
        except FileNotFoundError:
            return False
        except OSError as exc:
            logger.warning("Failed to remove temp file %s: %s", resolved, exc)
            return False

    def cleanup_once(self, now: float | None = None) -> int:
        """执行一次过期索引与磁盘临时文件清理，返回本次实际删除的文件数量。"""
        current_now = self._time_fn() if now is None else now
        removed_paths: set[Path] = set()
        active_paths: set[Path] = set()

        for media_id, record in list(self._records.items()):
            try:
                resolved = self._ensure_within(Path(record.file_path), self.media_dir)
            except ValueError:
                self._records.pop(media_id, None)
                continue

            if record.is_expired(current_now):
                self._records.pop(media_id, None)
                if resolved.is_file():
                    with contextlib.suppress(OSError):
                        resolved.unlink()
                        removed_paths.add(resolved)
            elif not resolved.is_file():
                self._records.pop(media_id, None)
            else:
                active_paths.add(resolved)

        for directory in (self.inputs_dir, self.media_dir):
            if not directory.is_dir():
                continue
            for entry in list(directory.iterdir()):
                if not entry.is_file():
                    continue
                try:
                    resolved = self._ensure_within(entry, directory)
                except ValueError:
                    continue
                if resolved in active_paths or resolved in removed_paths:
                    continue
                try:
                    mtime = resolved.stat().st_mtime
                except FileNotFoundError:
                    continue
                if (current_now - mtime) > self.ttl_sec:
                    with contextlib.suppress(OSError):
                        resolved.unlink()
                        removed_paths.add(resolved)

        return len(removed_paths)

    def start(self, interval_sec: float = 60.0) -> None:
        """启动后台异步定时清理协程（幂等）。"""
        if interval_sec <= 0:
            raise ValueError("interval_sec must be > 0.")
        if self._task is not None and not self._task.done():
            return
        self._stop_event = asyncio.Event()
        self._task = asyncio.create_task(
            self._cleanup_loop(interval_sec),
            name="astrbot-live2d-temp-cleaner",
        )

    async def _cleanup_loop(self, interval_sec: float) -> None:
        assert self._stop_event is not None
        while not self._stop_event.is_set():
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=interval_sec)
                break
            except TimeoutError:
                pass
            try:
                await asyncio.to_thread(self.cleanup_once)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Periodic temp storage cleanup failed: %s", exc)

    async def stop(self) -> None:
        """优雅停止并等待后台清理协程退出。"""
        if self._stop_event is not None:
            self._stop_event.set()
        task = self._task
        self._task = None
        if task is not None:
            if not task.done():
                task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        self._stop_event = None
