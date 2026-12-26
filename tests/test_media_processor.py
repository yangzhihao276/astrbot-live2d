"""Wave 2 单测：`MediaProcessor` FFmpeg 异步流式编码（Mock 必跑 + 真实 FFmpeg 条件集成）。"""

from __future__ import annotations

import asyncio
import shutil
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from core.media_utils import (
    FFmpegEncodingError,
    FFmpegNotFoundError,
    MediaProcessor,
)


class FakeStdin:
    """模拟子进程 stdin 管道，支持逐帧回调与模拟断管。"""

    def __init__(
        self,
        *,
        on_write: Any = None,
        break_on_frame: int | None = None,
    ) -> None:
        self.chunks: list[bytes] = []
        self.closed = False
        self.wait_closed_called = False
        self._on_write = on_write
        self._break_on_frame = break_on_frame

    def write(self, data: bytes) -> None:
        idx = len(self.chunks)
        if self._break_on_frame is not None and idx >= self._break_on_frame:
            raise BrokenPipeError("Simulated broken pipe.")
        raw = bytes(data)
        self.chunks.append(raw)
        if self._on_write is not None:
            self._on_write(idx, raw)

    async def drain(self) -> None:
        await asyncio.sleep(0)

    def close(self) -> None:
        self.closed = True

    async def wait_closed(self) -> None:
        self.wait_closed_called = True


class FakeStderr:
    """模拟子进程 stderr 异步流。"""

    def __init__(self, data: bytes = b"") -> None:
        self._buf = data
        self._pos = 0

    async def read(self, n: int = -1) -> bytes:
        if self._pos >= len(self._buf):
            return b""
        if n <= 0:
            chunk = self._buf[self._pos :]
            self._pos = len(self._buf)
            return chunk
        chunk = self._buf[self._pos : self._pos + n]
        self._pos += len(chunk)
        return chunk


class FakeProcess:
    """模拟 `asyncio.subprocess.Process`。"""

    def __init__(
        self,
        *,
        cmd: tuple[str, ...],
        returncode: int = 0,
        stderr_bytes: bytes = b"",
        output_bytes: bytes = b"fake-encoded-output",
        hang_on_wait: bool = False,
        on_write: Any = None,
        break_on_frame: int | None = None,
    ) -> None:
        self.cmd = cmd
        self.stdin = FakeStdin(on_write=on_write, break_on_frame=break_on_frame)
        self.stderr = FakeStderr(stderr_bytes)
        self._final_returncode = returncode
        self.returncode: int | None = None
        self._output_bytes = output_bytes
        self._hang_on_wait = hang_on_wait
        self.terminated = False
        self.killed = False
        self._done_event = asyncio.Event()

    async def wait(self) -> int:
        if self._hang_on_wait and not (self.terminated or self.killed):
            await self._done_event.wait()
        if self.returncode is None:
            if self._final_returncode == 0 and self._output_bytes:
                temp_path = Path(self.cmd[-1])
                temp_path.write_bytes(self._output_bytes)
            self.returncode = self._final_returncode
        return self.returncode

    def terminate(self) -> None:
        self.terminated = True
        self._final_returncode = -15
        self.returncode = -15
        self._done_event.set()

    def kill(self) -> None:
        self.killed = True
        self._final_returncode = -9
        self.returncode = -9
        self._done_event.set()


def _make_rgb_frame(width: int, height: int, fill: int = 128) -> bytes:
    return bytes([fill]) * (width * height * 3)


def _assert_no_temp_files(directory: Path) -> None:
    leftovers = [
        p.name for p in directory.iterdir() if p.name.startswith(".") and ".tmp." in p.name
    ]
    assert leftovers == [], f"Unexpected leftover temp files: {leftovers}"


async def test_encode_mp4_cli_args_and_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[FakeProcess] = []

    async def fake_exec(*cmd: str, **kwargs: Any) -> FakeProcess:
        assert kwargs["stdin"] == asyncio.subprocess.PIPE
        assert kwargs["stdout"] == asyncio.subprocess.DEVNULL
        assert kwargs["stderr"] == asyncio.subprocess.PIPE
        proc = FakeProcess(cmd=cmd, output_bytes=b"\x00\x00\x00\x18ftypmp42fake")
        captured.append(proc)
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    processor = MediaProcessor(ffmpeg_bin="mock-ffmpeg", ffmpeg_threads=2)
    out = tmp_path / "out.mp4"
    frames = [_make_rgb_frame(16, 12, i) for i in range(4)]

    result = await processor.encode_mp4_from_frames(frames, out, width=16, height=12, fps=24)

    assert result == out
    assert out.is_file() and out.read_bytes().startswith(b"\x00\x00\x00\x18ftyp")
    assert len(captured) == 1
    proc = captured[0]
    cmd = list(proc.cmd)
    assert cmd[0] == "mock-ffmpeg"
    assert "-threads" in cmd and cmd[cmd.index("-threads") + 1] == "2"
    assert "-c:v" in cmd and cmd[cmd.index("-c:v") + 1] == "libx264"
    assert "-preset" in cmd and cmd[cmd.index("-preset") + 1] == "veryfast"
    assert "-crf" in cmd and cmd[cmd.index("-crf") + 1] == "23"
    assert "-pix_fmt" in cmd
    # Input pix_fmt rgb24 and output pix_fmt yuv420p
    pix_indices = [i for i, v in enumerate(cmd) if v == "-pix_fmt"]
    assert [cmd[i + 1] for i in pix_indices] == ["rgb24", "yuv420p"]
    assert "-movflags" in cmd and cmd[cmd.index("-movflags") + 1] == "+faststart"
    assert "-i" in cmd and cmd[cmd.index("-i") + 1] == "pipe:0"
    assert "-s" in cmd and cmd[cmd.index("-s") + 1] == "16x12"
    assert "-r" in cmd and cmd[cmd.index("-r") + 1] == "24"
    assert "-f" in cmd
    assert cmd[cmd.index("-f") + 1] == "rawvideo"
    assert proc.cmd[-2] == "mp4"
    assert len(proc.stdin.chunks) == 4
    assert proc.stdin.closed and proc.stdin.wait_closed_called
    _assert_no_temp_files(tmp_path)


async def test_encode_gif_cli_args_and_thread_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[FakeProcess] = []

    async def fake_exec(*cmd: str, **kwargs: Any) -> FakeProcess:
        proc = FakeProcess(cmd=cmd, output_bytes=b"GIF89a\x01\x00\x01\x00fake")
        captured.append(proc)
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    processor = MediaProcessor(ffmpeg_bin="mock-ffmpeg", ffmpeg_threads=2)
    out = tmp_path / "out.gif"
    # Odd dimensions are valid for GIF
    frames = [_make_rgb_frame(15, 11, i) for i in range(3)]

    result = await processor.encode_gif_from_frames(
        frames,
        out,
        width=15,
        height=11,
        fps=12,
        ffmpeg_threads=1,
    )

    assert result == out
    assert out.read_bytes().startswith(b"GIF89a")
    cmd = list(captured[0].cmd)
    assert cmd[cmd.index("-threads") + 1] == "1"
    assert "-filter_complex" in cmd
    fc = cmd[cmd.index("-filter_complex") + 1]
    assert "palettegen=max_colors=128:stats_mode=diff" in fc
    assert "paletteuse=dither=bayer:bayer_scale=3" in fc
    assert "-loop" in cmd and cmd[cmd.index("-loop") + 1] == "0"
    assert "-s" in cmd and cmd[cmd.index("-s") + 1] == "15x11"
    assert "-r" in cmd and cmd[cmd.index("-r") + 1] == "12"
    assert cmd[-2] == "gif"
    _assert_no_temp_files(tmp_path)


async def test_streaming_sync_and_async_generators_no_buffering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    width, height = 8, 8
    expected_len = width * height * 3
    events: list[str] = []

    def on_write(idx: int, raw: bytes) -> None:
        assert len(raw) == expected_len
        events.append(f"write:{idx}")

    async def fake_exec(*cmd: str, **kwargs: Any) -> FakeProcess:
        return FakeProcess(cmd=cmd, on_write=on_write)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    processor = MediaProcessor(ffmpeg_bin="mock-ffmpeg")

    def sync_gen() -> Iterator[bytes]:
        for i in range(3):
            events.append(f"yield:{i}")
            yield _make_rgb_frame(width, height, i)

    await processor.encode_mp4_from_frames(
        sync_gen(), tmp_path / "sync.mp4", width=width, height=height
    )
    # Strict interleaving proves frames are streamed one by one, not materialized to list.
    assert events == ["yield:0", "write:0", "yield:1", "write:1", "yield:2", "write:2"]

    events.clear()

    async def async_gen() -> AsyncIterator[np.ndarray]:
        for i in range(3):
            events.append(f"ayield:{i}")
            await asyncio.sleep(0)
            yield np.full((height, width, 3), i, dtype=np.uint8)

    await processor.encode_mp4_from_frames(
        async_gen(), tmp_path / "async.mp4", width=width, height=height
    )
    assert events == ["ayield:0", "write:0", "ayield:1", "write:1", "ayield:2", "write:2"]


@pytest.mark.parametrize("w,h", [(15, 16), (16, 15), (17, 17)])
async def test_encode_mp4_rejects_odd_dimensions(tmp_path: Path, w: int, h: int) -> None:
    processor = MediaProcessor()
    with pytest.raises(ValueError, match="even dimensions"):
        await processor.encode_mp4_from_frames(
            [_make_rgb_frame(w, h)],
            tmp_path / "odd.mp4",
            width=w,
            height=h,
        )


@pytest.mark.parametrize("bad_threads", [0, 3, -1])
async def test_encode_rejects_invalid_ffmpeg_threads(tmp_path: Path, bad_threads: int) -> None:
    processor = MediaProcessor()
    with pytest.raises(ValueError, match="ffmpeg_threads"):
        await processor.encode_mp4_from_frames(
            [_make_rgb_frame(8, 8)],
            tmp_path / "bad.mp4",
            width=8,
            height=8,
            ffmpeg_threads=bad_threads,
        )


async def test_ffmpeg_not_found_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def raise_not_found(*cmd: str, **kwargs: Any) -> Any:
        raise FileNotFoundError("ffmpeg missing")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", raise_not_found)
    processor = MediaProcessor(ffmpeg_bin="nonexistent-ffmpeg")

    with pytest.raises(FFmpegNotFoundError, match="nonexistent-ffmpeg"):
        await processor.encode_mp4_from_frames(
            [_make_rgb_frame(8, 8)],
            tmp_path / "missing.mp4",
            width=8,
            height=8,
        )
    _assert_no_temp_files(tmp_path)


async def test_nonzero_exit_code_raises_and_cleans_temp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_exec(*cmd: str, **kwargs: Any) -> FakeProcess:
        temp_path = Path(cmd[-1])
        temp_path.write_bytes(b"partial-corrupt-data")
        return FakeProcess(
            cmd=cmd,
            returncode=1,
            stderr_bytes=b"Error opening encoder libx264",
            output_bytes=b"",
        )

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    processor = MediaProcessor(ffmpeg_bin="mock-ffmpeg")
    out = tmp_path / "fail.mp4"

    with pytest.raises(FFmpegEncodingError) as exc_info:
        await processor.encode_mp4_from_frames(
            [_make_rgb_frame(8, 8)],
            out,
            width=8,
            height=8,
        )

    assert exc_info.value.returncode == 1
    assert "libx264" in exc_info.value.stderr
    assert not out.exists()
    _assert_no_temp_files(tmp_path)


async def test_timeout_kills_process_and_cleans_temp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[FakeProcess] = []

    async def fake_exec(*cmd: str, **kwargs: Any) -> FakeProcess:
        temp_path = Path(cmd[-1])
        temp_path.write_bytes(b"partial-timeout-data")
        proc = FakeProcess(cmd=cmd, hang_on_wait=True, output_bytes=b"")
        captured.append(proc)
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    processor = MediaProcessor(ffmpeg_bin="mock-ffmpeg")
    out = tmp_path / "timeout.mp4"

    with pytest.raises(FFmpegEncodingError, match="timed out"):
        await processor.encode_mp4_from_frames(
            [_make_rgb_frame(8, 8)],
            out,
            width=8,
            height=8,
            timeout_sec=0.1,
        )

    assert captured[0].terminated or captured[0].killed
    assert not out.exists()
    _assert_no_temp_files(tmp_path)


async def test_empty_frame_stream_raises_and_cleans_temp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[FakeProcess] = []

    async def fake_exec(*cmd: str, **kwargs: Any) -> FakeProcess:
        proc = FakeProcess(cmd=cmd)
        captured.append(proc)
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    processor = MediaProcessor(ffmpeg_bin="mock-ffmpeg")
    out = tmp_path / "empty.mp4"

    with pytest.raises(FFmpegEncodingError, match="No frames"):
        await processor.encode_mp4_from_frames([], out, width=8, height=8)

    assert captured[0].killed or captured[0].terminated
    assert not out.exists()
    _assert_no_temp_files(tmp_path)


async def test_broken_pipe_raises_and_cleans_temp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_exec(*cmd: str, **kwargs: Any) -> FakeProcess:
        return FakeProcess(
            cmd=cmd,
            returncode=234,
            stderr_bytes=b"pipe closed early",
            output_bytes=b"",
            break_on_frame=1,
        )

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    processor = MediaProcessor(ffmpeg_bin="mock-ffmpeg")
    out = tmp_path / "pipe.mp4"

    with pytest.raises(FFmpegEncodingError, match="pipe closed") as exc_info:
        await processor.encode_mp4_from_frames(
            [_make_rgb_frame(8, 8), _make_rgb_frame(8, 8)],
            out,
            width=8,
            height=8,
        )

    assert exc_info.value.returncode == 234
    assert "pipe closed early" in exc_info.value.stderr
    assert not out.exists()
    _assert_no_temp_files(tmp_path)


async def test_wrong_frame_size_raises_and_cleans_temp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_exec(*cmd: str, **kwargs: Any) -> FakeProcess:
        return FakeProcess(cmd=cmd)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    processor = MediaProcessor(ffmpeg_bin="mock-ffmpeg")

    with pytest.raises(ValueError, match="Expected RGB24 frame"):
        await processor.encode_mp4_from_frames(
            [b"short"],
            tmp_path / "bad_frame.mp4",
            width=8,
            height=8,
        )
    _assert_no_temp_files(tmp_path)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed locally")
async def test_real_ffmpeg_encode_mp4_and_gif(tmp_path: Path) -> None:
    processor = MediaProcessor(ffmpeg_threads=2)
    width, height = 64, 64

    def make_frames() -> Iterator[bytes]:
        for i in range(12):
            arr = np.zeros((height, width, 3), dtype=np.uint8)
            arr[:, :, 0] = (i * 20) % 256
            arr[:, :, 1] = 100
            arr[:, :, 2] = 180
            yield arr.tobytes()

    mp4_path = tmp_path / "real.mp4"
    await processor.encode_mp4_from_frames(
        make_frames(), mp4_path, width=width, height=height, fps=12
    )
    mp4_bytes = mp4_path.read_bytes()
    assert len(mp4_bytes) > 100
    assert b"ftyp" in mp4_bytes[:32]

    gif_path = tmp_path / "real.gif"
    await processor.encode_gif_from_frames(
        make_frames(), gif_path, width=width, height=height, fps=12
    )
    gif_bytes = gif_path.read_bytes()
    assert len(gif_bytes) > 100
    assert gif_bytes.startswith((b"GIF87a", b"GIF89a"))
