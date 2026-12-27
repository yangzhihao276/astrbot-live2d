"""Wave 4 离线端到端集成测试：Colab Worker 客户端对接真实 `WorkerHttpServer` 与 `QueueManager`。"""

from __future__ import annotations

import ast
import asyncio
import io
import json
import logging
import pickle
import re
from pathlib import Path
from typing import Any

import aiohttp
import numpy as np
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from PIL import Image

from colab.liveportrait_worker import (
    ANIME_LIP_KP_INDICES,
    ANIME_TEMPLATE_VERSION,
    ANIME_WINK_EYE_KP_INDICES,
    ERR_GPU_OOM,
    ERR_NO_FACE_DETECTED,
    WORKER_CODE_VERSION,
    GpuOomError,
    InferenceFailedError,
    LivePortraitCliEngine,
    LivePortraitResidentEngine,
    LivePortraitWorker,
    NoFaceDetectedError,
    Safe25DPostProcessor,
    WorkerConfig,
    _build_h264_ffmpeg_cmd,
    _euler_deg_to_rot,
    build_face_protection_masks,
    classify_inference_error,
    generate_anime_motion_templates,
    resolve_driving_template,
    sample_v3_motion_spec,
)
from core.config import PluginConfig
from core.media_utils import MediaSigner, TempStorageCleaner
from core.models import EngineKind, MotionPreset, OutputFormat
from core.queue_manager import QueueManager
from core.worker_server import WorkerHttpServer

_TEST_TOKEN = "test-worker-token-wave4-unit-only"
_WRONG_TOKEN = "wrong-worker-token-wave4-unit-only"
_REPO_ROOT = Path(__file__).resolve().parent.parent
_NOTEBOOK_PATH = _REPO_ROOT / "colab" / "live2d_worker.ipynb"
_WORKER_SCRIPT_PATH = _REPO_ROOT / "colab" / "liveportrait_worker.py"


class _FakeClock:
    """确定性可推进假时钟。"""

    def __init__(self, start: float = 1_766_740_000.0) -> None:
        self._now = start

    def now(self) -> float:
        return self._now

    def advance(self, seconds: float) -> None:
        self._now += seconds


class _MockLocalEngine:
    """轻量本地 2.5D Mock 引擎（避免单测依赖宿主机 `ffmpeg`）。"""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def render(
        self,
        input_path: Path,
        output_path: Path,
        *,
        motion: MotionPreset,
        output_format: OutputFormat,
        options: Any = None,
    ) -> Path:
        self.calls.append(
            {
                "input_path": input_path,
                "output_path": output_path,
                "motion": motion,
                "output_format": output_format,
                "options": options,
            }
        )
        payload = (
            b"\x00\x00\x00\x18ftypmp42LOCAL25D"
            if output_format == OutputFormat.MP4
            else b"GIF89aLOCAL25D"
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(payload)
        return output_path


class _MockLivePortraitEngine:
    """可编程 LivePortrait 推理 Mock 引擎。"""

    def __init__(
        self,
        *,
        output_bytes: bytes = b"\x00\x00\x00\x18ftypmp42COLAB_GPU_OK",
        error: Exception | None = None,
        on_render: Any | None = None,
    ) -> None:
        self.output_bytes = output_bytes
        self.error = error
        self.on_render = on_render
        self.calls: list[dict[str, Any]] = []

    async def render(
        self,
        *,
        input_path: Path,
        output_path: Path,
        motion: str,
        output_format: str,
        max_image_side: int,
        driving_template: Path | None,
    ) -> Path:
        self.calls.append(
            {
                "input_path": input_path,
                "input_bytes": input_path.read_bytes(),
                "output_path": output_path,
                "motion": motion,
                "output_format": output_format,
                "max_image_side": max_image_side,
                "driving_template": driving_template,
            }
        )
        if self.on_render is not None:
            self.on_render()
        if self.error is not None:
            raise self.error
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(self.output_bytes)
        return output_path


def _make_sample_png(
    size: tuple[int, int] = (128, 128),
    color: tuple[int, int, int] = (80, 140, 220),
) -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", size, color=color)
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_server_stack(
    tmp_path: Path,
    *,
    clock: _FakeClock,
    worker_token: str = _TEST_TOKEN,
    enable_local_fallback: bool = True,
    gpu_task_timeout_sec: int = 90,
    heartbeat_timeout_sec: int = 30,
) -> tuple[
    PluginConfig,
    TempStorageCleaner,
    MediaSigner,
    _MockLocalEngine,
    QueueManager,
    WorkerHttpServer,
]:
    cfg = PluginConfig(
        worker_bind_host="127.0.0.1",
        worker_bind_port=6190,
        public_base_url="https://example.com/_l2d_api",
        worker_token=worker_token,
        heartbeat_timeout_sec=heartbeat_timeout_sec,
        gpu_task_timeout_sec=gpu_task_timeout_sec,
        enable_local_fallback=enable_local_fallback,
        user_cooldown_sec=0,
        daily_limit_per_user=0,
        temp_file_ttl_sec=600,
    )
    storage = TempStorageCleaner(tmp_path / "storage", ttl_sec=cfg.temp_file_ttl_sec)
    signer = MediaSigner(cfg.worker_token)
    local_engine = _MockLocalEngine()
    qm = QueueManager(
        cfg,
        storage,
        local_engine=local_engine,
        time_fn=clock.now,
    )
    server = WorkerHttpServer(cfg, qm, signer, storage)
    return cfg, storage, signer, local_engine, qm, server


def _make_worker_config(
    base_url: str,
    drive_root: Path,
    *,
    token: str = _TEST_TOKEN,
    heartbeat_interval_sec: float = 0.05,
    poll_timeout_sec: float = 0.2,
    idle_unassign_minutes: float = 20.0,
    enable_auto_unassign: bool = True,
) -> WorkerConfig:
    return WorkerConfig(
        api_base=base_url,
        worker_token=token,
        worker_id="colab-test-worker-01",
        drive_root=str(drive_root),
        heartbeat_interval_sec=heartbeat_interval_sec,
        poll_timeout_sec=poll_timeout_sec,
        idle_unassign_minutes=idle_unassign_minutes,
        enable_auto_unassign=enable_auto_unassign,
    )


async def _wait_until(predicate: Any, timeout: float = 3.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("Timed out waiting for condition.")


# ---------------------------------------------------------------------------
# 1. 端到端主链路：心跳 -> 入队 -> 拉取 -> 下载原图 -> 推理 -> 回传 -> 签名下载
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("output_format", "expected_content_type", "expected_bytes"),
    [
        (OutputFormat.MP4, "video/mp4", b"\x00\x00\x00\x18ftypmp42GPU_MP4_RESULT"),
        (OutputFormat.GIF, "image/gif", b"GIF89a\x01\x00\x01\x00GPU_GIF_RESULT"),
    ],
)
async def test_e2e_gpu_happy_path_and_signed_media_download(
    tmp_path: Path,
    output_format: OutputFormat,
    expected_content_type: str,
    expected_bytes: bytes,
) -> None:
    clock = _FakeClock()
    drive_root = tmp_path / "drive"
    templates = drive_root / "driving_templates"
    templates.mkdir(parents=True)
    (templates / "smile.mp4").write_bytes(b"smile-template")
    (templates / "idle.mp4").write_bytes(b"idle-template")

    _cfg, _storage, signer, local_engine, qm, server = _make_server_stack(
        tmp_path, clock=clock
    )
    mock_gpu = _MockLivePortraitEngine(output_bytes=expected_bytes)
    cleanup_calls = 0

    def _cleanup() -> None:
        nonlocal cleanup_calls
        cleanup_calls += 1

    async with TestServer(server.create_app()) as test_server:
        base_url = str(test_server.make_url("")).rstrip("/")
        worker_cfg = _make_worker_config(base_url, drive_root)
        worker = LivePortraitWorker(
            worker_cfg,
            engine=mock_gpu,
            time_fn=clock.now,
            gpu_probe_fn=lambda: ("Tesla T4", 12800, ["liveportrait_anime"]),
            cuda_cleanup_fn=_cleanup,
        )

        worker_task = asyncio.create_task(worker.run())
        try:
            await _wait_until(lambda: qm.is_worker_online())
            snap = qm.get_status_snapshot()
            assert snap["heartbeat"]["gpu_name"] == "Tesla T4"
            assert snap["heartbeat"]["vram_free_mb"] == 12800

            result = await qm.submit_task(
                "user-alpha",
                _make_sample_png(),
                motion=MotionPreset.SMILE,
                output_format=output_format,
            )

            assert result.engine == EngineKind.COLAB_LIVEPORTRAIT
            assert result.output_format == output_format
            assert result.fallback_reason is None
            assert result.bytes_size == len(expected_bytes)
            assert local_engine.calls == []
            assert len(mock_gpu.calls) == 1
            assert mock_gpu.calls[0]["motion"] == "smile"
            assert mock_gpu.calls[0]["output_format"] == output_format.value
            assert mock_gpu.calls[0]["driving_template"] == templates / "smile.mp4"
            assert mock_gpu.calls[0]["input_bytes"].startswith(b"\x89PNG")
            # 服务端在 /result 返回前即已唤醒 submit_task；等待 Worker finally 完成清理
            await _wait_until(lambda: cleanup_calls == 1)
            assert cleanup_calls == 1

            # 通过真实签名 URL 下载成品并逐字节验真
            signed_url = signer.build_signed_url(
                base_url, result.media_id, ttl_sec=120, now=clock.now()
            )
            async with aiohttp.ClientSession() as client:
                async with client.get(signed_url) as resp:
                    assert resp.status == 200
                    assert resp.headers["Content-Type"] == expected_content_type
                    assert resp.headers["X-Content-Type-Options"] == "nosniff"
                    assert await resp.read() == expected_bytes
        finally:
            worker.request_stop()
            await asyncio.wait_for(worker_task, timeout=3.0)
            await qm.close()


# ---------------------------------------------------------------------------
# 2. 驱动模板匹配与回退
# ---------------------------------------------------------------------------
def test_resolve_driving_template_fallback_and_errors(tmp_path: Path) -> None:
    drive_root = tmp_path / "drive"
    templates = drive_root / "driving_templates"
    templates.mkdir(parents=True)

    # 两者皆缺失 -> InferenceFailedError
    with pytest.raises(InferenceFailedError):
        resolve_driving_template(drive_root, "smile")

    # 仅有 idle.mp4 -> 回退 idle.mp4
    idle_path = templates / "idle.mp4"
    idle_path.write_bytes(b"idle-video")
    assert resolve_driving_template(drive_root, "smile") == idle_path
    assert resolve_driving_template(drive_root, "idle") == idle_path

    # 存在指定动作模板 -> 优先命中指定动作
    wink_path = templates / "wink.mp4"
    wink_path.write_bytes(b"wink-video")
    assert resolve_driving_template(drive_root, "WINK") == wink_path
    assert resolve_driving_template(drive_root, "nod") == idle_path

    # 非法路径穿越动作名 -> InferenceFailedError
    with pytest.raises(InferenceFailedError):
        resolve_driving_template(drive_root, "../secret")


def test_classify_inference_error_markers() -> None:
    oom_err = classify_inference_error("RuntimeError: CUDA out of memory. Tried to allocate 2 GiB")
    assert isinstance(oom_err, GpuOomError)
    assert oom_err.error_code == ERR_GPU_OOM
    assert oom_err.fallback_recommended is True

    no_face_err = classify_inference_error("ValueError: No frontal face landmarks detected")
    assert isinstance(no_face_err, NoFaceDetectedError)
    assert no_face_err.error_code == ERR_NO_FACE_DETECTED
    assert no_face_err.fallback_recommended is True

    generic_err = classify_inference_error("AssertionError: unexpected shape mismatch")
    assert isinstance(generic_err, InferenceFailedError)
    assert generic_err.error_code == "ERR_INFERENCE_FAILED"


# ---------------------------------------------------------------------------
# 3. 无正脸 /fail 即时降级至本地 2.5D
# ---------------------------------------------------------------------------
async def test_no_face_detected_triggers_immediate_local_fallback(tmp_path: Path) -> None:
    clock = _FakeClock()
    drive_root = tmp_path / "drive"
    _cfg, _storage, _signer, local_engine, qm, server = _make_server_stack(
        tmp_path, clock=clock, enable_local_fallback=True
    )
    mock_gpu = _MockLivePortraitEngine(
        error=NoFaceDetectedError("Over-shoulder profile: no frontal face.")
    )

    async with TestServer(server.create_app()) as test_server:
        base_url = str(test_server.make_url("")).rstrip("/")
        worker = LivePortraitWorker(
            _make_worker_config(base_url, drive_root),
            engine=mock_gpu,
            time_fn=clock.now,
            gpu_probe_fn=lambda: ("Tesla T4", 12000, ["liveportrait_anime"]),
            cuda_cleanup_fn=lambda: None,
        )
        worker_task = asyncio.create_task(worker.run())
        try:
            await _wait_until(lambda: qm.is_worker_online())
            result = await qm.submit_task(
                "user-profile",
                _make_sample_png(),
                motion=MotionPreset.BLINK,
                output_format=OutputFormat.MP4,
            )

            assert result.engine == EngineKind.LOCAL_25D
            assert result.fallback_reason == ERR_NO_FACE_DETECTED
            assert len(local_engine.calls) == 1
            task_snapshot = qm.get_task(result.task_id)
            assert task_snapshot is not None
            assert task_snapshot.fallback_reason == ERR_NO_FACE_DETECTED
        finally:
            worker.request_stop()
            await asyncio.wait_for(worker_task, timeout=3.0)
            await qm.close()


# ---------------------------------------------------------------------------
# 4. GPU OOM 失败：清理显存 + 上报 ERR_GPU_OOM + 自动降级
# ---------------------------------------------------------------------------
async def test_gpu_oom_cleans_cuda_and_triggers_fallback(tmp_path: Path) -> None:
    clock = _FakeClock()
    drive_root = tmp_path / "drive"
    _cfg, _storage, _signer, local_engine, qm, server = _make_server_stack(
        tmp_path, clock=clock, enable_local_fallback=True
    )
    mock_gpu = _MockLivePortraitEngine(error=GpuOomError("CUDA OOM competing with port 8000."))
    cleanup_calls = 0

    def _cuda_cleanup() -> None:
        nonlocal cleanup_calls
        cleanup_calls += 1

    async with TestServer(server.create_app()) as test_server:
        base_url = str(test_server.make_url("")).rstrip("/")
        worker = LivePortraitWorker(
            _make_worker_config(base_url, drive_root),
            engine=mock_gpu,
            time_fn=clock.now,
            gpu_probe_fn=lambda: ("Tesla T4", 512, ["liveportrait_anime"]),
            cuda_cleanup_fn=_cuda_cleanup,
        )
        worker_task = asyncio.create_task(worker.run())
        try:
            await _wait_until(lambda: qm.is_worker_online())
            result = await qm.submit_task(
                "user-oom",
                _make_sample_png(),
                motion=MotionPreset.NOD,
                output_format=OutputFormat.MP4,
            )

            assert result.engine == EngineKind.LOCAL_25D
            assert result.fallback_reason == ERR_GPU_OOM
            assert len(local_engine.calls) == 1
            assert cleanup_calls == 1
        finally:
            worker.request_stop()
            await asyncio.wait_for(worker_task, timeout=3.0)
            await qm.close()


# ---------------------------------------------------------------------------
# 5. 空闲超时严格顺序：先发送 draining 心跳，再调用 unassign()
# ---------------------------------------------------------------------------
async def test_idle_timeout_sends_draining_strictly_before_unassign(tmp_path: Path) -> None:
    clock = _FakeClock()
    drive_root = tmp_path / "drive"
    _cfg, _storage, _signer, local_engine, qm, server = _make_server_stack(
        tmp_path, clock=clock, enable_local_fallback=True
    )

    events: list[str] = []
    original_record_hb = qm.record_heartbeat

    def _wrapped_record_heartbeat(**kwargs: Any) -> Any:
        status = kwargs.get("status")
        if status == "draining":
            events.append("heartbeat:draining")
        return original_record_hb(**kwargs)

    qm.record_heartbeat = _wrapped_record_heartbeat  # type: ignore[method-assign]

    def _mock_unassign() -> None:
        events.append("runtime:unassign")

    async with TestServer(server.create_app()) as test_server:
        base_url = str(test_server.make_url("")).rstrip("/")
        worker = LivePortraitWorker(
            _make_worker_config(
                base_url,
                drive_root,
                heartbeat_interval_sec=0.05,
                poll_timeout_sec=0.1,
                idle_unassign_minutes=20.0,
                enable_auto_unassign=True,
            ),
            engine=_MockLivePortraitEngine(),
            time_fn=clock.now,
            unassign_fn=_mock_unassign,
            gpu_probe_fn=lambda: ("Tesla T4", 12800, ["liveportrait_anime"]),
            cuda_cleanup_fn=lambda: None,
        )

        worker_task = asyncio.create_task(worker.run())
        await _wait_until(lambda: qm.is_worker_online())

        # 推进假时钟超过 IDLE_UNASSIGN_MINUTES（20 min = 1200s）
        clock.advance(1205.0)
        await asyncio.wait_for(worker_task, timeout=3.0)

        assert worker.unassign_called is True
        assert events == ["heartbeat:draining", "runtime:unassign"]
        assert events.index("heartbeat:draining") < events.index("runtime:unassign")
        assert qm.is_worker_online() is False

        # 释放后新任务立即直切本地 2.5D 降级
        fallback_result = await qm.submit_task(
            "user-after-drain",
            _make_sample_png(),
            motion=MotionPreset.IDLE,
            output_format=OutputFormat.MP4,
        )
        assert fallback_result.engine == EngineKind.LOCAL_25D
        assert fallback_result.fallback_reason == "worker_draining"
        assert len(local_engine.calls) == 1
        await qm.close()


# ---------------------------------------------------------------------------
# 6. 410 过期容错与 401 鉴权失败退出（不泄露 Token）
# ---------------------------------------------------------------------------
async def test_410_expired_task_safely_discarded_and_does_not_crash(tmp_path: Path) -> None:
    clock = _FakeClock()
    drive_root = tmp_path / "drive"
    poll_count = 0
    input_410_seen = False
    result_410_seen = False

    async def _handle_hb(request: web.Request) -> web.Response:
        del request
        return web.json_response(
            {
                "ok": True,
                "server_time": clock.now(),
                "recommended_heartbeat_sec": 10,
                "recommended_poll_sec": 20,
            }
        )

    async def _handle_poll(request: web.Request) -> web.Response:
        nonlocal poll_count
        del request
        poll_count += 1
        if poll_count == 1:
            return web.json_response(
                {
                    "task_id": "t_stale_input",
                    "motion": "idle",
                    "output_format": "mp4",
                    "max_image_side": 720,
                    "input_path": "/worker/tasks/t_stale_input/input",
                    "deadline_ts": clock.now() + 90.0,
                }
            )
        if poll_count == 2:
            return web.json_response(
                {
                    "task_id": "t_stale_result",
                    "motion": "smile",
                    "output_format": "mp4",
                    "max_image_side": 720,
                    "input_path": "/worker/tasks/t_stale_result/input",
                    "deadline_ts": clock.now() + 90.0,
                }
            )
        return web.Response(status=204)

    async def _handle_input(request: web.Request) -> web.Response:
        nonlocal input_410_seen
        if request.match_info["task_id"] == "t_stale_input":
            input_410_seen = True
            return web.json_response(
                {"ok": False, "error_code": "ERR_TASK_EXPIRED", "message": "expired"},
                status=410,
            )
        return web.Response(body=_make_sample_png(), content_type="image/png", status=200)

    async def _handle_result(request: web.Request) -> web.Response:
        nonlocal result_410_seen
        del request
        result_410_seen = True
        return web.json_response(
            {"ok": False, "error_code": "ERR_TASK_EXPIRED", "message": "late result"},
            status=410,
        )

    app = web.Application()
    app.router.add_post("/worker/heartbeat", _handle_hb)
    app.router.add_post("/worker/poll", _handle_poll)
    app.router.add_get("/worker/tasks/{task_id}/input", _handle_input)
    app.router.add_post("/worker/tasks/{task_id}/result", _handle_result)

    mock_gpu = _MockLivePortraitEngine()
    async with TestServer(app) as test_server:
        base_url = str(test_server.make_url("")).rstrip("/")
        worker = LivePortraitWorker(
            _make_worker_config(base_url, drive_root, enable_auto_unassign=False),
            engine=mock_gpu,
            time_fn=clock.now,
            gpu_probe_fn=lambda: ("Tesla T4", 10000, ["liveportrait_anime"]),
            cuda_cleanup_fn=lambda: None,
        )
        worker_task = asyncio.create_task(worker.run())
        await _wait_until(lambda: input_410_seen and result_410_seen and poll_count >= 3)
        worker.request_stop()
        await asyncio.wait_for(worker_task, timeout=3.0)

    # t_stale_input 返回 410 后绝不调用推理；只有 t_stale_result 执行了推理
    assert len(mock_gpu.calls) == 1
    assert mock_gpu.calls[0]["motion"] == "smile"
    assert worker.auth_failed is False


async def test_401_unauthorized_stops_worker_without_leaking_token(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    clock = _FakeClock()
    drive_root = tmp_path / "drive"
    _cfg, _storage, _signer, _local_engine, qm, server = _make_server_stack(
        tmp_path, clock=clock, worker_token=_TEST_TOKEN
    )

    caplog.set_level(logging.DEBUG, logger="astrbot_live2d.colab_worker")
    async with TestServer(server.create_app()) as test_server:
        base_url = str(test_server.make_url("")).rstrip("/")
        worker = LivePortraitWorker(
            _make_worker_config(base_url, drive_root, token=_WRONG_TOKEN),
            engine=_MockLivePortraitEngine(),
            time_fn=clock.now,
            gpu_probe_fn=lambda: ("Tesla T4", 10000, ["liveportrait_anime"]),
            cuda_cleanup_fn=lambda: None,
        )
        await asyncio.wait_for(worker.run(), timeout=3.0)

    assert worker.auth_failed is True
    assert worker.unassign_called is False
    assert _WRONG_TOKEN not in caplog.text
    assert _TEST_TOKEN not in caplog.text
    await qm.close()


# ---------------------------------------------------------------------------
# 7. 配置脱敏、独立性检查与 Notebook nbformat 4 合规校验
# ---------------------------------------------------------------------------
def test_worker_config_masks_token_and_clamps_poll_timeout() -> None:
    secret = "super-secret-unit-token-99999"
    cfg = WorkerConfig.from_env(
        {
            "L2D_API_BASE": "https://example.com/_l2d_api///",
            "WORKER_TOKEN": secret,
            "WORKER_ID": "colab-unit-01",
            "POLL_TIMEOUT_SEC": "60",
            "IDLE_UNASSIGN_MINUTES": "15",
            "ENABLE_AUTO_UNASSIGN": "true",
        }
    )

    assert cfg.api_base == "https://example.com/_l2d_api"
    assert cfg.poll_timeout_sec == 25.0
    assert cfg.idle_unassign_minutes == 15.0
    assert cfg.enable_auto_unassign is True

    safe_dict = cfg.to_safe_dict()
    assert safe_dict["worker_token"] == "***"
    assert secret not in repr(cfg)
    assert secret not in json.dumps(safe_dict)


def test_worker_script_is_standalone_without_core_or_astrbot_imports() -> None:
    source = _WORKER_SCRIPT_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    top_level_imports: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_level_imports.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_level_imports.add(node.module.split(".")[0])

    assert "core" not in top_level_imports
    assert "astrbot" not in top_level_imports
    assert "torch" not in top_level_imports


def test_colab_notebook_nbformat4_and_compliance() -> None:
    raw = _NOTEBOOK_PATH.read_text(encoding="utf-8")
    nb = json.loads(raw)

    assert nb["nbformat"] == 4
    assert nb["nbformat_minor"] == 5
    assert isinstance(nb.get("cells"), list) and len(nb["cells"]) == 4

    code_cells = [cell for cell in nb["cells"] if cell.get("cell_type") == "code"]
    assert len(code_cells) == 3

    first_code = "".join(code_cells[0]["source"])
    assert "os.path.exists('/content/drive/MyDrive')" in first_code
    assert "drive.mount('/content/drive')" in first_code

    prep_code = "".join(code_cells[1]["source"])
    assert 'TARGET_WORKER_VERSION = "3.0.0"' in prep_code
    assert "TARGET_TEMPLATE_VERSION = 3" in prep_code
    assert "FORCE_REFRESH_WORKER" in prep_code
    assert "WORKER_CODE_VERSION" in prep_code
    expected_raw_url = (
        "raw.githubusercontent.com/yangzhihao276/astrbot-live2d/main/"
        "colab/liveportrait_worker.py"
    )
    assert expected_raw_url in prep_code.replace('"\n    "', "")

    all_code = "\n".join("".join(cell["source"]) for cell in code_cells)
    assert "/content/drive/MyDrive/astrbot_live2d" in all_code
    assert "/content/liveportrait_local" in all_code
    assert "--exclude=pretrained_weights/liveportrait_animals" in all_code
    assert "ENABLE_RESIDENT_ENGINE" in all_code
    assert "ENABLE_HYBRID_POSTPROCESS" in all_code
    assert "google.colab" in all_code and "userdata" in all_code
    assert "L2D_API_BASE" in all_code
    assert "WORKER_TOKEN" in all_code

    # 基础脱敏检查：不含明文公网 IPv4（允许 127.0.0.1），不含常见真实密钥前缀
    for match in re.findall(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", raw):
        assert match in {"127.0.0.1", "0.0.0.0"}, f"Unexpected IPv4 in notebook: {match}"
    assert "sk-" not in raw
    assert "BEGIN PRIVATE KEY" not in raw


# ---------------------------------------------------------------------------
# 8. v3 官方欧拉角公式、零畸变 .pkl 运动模板、优先解析与 CLI 降级参数测试
# ---------------------------------------------------------------------------
def test_euler_deg_to_rot_matches_official_liveportrait_formula() -> None:
    import math

    assert WORKER_CODE_VERSION == "3.0.0"
    for pitch, yaw, roll in ((0.0, 0.0, 0.0), (2.5, -1.0, 0.7), (12.0, -25.0, 8.5)):
        R = _euler_deg_to_rot(pitch, yaw, roll)
        assert R.shape == (3, 3)
        assert R.dtype == np.float32
        # 正交性与行列式 +1
        assert np.allclose(R @ R.T, np.eye(3, dtype=np.float32), atol=1e-5)
        assert math.isclose(float(np.linalg.det(R)), 1.0, abs_tol=1e-5)

        rx, ry, rz = map(math.radians, (pitch, yaw, roll))
        rot_x = np.array(
            [[1, 0, 0], [0, math.cos(rx), -math.sin(rx)], [0, math.sin(rx), math.cos(rx)]],
            dtype=np.float32,
        )
        rot_y = np.array(
            [[math.cos(ry), 0, math.sin(ry)], [0, 1, 0], [-math.sin(ry), 0, math.cos(ry)]],
            dtype=np.float32,
        )
        rot_z = np.array(
            [[math.cos(rz), -math.sin(rz), 0], [math.sin(rz), math.cos(rz), 0], [0, 0, 1]],
            dtype=np.float32,
        )
        expected = (rot_z @ rot_y @ rot_x).T.astype(np.float32)
        assert np.allclose(R, expected, atol=1e-6)


def test_generate_anime_motion_templates_schema_and_zero_lips(tmp_path: Path) -> None:
    templates_dir = tmp_path / "driving_templates"
    generated = generate_anime_motion_templates(templates_dir)
    assert set(generated.keys()) == {"idle", "blink", "smile", "nod", "wink"}

    loaded: dict[str, dict[str, Any]] = {}
    for motion, pkl_path in generated.items():
        assert pkl_path.name == f"{motion}.pkl"
        assert pkl_path.is_file()
        with pkl_path.open("rb") as fp:
            data = pickle.load(fp)
        loaded[motion] = data

        assert data["template_version"] == ANIME_TEMPLATE_VERSION == 3
        assert data["n_frames"] == 75
        assert data["output_fps"] == 25
        assert len(data["motion"]) == 75
        assert len(data["c_eyes_lst"]) == 75
        assert len(data["c_lip_lst"]) == 75

        # 第 0 帧严格中性态
        frame0 = data["motion"][0]
        assert np.allclose(frame0["R"], np.eye(3, dtype=np.float32).reshape(1, 3, 3))
        assert np.allclose(frame0["exp"], 0.0)
        assert np.allclose(frame0["t"], 0.0)
        assert np.allclose(frame0["scale"], np.array([[1.0]], dtype=np.float32))

        # 第 74 帧平滑回到中性态（嘴唇/表情均归零）
        frame_last = data["motion"][-1]
        assert np.allclose(frame_last["exp"], 0.0, atol=2e-4)
        assert float(np.max(np.abs(frame_last["R"] - np.eye(3, dtype=np.float32)))) < 0.01

        # 必须包含 c_eyes_lst 与 c_lip_lst 避免 LivePortrait KeyError
        assert np.allclose(data["c_eyes_lst"][0], np.array([[0.35, 0.35]], dtype=np.float32))
        assert np.allclose(data["c_lip_lst"][0], np.array([[0.0]], dtype=np.float32))

        all_exps = np.stack([f["exp"][0] for f in data["motion"]], axis=0)
        # v3 全局安全护栏：无 kp[3/7] 非平衡扰动、无 gaze_x 眼眶横拉
        assert float(np.max(np.abs(all_exps[:, [3, 7], :]))) == 0.0
        assert float(np.max(np.abs(all_exps[:, [11, 15], 0]))) == 0.0

        # 非 smile 动作的嘴唇 6 个关键点在全部 75 帧中严格全 0
        if motion != "smile":
            lip_slice = all_exps[:, list(ANIME_LIP_KP_INDICES), :]
            assert float(np.max(np.abs(lip_slice))) == 0.0

    # wink.pkl 仅激活 [11, 13, 1]，其余关键点全 0
    wink_exps = np.stack([f["exp"][0] for f in loaded["wink"]["motion"]], axis=0)
    assert float(np.max(np.abs(wink_exps[:, list(ANIME_WINK_EYE_KP_INDICES), 1]))) > 0.0
    other_idx = [i for i in range(21) if i not in ANIME_WINK_EYE_KP_INDICES]
    assert float(np.max(np.abs(wink_exps[:, other_idx, :]))) == 0.0

    # blink.pkl 双眼对称眨眼
    blink_exps = np.stack([f["exp"][0] for f in loaded["blink"]["motion"]], axis=0)
    assert float(np.max(np.abs(blink_exps[:, 11, 1]))) > 0.0
    assert np.allclose(blink_exps[:, 11, 1], blink_exps[:, 15, 1])
    assert np.allclose(blink_exps[:, 13, 1], blink_exps[:, 16, 1])

    # nod.pkl 温和俯仰点头（~2.5°）
    nod_rot = np.stack([f["R"][0] for f in loaded["nod"]["motion"]], axis=0)
    assert 0.03 <= float(np.max(np.abs(nod_rot - np.eye(3, dtype=np.float32)))) <= 0.08

    # smile.pkl 闭口/微扬微笑（kp[14].y=-0.007, kp[20].y=-0.010），严格锁零 kp[19] 与 kp[17]
    smile_exps = np.stack([f["exp"][0] for f in loaded["smile"]["motion"]], axis=0)
    assert np.isclose(float(np.min(smile_exps[:, 14, 1])), -0.007, atol=5e-4)
    assert np.isclose(float(np.min(smile_exps[:, 20, 1])), -0.010, atol=5e-4)
    assert float(np.max(np.abs(smile_exps[:, 17, :]))) == 0.0
    assert float(np.max(np.abs(smile_exps[:, 19, :]))) == 0.0

    # overwrite=False 不覆盖已有自定义文件
    sentinel = b"CUSTOM_SENTINEL"
    (templates_dir / "wink.pkl").write_bytes(sentinel)
    generate_anime_motion_templates(templates_dir, overwrite=False)
    assert (templates_dir / "wink.pkl").read_bytes() == sentinel


def test_resolve_driving_template_supports_pkl_and_mp4_priority(tmp_path: Path) -> None:
    templates_dir = tmp_path / "driving_templates"
    templates_dir.mkdir(parents=True)

    idle_mp4 = templates_dir / "idle.mp4"
    idle_mp4.write_bytes(b"mp4")
    assert resolve_driving_template(tmp_path, "wink") == idle_mp4

    idle_pkl = templates_dir / "idle.pkl"
    idle_pkl.write_bytes(b"pkl")
    assert resolve_driving_template(tmp_path, "wink") == idle_pkl

    wink_mp4 = templates_dir / "wink.mp4"
    wink_mp4.write_bytes(b"mp4")
    assert resolve_driving_template(tmp_path, "wink") == wink_mp4

    wink_pkl = templates_dir / "wink.pkl"
    wink_pkl.write_bytes(b"pkl")
    assert resolve_driving_template(tmp_path, "wink") == wink_pkl

    with pytest.raises(InferenceFailedError):
        resolve_driving_template(tmp_path, "../evil")


def test_liveportrait_cli_engine_builds_anime_motion_args(tmp_path: Path) -> None:
    engine = LivePortraitCliEngine(drive_root=tmp_path)
    script_path = tmp_path / "inference.py"
    input_path = tmp_path / "in.png"
    work_dir = tmp_path / "out"

    # wink + .mp4 -> animation_region eyes, multiplier 0.70, scale 2.3, det_thresh 0.30
    cmd_wink_mp4, region_w_mp4, mult_w_mp4 = engine._build_inference_cmd(
        script_path=script_path,
        input_path=input_path,
        driving_template=tmp_path / "wink.mp4",
        work_dir=work_dir,
        motion="wink",
    )
    assert region_w_mp4 == "eyes"
    assert mult_w_mp4 == pytest.approx(0.70)
    assert "--det_thresh" in cmd_wink_mp4
    assert cmd_wink_mp4[cmd_wink_mp4.index("--det_thresh") + 1] == "0.3"
    assert "--scale" in cmd_wink_mp4 and cmd_wink_mp4[cmd_wink_mp4.index("--scale") + 1] == "2.3"
    assert "--no_flag_normalize_lip" in cmd_wink_mp4
    assert "--driving_option" in cmd_wink_mp4 and "expression-friendly" in cmd_wink_mp4
    assert "--flag_do_crop" in cmd_wink_mp4
    assert "--flag_stitching" in cmd_wink_mp4
    assert "--flag_pasteback" in cmd_wink_mp4
    assert "--flag_relative_motion" in cmd_wink_mp4
    assert cmd_wink_mp4[cmd_wink_mp4.index("--animation_region") + 1] == "eyes"
    assert cmd_wink_mp4[cmd_wink_mp4.index("--driving_multiplier") + 1] == "0.7"

    # wink + .pkl -> animation_region all
    cmd_wink_pkl, region_w_pkl, mult_w_pkl = engine._build_inference_cmd(
        script_path=script_path,
        input_path=input_path,
        driving_template=tmp_path / "wink.pkl",
        work_dir=work_dir,
        motion="wink",
    )
    assert region_w_pkl == "all"
    assert mult_w_pkl == pytest.approx(0.70)
    assert cmd_wink_pkl[cmd_wink_pkl.index("--animation_region") + 1] == "all"

    # nod + .mp4 -> animation_region pose, multiplier 0.70
    cmd_nod_mp4, region_n_mp4, mult_n_mp4 = engine._build_inference_cmd(
        script_path=script_path,
        input_path=input_path,
        driving_template=tmp_path / "nod.mp4",
        work_dir=work_dir,
        motion="nod",
    )
    assert region_n_mp4 == "pose"
    assert mult_n_mp4 == pytest.approx(0.70)
    assert cmd_nod_mp4[cmd_nod_mp4.index("--animation_region") + 1] == "pose"
    assert engine.subprocess_timeout_sec == pytest.approx(85.0)


async def test_worker_failure_logs_warning_without_token(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    clock = _FakeClock()
    drive_root = tmp_path / "drive"
    _cfg, _storage, _signer, _local_engine, qm, server = _make_server_stack(
        tmp_path, clock=clock, enable_local_fallback=True
    )
    mock_gpu = _MockLivePortraitEngine(
        error=InferenceFailedError(f"Subprocess timed out token={_TEST_TOKEN}")
    )

    caplog.set_level(logging.WARNING, logger="astrbot_live2d.colab_worker")
    async with TestServer(server.create_app()) as test_server:
        base_url = str(test_server.make_url("")).rstrip("/")
        worker = LivePortraitWorker(
            _make_worker_config(base_url, drive_root),
            engine=mock_gpu,
            time_fn=clock.now,
            gpu_probe_fn=lambda: ("Tesla T4", 4096, ["liveportrait_anime"]),
            cuda_cleanup_fn=lambda: None,
        )
        worker_task = asyncio.create_task(worker.run())
        try:
            await _wait_until(lambda: qm.is_worker_online())
            result = await qm.submit_task(
                "user-warn",
                _make_sample_png(),
                motion=MotionPreset.IDLE,
                output_format=OutputFormat.MP4,
            )
            assert result.engine == EngineKind.LOCAL_25D
        finally:
            worker.request_stop()
            await asyncio.wait_for(worker_task, timeout=3.0)
            await qm.close()

    warning_logs = [
        rec.getMessage() for rec in caplog.records if rec.levelno == logging.WARNING
    ]
    assert any("ERR_INFERENCE_FAILED" in msg and "failed" in msg for msg in warning_logs)
    assert all(_TEST_TOKEN not in msg for msg in warning_logs)


# ---------------------------------------------------------------------------
# 9. v3 直驱常驻显存引擎与 203 点精确人脸硬保护 Safe 2.5D 离线单测
# ---------------------------------------------------------------------------
def _make_fake_203_landmarks(
    cx: float = 128.0,
    cy: float = 110.0,
    rx: float = 34.0,
    ry: float = 42.0,
) -> np.ndarray:
    angles = np.linspace(0.0, 2.0 * np.pi, 203, endpoint=False, dtype=np.float32)
    r_scale = 0.72 + 0.28 * np.cos(angles * 3.0)
    xs = cx + rx * r_scale * np.cos(angles)
    ys = cy + ry * r_scale * np.sin(angles)
    return np.stack([xs, ys], axis=1).astype(np.float32)


def test_v3_motion_spec_and_resident_engine_offline_mock(tmp_path: Path) -> None:
    from types import SimpleNamespace

    # 1. 验证分级检测阈值 0.35 -> 0.25（绝不再压到 0.1）
    lp_dir = tmp_path / "lp_local"
    lp_dir.mkdir(parents=True)
    (lp_dir / "inference.py").write_text("# stub\n", encoding="utf-8")

    attempted_thresh: list[float] = []
    lmk_ori = _make_fake_203_landmarks(160.0, 120.0, 40.0, 50.0)

    class _FakeCropper:
        def __init__(self) -> None:
            self.crop_cfg = SimpleNamespace(scale=1.5, det_thresh=0.5, flag_do_rot=False)

        def crop_source_image(self, img_rgb: Any, crop_cfg: Any) -> dict[str, Any] | None:
            del img_rgb
            attempted_thresh.append(float(crop_cfg.det_thresh))
            if float(crop_cfg.det_thresh) > 0.30:
                return None  # 模拟 0.35 未检出，触发降级到 0.25
            return {
                "img_crop_256x256": np.zeros((256, 256, 3), dtype=np.uint8),
                "lmk_crop": lmk_ori,
                "M_c2o": np.array([[99.0, 0.0, 5000.0], [0.0, 99.0, 5000.0]], dtype=np.float32),
            }

    resident = LivePortraitResidentEngine(
        drive_root=tmp_path,
        liveportrait_dir=lp_dir,
        enable_hybrid_postprocess=True,
        engine_factory=lambda _p: SimpleNamespace(
            wrapper=SimpleNamespace(),
            cropper=_FakeCropper(),
            crop_cfg=SimpleNamespace(scale=1.5, det_thresh=0.5, flag_do_rot=False),
            inf_cfg=SimpleNamespace(),
        ),
    )
    assert resident.is_loaded is False
    bundle = resident.load()
    assert resident.is_loaded is True

    crop_info, used_thresh = resident._crop_with_staged_thresh(
        bundle.cropper, bundle.crop_cfg, np.zeros((300, 320, 3), dtype=np.uint8)
    )
    assert attempted_thresh == [0.35, 0.25]
    assert used_thresh == pytest.approx(0.25)
    # 绝不再乘 M_c2o：直接取回原图坐标 203 点
    extracted_lmk = resident._extract_landmarks_ori(crop_info)
    assert np.array_equal(extracted_lmk, lmk_ori)

    # 2. 验证单眼 wink 仅激活 [11, 13, 1] 且唇部增量严格为 0.0
    eye_base = np.ones((1, 21, 3), dtype=np.float32) * 0.05
    wink_spec = sample_v3_motion_spec("wink", 1.14, duration_sec=3.0)
    assert wink_spec["wink_isolated"] is True
    assert wink_spec["eye_weight"] == pytest.approx(1.0)
    wink_delta = resident._compose_v3_frame_delta("wink", wink_spec, eye_base, np)
    non_wink_idx = [i for i in range(21) if i not in ANIME_WINK_EYE_KP_INDICES]
    assert float(np.max(np.abs(wink_delta[0, list(ANIME_WINK_EYE_KP_INDICES), :]))) > 0.0
    assert float(np.max(np.abs(wink_delta[0, non_wink_idx, :]))) == 0.0
    assert float(np.max(np.abs(wink_delta[0, list(ANIME_LIP_KP_INDICES), :]))) == 0.0

    # 3. 验证 smile 严格锁零 kp[19] 和 kp[17]
    smile_spec = sample_v3_motion_spec("smile", 1.45, duration_sec=3.0)
    smile_delta = resident._compose_v3_frame_delta("smile", smile_spec, eye_base, np)
    assert float(np.max(np.abs(smile_delta[0, 17, :]))) == 0.0
    assert float(np.max(np.abs(smile_delta[0, 19, :]))) == 0.0
    assert float(smile_delta[0, 14, 1]) == pytest.approx(-0.007, abs=1e-5)
    assert float(smile_delta[0, 20, 1]) == pytest.approx(-0.010, abs=1e-5)

    # 4. 验证奇数尺寸自动偶数 padding（防止 ffmpeg BrokenPipe）
    cmd_odd = _build_h264_ffmpeg_cmd(
        "ffmpeg", width=648, height=441, fps=25.0, output_path=tmp_path / "odd.mp4"
    )
    assert "-vf" in cmd_odd
    assert "pad=ceil(iw/2)*2:ceil(ih/2)*2" in cmd_odd
    assert "-crf" in cmd_odd and "18" in cmd_odd
    assert "-movflags" in cmd_odd and "+faststart" in cmd_odd

    # 5. 验证 unload() 释放全部引用
    resident.unload()
    assert resident.is_loaded is False
    assert bundle.wrapper is None
    assert bundle.cropper is None


def test_resident_engine_real_shapes_no_r_key_eye_space_no_grad_and_resize(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """回归验证真实 LivePortrait 运行时 6 项修复：
    - x_s_info 无 'R' 键（仅含 pitch/yaw/roll）；
    - scale 形状 (1, 1) 与 t 形状 (1, 3)（仅加 x,y）；
    - retarget_eye 增量位于 x_s 空间，不被 scale=1.6 重复放大；
    - 全部前向调用运行在 torch.no_grad() 上下文中；
    - max_image_side 超大图预缩放生效；
    - smile 模式下 retarget_eye 唇部残留不污染 kp[14]/kp[20]/kp[17]/kp[19]。
    """
    import contextlib
    import subprocess
    from types import SimpleNamespace

    lp_dir = tmp_path / "lp_local"
    lp_dir.mkdir(parents=True)
    (lp_dir / "inference.py").write_text("# stub\n", encoding="utf-8")

    # 构造 1400x1000 超大输入图，验证 max_image_side=720 等比缩放生效
    src_path = tmp_path / "big_4k.png"
    Image.new("RGB", (1400, 1000), color=(180, 200, 220)).save(src_path, format="PNG")

    no_grad_depth = 0
    seen_no_grad_flags: list[bool] = []
    seen_crop_shapes: list[tuple[int, int, int]] = []
    seen_xd_list: list[np.ndarray] = []
    seen_ffmpeg_cmds: list[list[str]] = []

    class _FakeTorch:
        @staticmethod
        @contextlib.contextmanager
        def no_grad() -> Any:
            nonlocal no_grad_depth
            no_grad_depth += 1
            try:
                yield
            finally:
                no_grad_depth -= 1

    # 真实形状：无 'R' 键；scale (1, 1) = 1.6；t (1, 3) 含 z=9.9（不可加到 z 上）
    x_c_s = np.zeros((1, 21, 3), dtype=np.float32)
    x_c_s[0, 11, 1] = 0.5
    exp_s = np.zeros((1, 21, 3), dtype=np.float32)
    s_s = np.array([[1.6]], dtype=np.float32)
    t_s = np.array([[0.12, -0.08, 9.9]], dtype=np.float32)
    eye_raw = np.zeros((1, 21, 3), dtype=np.float32)
    eye_raw[0, 11, 1] = 0.10  # 目标增量，绝不能被 scale=1.6 乘成 0.16
    eye_raw[0, 14, 1] = 0.05  # 模拟唇部残留，必须被强制清零

    class _FakeWrapper:
        def prepare_source(self, img_crop: Any) -> Any:
            seen_no_grad_flags.append(no_grad_depth > 0)
            return img_crop

        def get_kp_info(self, _I_s: Any) -> dict[str, Any]:
            seen_no_grad_flags.append(no_grad_depth > 0)
            return {
                "kp": x_c_s.copy(),
                "exp": exp_s.copy(),
                "scale": s_s.copy(),
                "t": t_s.copy(),
                "pitch": np.array([[0.0]], dtype=np.float32),
                "yaw": np.array([[0.0]], dtype=np.float32),
                "roll": np.array([[0.0]], dtype=np.float32),
            }

        def extract_feature_3d(self, _I_s: Any) -> Any:
            seen_no_grad_flags.append(no_grad_depth > 0)
            return np.zeros((1, 1), dtype=np.float32)

        def transform_keypoint(self, info: dict[str, Any]) -> Any:
            res = info["scale"][..., None] * (info["kp"] + info["exp"])
            res[:, :, 0:2] += info["t"][:, None, 0:2]
            return res

        def retarget_eye(self, _x_s: Any, _ratio: Any) -> Any:
            seen_no_grad_flags.append(no_grad_depth > 0)
            return eye_raw.copy()

        def stitching(self, _x_s: Any, x_d: Any) -> Any:
            seen_no_grad_flags.append(no_grad_depth > 0)
            return x_d

        def warp_decode(self, _f_s: Any, _x_s: Any, x_d: Any) -> dict[str, Any]:
            seen_no_grad_flags.append(no_grad_depth > 0)
            seen_xd_list.append(x_d.copy())
            return {"out": np.zeros((256, 256, 3), dtype=np.uint8)}

        def parse_output(self, out: Any) -> list[np.ndarray]:
            return [out]

    class _FakeCropper:
        def __init__(self) -> None:
            self.crop_cfg = SimpleNamespace(scale=1.5, det_thresh=0.5, flag_do_rot=False)

        def crop_source_image(self, img_rgb: Any, _cfg: Any) -> dict[str, Any]:
            seen_crop_shapes.append(img_rgb.shape)
            return {
                "img_crop_256x256": np.zeros((256, 256, 3), dtype=np.uint8),
                "lmk_crop": _make_fake_203_landmarks(360.0, 220.0, 60.0, 75.0),
                "M_c2o": np.eye(2, 3, dtype=np.float32),
            }

    class _FakeStdin:
        def write(self, _data: bytes) -> int:
            return len(_data)

        def close(self) -> None:
            pass

    class _FakeStderr:
        def read(self) -> bytes:
            return b""

    class _FakePopen:
        def __init__(self, cmd: list[str], **_kwargs: Any) -> None:
            seen_ffmpeg_cmds.append(cmd)
            self.stdin = _FakeStdin()
            self.stderr = _FakeStderr()
            Path(cmd[-1]).write_bytes(b"FAKE_MP4")

        def wait(self, timeout: float = 0) -> int:
            del timeout
            return 0

        def kill(self) -> None:
            pass

    monkeypatch.setattr(shutil_mod := __import__("shutil"), "which", lambda _name: "ffmpeg")
    del shutil_mod
    monkeypatch.setattr(subprocess, "Popen", _FakePopen)

    resident = LivePortraitResidentEngine(
        drive_root=tmp_path,
        liveportrait_dir=lp_dir,
        enable_hybrid_postprocess=False,
        engine_factory=lambda _p: SimpleNamespace(
            wrapper=_FakeWrapper(),
            cropper=_FakeCropper(),
            inf_cfg=SimpleNamespace(),
            crop_cfg=SimpleNamespace(scale=1.5, det_thresh=0.5, flag_do_rot=False),
            torch_mod=_FakeTorch,
        ),
    )

    out_mp4 = tmp_path / "out_smile.mp4"
    resident._render_direct_sync(
        resident.load(),
        input_path=src_path,
        mp4_output_path=out_mp4,
        motion="smile",
        max_image_side=720,
    )

    # 1. max_image_side=720 生效（1400x1000 -> 720x514）
    assert seen_crop_shapes == [(514, 720, 3)]
    assert "720x514" in seen_ffmpeg_cmds[0]

    # 2. 全部模型前向均在 no_grad() 内执行
    assert len(seen_xd_list) == 75
    assert all(seen_no_grad_flags)

    # 3. 峰值微笑帧（frame 37 ≈ 1.48s）：
    peak_xd = seen_xd_list[37]
    # t_s z 分量 9.9 绝不能被加到 x_d_i_new[:, :, 2] 上
    assert float(np.max(np.abs(peak_xd[0, :, 2]))) < 0.05
    # retarget_eye 增量在 x_s 空间直接叠加（0.32 * 0.10 = 0.032，不乘 scale=1.6）
    expected_kp11_y = 1.6 * 0.5 * float(np.cos(np.radians(0.9))) + (-0.08) + 0.32 * 0.10
    assert float(peak_xd[0, 11, 1]) == pytest.approx(expected_kp11_y, abs=2e-3)
    # smile kp[14].y 精确为 1.6*(-0.007) + (-0.08)（未被 eye_raw[14]=0.05 污染）
    assert float(peak_xd[0, 14, 1]) == pytest.approx(1.6 * (-0.007) - 0.08, abs=1e-4)
    # smile kp[17] 与 kp[19] 不产生任何微笑/张口增量（仅含基础平移 -0.08）
    assert float(peak_xd[0, 17, 1]) == pytest.approx(-0.08, abs=1e-4)
    assert float(peak_xd[0, 19, 1]) == pytest.approx(-0.08, abs=1e-4)


async def test_resident_engine_init_failure_falls_back_to_cli(tmp_path: Path) -> None:
    lp_dir = tmp_path / "lp_local"
    lp_dir.mkdir(parents=True)
    (lp_dir / "inference.py").write_text("# stub\n", encoding="utf-8")
    input_png = tmp_path / "src.png"
    input_png.write_bytes(_make_sample_png())

    fallback_cli = _MockLivePortraitEngine(output_bytes=b"CLI_FALLBACK_MP4")

    def _broken_factory(path: Path) -> Any:
        del path
        raise ImportError("missing LivePortrait module")

    resident_fb = LivePortraitResidentEngine(
        drive_root=tmp_path,
        liveportrait_dir=lp_dir,
        enable_hybrid_postprocess=False,
        fallback_cli_engine=fallback_cli,  # type: ignore[arg-type]
        engine_factory=_broken_factory,
    )
    out_fb = tmp_path / "job_fb" / "out.mp4"
    await resident_fb.render(
        input_path=input_png,
        output_path=out_fb,
        motion="blink",
        output_format="mp4",
        max_image_side=720,
        driving_template=None,
    )
    assert len(fallback_cli.calls) == 1
    assert out_fb.read_bytes() == b"CLI_FALLBACK_MP4"


def test_safe_25d_postprocessor_203pt_hard_protection_and_fallback() -> None:
    import cv2

    h, w = 240, 240
    lmk_ori = _make_fake_203_landmarks(cx=120.0, cy=90.0, rx=30.0, ry=38.0)

    core_mask, nonrigid_mask, chin_y, face_h, has_lmk = build_face_protection_masks(
        w, h, lmk_ori, np_mod=np, cv2_mod=cv2
    )
    assert has_lmk is True
    assert chin_y > 110.0 and face_h > 50.0
    # 硬不变量：脸部核心内 nonrigid_mask 严格为零
    assert float(np.max(nonrigid_mask[core_mask > 0.5])) == 0.0
    # 外围胸肩/发梢区允许柔和呼吸与微摆
    assert float(np.max(nonrigid_mask[200:, :])) > 0.8

    proc = Safe25DPostProcessor(
        width=w, height=h, landmarks_ori=lmk_ori, np_mod=np, cv2_mod=cv2, strength=1.0
    )
    for phase in (0.0, 0.8, 1.57, 3.14, 4.71):
        dx, dy = proc.compute_nonrigid_displacement(phase)
        assert float(np.max(np.abs(dx[proc.core_protect_mask > 0.5]))) == 0.0
        assert float(np.max(np.abs(dy[proc.core_protect_mask > 0.5]))) == 0.0

    # 验证外围存在合法温和位移
    dx_peak, dy_peak = proc.compute_nonrigid_displacement(1.57)
    assert float(np.max(np.abs(dx_peak))) > 0.1
    assert float(np.max(np.abs(dy_peak))) > 0.1

    # 无 landmarks_ori 时：安全退化为全图纯刚体呼吸，绝不猜测帧差掩码
    proc_no_lmk = Safe25DPostProcessor(
        width=w, height=h, landmarks_ori=None, np_mod=np, cv2_mod=cv2, strength=1.0
    )
    assert proc_no_lmk.has_landmarks is False
    assert float(np.max(proc_no_lmk.nonrigid_mask)) == 0.0
    dx_none, dy_none = proc_no_lmk.compute_nonrigid_displacement(1.57)
    assert float(np.max(np.abs(dx_none))) == 0.0
    assert float(np.max(np.abs(dy_none))) == 0.0

    # 模拟误乘 M_c2o 导致关键点整体飞出画幅 -> 自动丢弃并安全退化
    bad_lmk = lmk_ori + 5000.0
    proc_bad = Safe25DPostProcessor(
        width=w, height=h, landmarks_ori=bad_lmk, np_mod=np, cv2_mod=cv2, strength=1.0
    )
    assert proc_bad.has_landmarks is False
    assert float(np.max(proc_bad.nonrigid_mask)) == 0.0

    # 帧处理输出形状与类型正确
    frame = np.full((h, w, 3), 120, dtype=np.uint8)
    frame[180:230, 40:200] = (90, 140, 200)
    out_with_lmk = proc.process_frame(frame, phase=1.57)
    out_no_lmk = proc_no_lmk.process_frame(frame, phase=1.57)
    assert out_with_lmk.shape == (h, w, 3) and out_with_lmk.dtype == np.uint8
    assert out_no_lmk.shape == (h, w, 3) and out_no_lmk.dtype == np.uint8
