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
    ERR_GPU_OOM,
    ERR_NO_FACE_DETECTED,
    GpuOomError,
    InferenceFailedError,
    LivePortraitCliEngine,
    LivePortraitResidentEngine,
    LivePortraitWorker,
    NoFaceDetectedError,
    WorkerConfig,
    _compute_hybrid_masks,
    _HybridPostProcessor,
    classify_inference_error,
    generate_anime_motion_templates,
    resolve_driving_template,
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
    assert isinstance(nb.get("cells"), list) and len(nb["cells"]) >= 4

    code_cells = [cell for cell in nb["cells"] if cell.get("cell_type") == "code"]
    assert len(code_cells) >= 3

    first_code = "".join(code_cells[0]["source"])
    assert "os.path.exists('/content/drive/MyDrive')" in first_code
    assert "drive.mount('/content/drive')" in first_code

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
# 8. 二次元 Live2D .pkl 运动模板、优先解析与专项 CLI 参数回归测试
# ---------------------------------------------------------------------------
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

        assert data["template_version"] == ANIME_TEMPLATE_VERSION == 2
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
        assert float(np.max(np.abs(frame_last["R"] - np.eye(3, dtype=np.float32)))) < 0.02

        # 必须包含 c_eyes_lst 与 c_lip_lst 避免 LivePortrait KeyError
        assert np.allclose(data["c_eyes_lst"][0], np.array([[0.35, 0.35]], dtype=np.float32))
        assert np.allclose(data["c_lip_lst"][0], np.array([[0.0]], dtype=np.float32))

        # 非 smile 动作的嘴唇 6 个关键点在全部 75 帧中严格全 0
        if motion != "smile":
            for frame in data["motion"]:
                lip_slice = frame["exp"][0, list(ANIME_LIP_KP_INDICES), :]
                assert float(np.max(np.abs(lip_slice))) == 0.0

    # wink.pkl 仅左眼眨眼（kp11/kp13 非零），右眼垂直眨眼轴严格全 0，但带右眼眼神微移与挑眉
    wink_exps = np.stack([f["exp"][0] for f in loaded["wink"]["motion"]], axis=0)
    assert float(np.max(np.abs(wink_exps[:, [11, 13], 1]))) > 0.0
    assert float(np.max(np.abs(wink_exps[:, [15, 16], 1]))) == 0.0
    assert float(np.max(np.abs(wink_exps[:, 15, 0]))) > 0.0
    assert float(np.max(np.abs(wink_exps[:, [1, 2], 1]))) > 0.0

    # idle.pkl 带柔和眼神微动与呼吸眉动
    idle_exps = np.stack([f["exp"][0] for f in loaded["idle"]["motion"]], axis=0)
    assert float(np.max(np.abs(idle_exps[:, [11, 15], 0]))) > 0.0
    assert float(np.max(np.abs(idle_exps[:, [1, 2], 1]))) > 0.0

    # blink.pkl 双眼对称非零且带眼神流转
    blink_exps = np.stack([f["exp"][0] for f in loaded["blink"]["motion"]], axis=0)
    assert float(np.max(np.abs(blink_exps[:, 11, 1]))) > 0.0
    assert np.allclose(blink_exps[:, 11, 1], blink_exps[:, 15, 1])
    assert np.allclose(blink_exps[:, 13, 1], blink_exps[:, 16, 1])
    assert float(np.max(np.abs(blink_exps[:, [11, 15], 0]))) > 0.0

    # nod.pkl 存在明显俯仰旋转变化与轻挑眉
    nod_rot = np.stack([f["R"][0] for f in loaded["nod"]["motion"]], axis=0)
    nod_exps = np.stack([f["exp"][0] for f in loaded["nod"]["motion"]], axis=0)
    assert float(np.max(np.abs(nod_rot - np.eye(3, dtype=np.float32)))) > 0.1
    assert float(np.max(np.abs(nod_exps[:, [1, 2], 1]))) > 0.0

    # smile.pkl 存在温和微笑增量（kp17/kp14/kp20 非零）、挑眉非零，且 kp[19] 全 3 轴严格为 0
    smile_exps = np.stack([f["exp"][0] for f in loaded["smile"]["motion"]], axis=0)
    assert float(np.max(np.abs(smile_exps[:, [14, 17, 20], :]))) > 0.0
    assert float(np.max(np.abs(smile_exps[:, [1, 2], 1]))) > 0.0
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

    # wink + .mp4 -> animation_region eyes, multiplier 1.0, scale 2.45
    cmd_wink_mp4, region_w_mp4, mult_w_mp4 = engine._build_inference_cmd(
        script_path=script_path,
        input_path=input_path,
        driving_template=tmp_path / "wink.mp4",
        work_dir=work_dir,
        motion="wink",
    )
    assert region_w_mp4 == "eyes"
    assert mult_w_mp4 == pytest.approx(1.0)
    assert "--det_thresh" in cmd_wink_mp4 and "0.1" in cmd_wink_mp4
    assert "--scale" in cmd_wink_mp4 and cmd_wink_mp4[cmd_wink_mp4.index("--scale") + 1] == "2.45"
    assert "--driving_option" in cmd_wink_mp4 and "expression-friendly" in cmd_wink_mp4
    assert "--flag_do_crop" in cmd_wink_mp4
    assert "--flag_stitching" in cmd_wink_mp4
    assert "--flag_pasteback" in cmd_wink_mp4
    assert "--flag_relative_motion" in cmd_wink_mp4
    assert cmd_wink_mp4[cmd_wink_mp4.index("--animation_region") + 1] == "eyes"
    assert cmd_wink_mp4[cmd_wink_mp4.index("--driving_multiplier") + 1] == "1.0"

    # wink + .pkl -> animation_region all
    cmd_wink_pkl, region_w_pkl, mult_w_pkl = engine._build_inference_cmd(
        script_path=script_path,
        input_path=input_path,
        driving_template=tmp_path / "wink.pkl",
        work_dir=work_dir,
        motion="wink",
    )
    assert region_w_pkl == "all"
    assert mult_w_pkl == pytest.approx(1.0)
    assert cmd_wink_pkl[cmd_wink_pkl.index("--animation_region") + 1] == "all"

    # nod + .mp4 -> animation_region pose, multiplier 0.95
    cmd_nod_mp4, region_n_mp4, mult_n_mp4 = engine._build_inference_cmd(
        script_path=script_path,
        input_path=input_path,
        driving_template=tmp_path / "nod.mp4",
        work_dir=work_dir,
        motion="nod",
    )
    assert region_n_mp4 == "pose"
    assert mult_n_mp4 == pytest.approx(0.95)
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
# 9. P0 + P2 + P3：常驻显存引擎与 GPU + 2.5D 混合后处理核心逻辑离线测试
# ---------------------------------------------------------------------------
async def test_liveportrait_resident_engine_reuse_oom_and_fallback(tmp_path: Path) -> None:
    from types import SimpleNamespace

    lp_dir = tmp_path / "lp_local"
    lp_dir.mkdir(parents=True)
    (lp_dir / "inference.py").write_text("# stub\n", encoding="utf-8")

    generate_anime_motion_templates(tmp_path / "driving_templates")
    input_png = tmp_path / "src.png"
    input_png.write_bytes(_make_sample_png())

    factory_calls = 0
    seen_configs: list[dict[str, Any]] = []
    seen_args: list[Any] = []
    oom_next = False

    class _FakePipeline:
        def __init__(self) -> None:
            self.live_portrait_wrapper = SimpleNamespace(
                inference_cfg=SimpleNamespace(
                    flag_do_crop=False,
                    flag_stitching=False,
                    flag_pasteback=False,
                    flag_relative_motion=False,
                    driving_option="pose-friendly",
                    flag_normalize_lip=True,
                    animation_region="lip",
                    driving_multiplier=0.1,
                )
            )
            self.cropper = SimpleNamespace(
                crop_cfg=SimpleNamespace(scale=1.5, det_thresh=0.5)
            )

        def execute(self, args: Any) -> tuple[str, str]:
            inf = self.live_portrait_wrapper.inference_cfg
            crop = self.cropper.crop_cfg
            seen_args.append(args)
            seen_configs.append(
                {
                    "flag_normalize_lip": inf.flag_normalize_lip,
                    "animation_region": inf.animation_region,
                    "driving_multiplier": inf.driving_multiplier,
                    "scale": crop.scale,
                    "det_thresh": crop.det_thresh,
                }
            )
            if oom_next:
                raise RuntimeError("CUDA out of memory during execute")
            out_dir = Path(args.output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            wfp = out_dir / "result.mp4"
            wfp_concat = out_dir / "result_concat.mp4"
            wfp.write_bytes(b"FAKE_GPU_MP4")
            wfp_concat.write_bytes(b"FAKE_CONCAT_MP4")
            return str(wfp), str(wfp_concat)

    def _factory(path: Path) -> _FakePipeline:
        nonlocal factory_calls
        assert path == lp_dir
        factory_calls += 1
        return _FakePipeline()

    resident = LivePortraitResidentEngine(
        drive_root=tmp_path,
        liveportrait_dir=lp_dir,
        enable_hybrid_postprocess=False,
        pipeline_factory=_factory,
    )

    out1 = tmp_path / "job1" / "out1.mp4"
    out2 = tmp_path / "job2" / "out2.mp4"
    await resident.render(
        input_path=input_png,
        output_path=out1,
        motion="wink",
        output_format="mp4",
        max_image_side=720,
        driving_template=None,
    )
    await resident.render(
        input_path=input_png,
        output_path=out2,
        motion="idle",
        output_format="mp4",
        max_image_side=720,
        driving_template=None,
    )

    # 连续两次渲染仅初始化一次 pipeline，且动态热更新 inference_cfg / crop_cfg
    assert factory_calls == 1
    assert out1.read_bytes() == b"FAKE_GPU_MP4"
    assert out2.read_bytes() == b"FAKE_GPU_MP4"
    assert not (out1.parent / "lp_out" / "result_concat.mp4").exists()
    assert len(seen_args) == 2
    for req_args in seen_args:
        assert req_args.source == str(input_png)
        assert req_args.driving.endswith(".pkl")
        assert Path(req_args.output_dir).is_dir()
        assert req_args.flag_crop_driving_video is False
        assert req_args.audio_priority == "driving"
    assert seen_configs == [
        {
            "flag_normalize_lip": False,
            "animation_region": "all",
            "driving_multiplier": 1.0,
            "scale": 2.45,
            "det_thresh": 0.1,
        },
        {
            "flag_normalize_lip": False,
            "animation_region": "all",
            "driving_multiplier": 0.95,
            "scale": 2.45,
            "det_thresh": 0.1,
        },
    ]

    # CUDA OOM 触发 unload() 并抛出 GpuOomError
    oom_next = True
    with pytest.raises(GpuOomError):
        await resident.render(
            input_path=input_png,
            output_path=tmp_path / "job3" / "out3.mp4",
            motion="nod",
            output_format="mp4",
            max_image_side=720,
            driving_template=None,
        )
    assert resident._pipeline is None

    # 非 OOM 初始化失败时透明回退 fallback_cli_engine
    fallback_cli = _MockLivePortraitEngine(output_bytes=b"CLI_FALLBACK_MP4")

    def _broken_factory(path: Path) -> Any:
        del path
        raise ImportError("missing LivePortrait module")

    resident_fallback = LivePortraitResidentEngine(
        drive_root=tmp_path,
        liveportrait_dir=lp_dir,
        enable_hybrid_postprocess=False,
        fallback_cli_engine=fallback_cli,  # type: ignore[arg-type]
        pipeline_factory=_broken_factory,
    )
    out_fb = tmp_path / "job_fb" / "out.mp4"
    await resident_fallback.render(
        input_path=input_png,
        output_path=out_fb,
        motion="blink",
        output_format="mp4",
        max_image_side=720,
        driving_template=None,
    )
    assert len(fallback_cli.calls) == 1
    assert out_fb.read_bytes() == b"CLI_FALLBACK_MP4"


def test_hybrid_25d_postprocess_masks_and_face_protection() -> None:
    import cv2

    h, w = 128, 128
    base = np.full((h, w, 3), 80, dtype=np.uint8)
    # 身体区域添加纹理与高光，用于验证 2.5D 变形与高光星芒严格落在 body_mask 内
    base[85:120, 10:118] = (140, 110, 180)
    base[100:112, 15:28] = (245, 245, 245)
    # 人脸中心添加精细对比条纹（模拟睫毛/刘海）
    base[35:65, 45:83] = (190, 175, 165)
    base[48:52, 50:78] = (30, 30, 40)

    moved = base.copy()
    moved[38:62, 48:80] = (230, 120, 120)

    face_mask, body_mask, sparkle_mask, face_cx, face_cy = _compute_hybrid_masks(
        [base, moved], base, np, cv2
    )
    assert 0.35 <= face_cx <= 0.65
    assert 0.25 <= face_cy <= 0.55
    assert float(face_mask[50, 64]) > 0.8
    assert float(body_mask[50, 64]) < 0.2
    assert float(body_mask[105, 20]) > 0.9
    assert float(sparkle_mask[105, 20]) > 0.1
    assert float(sparkle_mask[50, 64]) < 0.05

    proc_sharp = _HybridPostProcessor(
        height=h,
        width=w,
        face_mask=face_mask,
        body_mask=body_mask,
        sparkle_mask=sparkle_mask,
        face_cx=face_cx,
        face_cy=face_cy,
        np_mod=np,
        cv2_mod=cv2,
        enable_face_clarity=True,
        strength=1.0,
    )
    proc_plain = _HybridPostProcessor(
        height=h,
        width=w,
        face_mask=face_mask,
        body_mask=body_mask,
        sparkle_mask=sparkle_mask,
        face_cx=face_cx,
        face_cy=face_cy,
        np_mod=np,
        cv2_mod=cv2,
        enable_face_clarity=False,
        strength=1.0,
    )

    out_sharp = proc_sharp.process_frame(base, phase=1.2)
    out_plain = proc_plain.process_frame(base, phase=1.2)
    assert out_sharp.shape == (h, w, 3)
    assert out_sharp.dtype == np.uint8

    # 选择性面部锐化确实增强了人脸区域边缘对比度
    face_diff = np.abs(out_sharp[35:65, 45:83].astype(np.float32) - out_plain[35:65, 45:83])
    assert float(np.max(face_diff)) > 0.5

    # 身体区域发生明显 2.5D 呼吸/波浪位移或高光微闪变化
    body_delta = np.abs(out_plain[85:120, 10:118].astype(np.float32) - base[85:120, 10:118])
    assert float(np.mean(body_delta)) > 0.5
