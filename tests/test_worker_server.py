"""Wave 1 单测：`WorkerHttpServer` 全量 7 个协议端点、鉴权、签名与全部 9 个错误码覆盖。"""

from __future__ import annotations

import asyncio
from datetime import date
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer

from core import worker_server as worker_server_mod
from core.config import PluginConfig
from core.local_engine import LocalRenderOptions
from core.media_utils import ImageValidationError, MediaProcessor, MediaSigner, TempStorageCleaner
from core.models import EngineKind, MotionPreset, OutputFormat, WorkerErrorCode
from core.queue_manager import QueueManager
from core.worker_server import WorkerHttpServer

TEST_TOKEN = "test-worker-token-unit-only"
SYNTHETIC_PNG = b"\x89PNG\r\n\x1a\nsynthetic-http-png"


class FakeClock:
    """可控测试时钟。"""

    def __init__(self, start_ts: float = 1_766_740_000.0) -> None:
        self.ts = start_ts

    def now(self) -> float:
        return self.ts

    def today(self) -> date:
        return date(2026, 12, 26)

    def advance(self, seconds: float) -> None:
        self.ts += seconds


class StubMediaProcessor(MediaProcessor):
    """隔离 HTTP 协议测试的轻量图像校验器。"""

    async def prepare_image_async(
        self,
        raw_bytes: bytes,
        *,
        max_image_side: int | None = None,
        max_pixels: int = 16_000_000,
    ) -> tuple[bytes, str]:
        del max_image_side, max_pixels
        if not raw_bytes.startswith(b"\x89PNG"):
            raise ImageValidationError("Invalid PNG.")
        return raw_bytes, "image/png"


class DummyLocalEngine:
    """轻量本地 2.5D 渲染替身。"""

    async def render(
        self,
        input_path: Path,
        output_path: Path,
        *,
        motion: MotionPreset,
        output_format: OutputFormat,
        options: LocalRenderOptions | None = None,
    ) -> Path:
        del input_path, motion, options
        output_path.write_bytes(
            b"LOCAL_FALLBACK_MP4" if output_format == OutputFormat.MP4 else b"GIF89aFALLBACK"
        )
        return output_path


def _auth_headers(token: str = TEST_TOKEN) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _build_stack(
    tmp_path: Path,
    *,
    worker_token: str = TEST_TOKEN,
    enable_local_fallback: bool = True,
    gpu_task_timeout_sec: int = 90,
) -> tuple[FakeClock, QueueManager, MediaSigner, TempStorageCleaner, WorkerHttpServer]:
    clock = FakeClock()
    cfg = PluginConfig(
        worker_bind_host="127.0.0.1",
        worker_bind_port=6190,
        public_base_url="https://example.com/_l2d_api",
        worker_token=worker_token,
        enable_local_fallback=enable_local_fallback,
        gpu_task_timeout_sec=gpu_task_timeout_sec,
        user_cooldown_sec=0,
        daily_limit_per_user=0,
    )
    storage = TempStorageCleaner(tmp_path, ttl_sec=cfg.temp_file_ttl_sec, time_fn=clock.now)
    signer = MediaSigner(cfg.worker_token)
    qm = QueueManager(
        cfg,
        storage,
        local_engine=DummyLocalEngine(),
        media_processor=StubMediaProcessor(),
        time_fn=clock.now,
        date_fn=clock.today,
    )
    server = WorkerHttpServer(cfg, qm, signer, storage)
    return clock, qm, signer, storage, server


async def test_health_and_worker_bearer_auth_enforcement(tmp_path: Path) -> None:
    _, qm, _, _, server = _build_stack(tmp_path)
    async with TestClient(TestServer(server.create_app())) as client:
        # 1. GET /health 免鉴权且不泄露 token
        resp = await client.get("/health")
        assert resp.status == 200
        body = await resp.json()
        assert body == {
            "status": "ok",
            "service": "astrbot-live2d",
            "worker_online": False,
        }
        assert TEST_TOKEN not in str(body)

        # 2. 缺 Bearer 头或错误 Token 全部返回 401 ERR_UNAUTHORIZED
        for method, path in (
            ("POST", "/worker/heartbeat"),
            ("POST", "/worker/poll"),
            ("GET", "/worker/tasks/t_missing/input"),
            ("POST", "/worker/tasks/t_missing/result"),
            ("POST", "/worker/tasks/t_missing/fail"),
        ):
            r_no_auth = await client.request(method, path)
            assert r_no_auth.status == 401
            assert (await r_no_auth.json())["error_code"] == WorkerErrorCode.UNAUTHORIZED.value

            r_bad_auth = await client.request(
                method, path, headers=_auth_headers("wrong-token-unit-only")
            )
            assert r_bad_auth.status == 401
            assert (await r_bad_auth.json())["error_code"] == WorkerErrorCode.UNAUTHORIZED.value

        # 3. 合法心跳后 /health 反映 worker_online=True
        hb_resp = await client.post(
            "/worker/heartbeat",
            headers=_auth_headers(),
            json={
                "worker_id": "colab-pro-01",
                "gpu_name": "Tesla T4",
                "vram_free_mb": 12800,
                "loaded_models": ["liveportrait_anime"],
                "idle_sec": 3.5,
                "status": "ready",
            },
        )
        assert hb_resp.status == 200
        hb_json = await hb_resp.json()
        assert hb_json["ok"] is True
        assert hb_json["recommended_heartbeat_sec"] == 10
        assert hb_json["recommended_poll_sec"] == 20

        health2 = await client.get("/health")
        assert (await health2.json())["worker_online"] is True

    await qm.close()


async def test_empty_worker_token_rejects_all_worker_endpoints(tmp_path: Path) -> None:
    _, qm, _, _, server = _build_stack(tmp_path, worker_token="")
    async with TestClient(TestServer(server.create_app())) as client:
        resp = await client.post(
            "/worker/heartbeat",
            headers={"Authorization": "Bearer "},
            json={"worker_id": "colab-01"},
        )
        assert resp.status == 401
        data = await resp.json()
        assert data["ok"] is False
        assert data["error_code"] == WorkerErrorCode.UNAUTHORIZED.value
    await qm.close()


async def test_full_gpu_pipeline_and_signed_media_download(tmp_path: Path) -> None:
    clock, qm, signer, _, server = _build_stack(tmp_path)
    async with TestClient(TestServer(server.create_app())) as client:
        # 1. 上报心跳
        hb = await client.post(
            "/worker/heartbeat",
            headers=_auth_headers(),
            json={"worker_id": "colab-pro-01", "status": "ready"},
        )
        assert hb.status == 200

        # 2. 无任务时长轮询超时返回 204 空响应体
        poll_empty = await client.post(
            "/worker/poll",
            headers=_auth_headers(),
            json={"worker_id": "colab-pro-01", "timeout_sec": 0.05},
        )
        assert poll_empty.status == 204
        assert await poll_empty.read() == b""

        # 3. 并发提交任务 -> Worker 拉取 -> 下载输入图 -> 回传成品
        submit_coro = asyncio.create_task(
            qm.submit_task("user_1", SYNTHETIC_PNG, motion=MotionPreset.SMILE)
        )
        poll_resp = await client.post(
            "/worker/poll",
            headers=_auth_headers(),
            json={
                "worker_id": "colab-pro-01",
                "timeout_sec": 2,
                "supported_motions": ["idle", "smile"],
            },
        )
        assert poll_resp.status == 200
        poll_data = await poll_resp.json()
        task_id = poll_data["task_id"]
        assert poll_data["motion"] == "smile"
        assert poll_data["output_format"] == "mp4"
        assert poll_data["input_path"] == f"/worker/tasks/{task_id}/input"

        input_resp = await client.get(
            poll_data["input_path"],
            headers=_auth_headers(),
        )
        assert input_resp.status == 200
        assert input_resp.headers["Content-Type"] == "image/png"
        assert input_resp.headers["X-Task-Id"] == task_id
        assert await input_resp.read() == SYNTHETIC_PNG

        rendered_video = b"\x00\x00\x00\x18ftypmp42FAKE_LIVEPORTRAIT_VIDEO"
        res_resp = await client.post(
            f"/worker/tasks/{task_id}/result",
            headers={
                **_auth_headers(),
                "Content-Type": "video/mp4",
                "X-Output-Format": "mp4",
                "X-Render-Ms": "2150",
            },
            data=rendered_video,
        )
        assert res_resp.status == 200
        res_json = await res_resp.json()
        assert res_json["ok"] is True
        assert res_json["task_id"] == task_id
        assert res_json["bytes_received"] == len(rendered_video)
        media_id = res_json["media_id"]

        final_result = await asyncio.wait_for(submit_coro, timeout=1.0)
        assert final_result.engine == EngineKind.COLAB_LIVEPORTRAIT
        assert final_result.media_id == media_id
        assert final_result.render_ms == 2150

        # 4. 使用短期 HMAC 签名下载媒体，校验全部安全响应头
        exp = int(clock.now()) + 300
        sig = signer.sign(media_id, exp)
        media_resp = await client.get(f"/media/{media_id}?sig={sig}&exp={exp}")
        assert media_resp.status == 200
        assert media_resp.headers["Content-Type"] == "video/mp4"
        assert media_resp.headers["Content-Length"] == str(len(rendered_video))
        assert media_resp.headers["Cache-Control"] == "private, max-age=300"
        assert media_resp.headers["X-Content-Type-Options"] == "nosniff"
        assert await media_resp.read() == rendered_video

        # 5. 篡改签名 -> 403 ERR_INVALID_SIGNATURE
        bad_sig = await client.get(f"/media/{media_id}?sig={'a' * 64}&exp={exp}")
        assert bad_sig.status == 403
        assert (await bad_sig.json())["error_code"] == WorkerErrorCode.INVALID_SIGNATURE.value

        # 6. 过期链接 -> 410 ERR_MEDIA_EXPIRED
        clock.advance(301.0)
        expired_resp = await client.get(f"/media/{media_id}?sig={sig}&exp={exp}")
        assert expired_resp.status == 410
        assert (await expired_resp.json())["error_code"] == WorkerErrorCode.MEDIA_EXPIRED.value

        # 7. 未过期但文件不存在 -> 404 ERR_MEDIA_EXPIRED
        future_exp = int(clock.now()) + 300
        ghost_id = signer.generate_media_id()
        ghost_sig = signer.sign(ghost_id, future_exp)
        not_found_media = await client.get(f"/media/{ghost_id}?sig={ghost_sig}&exp={future_exp}")
        assert not_found_media.status == 404
        assert (await not_found_media.json())["error_code"] == WorkerErrorCode.MEDIA_EXPIRED.value

    await qm.close()


async def test_task_not_found_expired_fail_fallback_and_payload_limits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock, qm, _, storage, server = _build_stack(tmp_path, gpu_task_timeout_sec=90)
    async with TestClient(TestServer(server.create_app())) as client:
        # 1. 不存在的任务 -> 404 ERR_TASK_NOT_FOUND
        r404_in = await client.get("/worker/tasks/t_nonexistent/input", headers=_auth_headers())
        assert r404_in.status == 404
        assert (await r404_in.json())["error_code"] == WorkerErrorCode.TASK_NOT_FOUND.value

        r404_res = await client.post(
            "/worker/tasks/t_nonexistent/result",
            headers={**_auth_headers(), "X-Output-Format": "mp4"},
            data=b"abc",
        )
        assert r404_res.status == 404
        assert (await r404_res.json())["error_code"] == WorkerErrorCode.TASK_NOT_FOUND.value

        r404_fail = await client.post(
            "/worker/tasks/t_nonexistent/fail",
            headers=_auth_headers(),
            json={"error_code": "ERR_GPU_OOM", "message": "oom", "fallback_recommended": True},
        )
        assert r404_fail.status == 404
        assert (await r404_fail.json())["error_code"] == WorkerErrorCode.TASK_NOT_FOUND.value

        # 2. 注册心跳并拉取任务 -> 上报 ERR_NO_FACE_DETECTED 触发本地 2.5D 降级
        await client.post(
            "/worker/heartbeat",
            headers=_auth_headers(),
            json={"worker_id": "colab-pro-01", "status": "ready"},
        )
        submit_coro = asyncio.create_task(qm.submit_task("user_side_face", SYNTHETIC_PNG))
        poll_resp = await client.post(
            "/worker/poll",
            headers=_auth_headers(),
            json={"worker_id": "colab-pro-01", "timeout_sec": 2},
        )
        task_id = (await poll_resp.json())["task_id"]

        fail_resp = await client.post(
            f"/worker/tasks/{task_id}/fail",
            headers=_auth_headers(),
            json={
                "error_code": WorkerErrorCode.NO_FACE_DETECTED.value,
                "message": "Over-shoulder profile detected.",
                "fallback_recommended": True,
            },
        )
        assert fail_resp.status == 200
        assert await fail_resp.json() == {
            "ok": True,
            "task_id": task_id,
            "fallback_triggered": True,
        }
        fallback_result = await asyncio.wait_for(submit_coro, timeout=1.0)
        assert fallback_result.engine == EngineKind.LOCAL_25D
        assert fallback_result.fallback_reason == WorkerErrorCode.NO_FACE_DETECTED.value

        # 重复 /fail 或迟到 /result 一律 410 ERR_TASK_EXPIRED
        dup_fail = await client.post(
            f"/worker/tasks/{task_id}/fail",
            headers=_auth_headers(),
            json={"error_code": WorkerErrorCode.GPU_OOM.value, "fallback_recommended": True},
        )
        assert dup_fail.status == 410
        assert (await dup_fail.json())["error_code"] == WorkerErrorCode.TASK_EXPIRED.value

        late_res = await client.post(
            f"/worker/tasks/{task_id}/result",
            headers={**_auth_headers(), "X-Output-Format": "mp4"},
            data=b"LATE_BYTES",
        )
        assert late_res.status == 410
        assert (await late_res.json())["error_code"] == WorkerErrorCode.TASK_EXPIRED.value

        # 3. 测试 /result 大小超限：流式写入超限时立即返回 413 ERR_PAYLOAD_TOO_LARGE 并删除临时文件
        submit2 = asyncio.create_task(qm.submit_task("user_big", SYNTHETIC_PNG))
        poll2 = await client.post(
            "/worker/poll",
            headers=_auth_headers(),
            json={"worker_id": "colab-pro-01", "timeout_sec": 2},
        )
        task_id2 = (await poll2.json())["task_id"]

        # 使用 monkeypatch 缩小上限至 128 字节以低内存验证流式 chunk 超限拦截与临时文件清理
        monkeypatch.setattr(worker_server_mod, "MAX_RESULT_BODY_BYTES", 128)

        async def _chunked_oversize():
            yield b"A" * 80
            yield b"B" * 80

        resp_413_stream = await client.post(
            f"/worker/tasks/{task_id2}/result",
            headers={**_auth_headers(), "X-Output-Format": "mp4"},
            data=_chunked_oversize(),
        )
        assert resp_413_stream.status == 413
        assert (await resp_413_stream.json())["error_code"] == (
            WorkerErrorCode.PAYLOAD_TOO_LARGE.value
        )
        # 确认无残留 .part 临时文件
        assert list(storage.media_dir.glob("*.part")) == []

        # Content-Length 显式超限同样返回 413 ERR_PAYLOAD_TOO_LARGE
        resp_413_cl = await client.post(
            f"/worker/tasks/{task_id2}/result",
            headers={**_auth_headers(), "X-Output-Format": "mp4"},
            data=b"C" * 200,
        )
        assert resp_413_cl.status == 413
        assert (await resp_413_cl.json())["error_code"] == WorkerErrorCode.PAYLOAD_TOO_LARGE.value

        # 清理第二个在途任务（模拟超时触发降级）
        clock.advance(95.0)
        qm.check_timeouts()
        res2 = await asyncio.wait_for(submit2, timeout=1.0)
        assert res2.engine == EngineKind.LOCAL_25D

    await qm.close()


async def test_json_body_exceeds_1mib_returns_413(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, qm, _, _, server = _build_stack(tmp_path)
    monkeypatch.setattr(worker_server_mod, "MAX_JSON_BODY_BYTES", 64)
    async with TestClient(TestServer(server.create_app())) as client:
        resp = await client.post(
            "/worker/heartbeat",
            headers={**_auth_headers(), "Content-Type": "application/json"},
            data=b'{"worker_id":"' + b"x" * 100 + b'"}',
        )
        assert resp.status == 413
        assert (await resp.json())["error_code"] == WorkerErrorCode.PAYLOAD_TOO_LARGE.value
    await qm.close()


async def test_worker_fail_without_fallback_returns_false_over_http(tmp_path: Path) -> None:
    _, qm, _, _, server = _build_stack(tmp_path, enable_local_fallback=True)
    async with TestClient(TestServer(server.create_app())) as client:
        await client.post(
            "/worker/heartbeat",
            headers=_auth_headers(),
            json={"worker_id": "colab-pro-01", "status": "ready"},
        )
        submit_coro = asyncio.create_task(qm.submit_task("user_corrupt", SYNTHETIC_PNG))
        poll_resp = await client.post(
            "/worker/poll",
            headers=_auth_headers(),
            json={"worker_id": "colab-pro-01", "timeout_sec": 2},
        )
        task_id = (await poll_resp.json())["task_id"]

        fail_resp = await client.post(
            f"/worker/tasks/{task_id}/fail",
            headers=_auth_headers(),
            json={
                "error_code": WorkerErrorCode.INFERENCE_FAILED.value,
                "message": "Corrupted input payload.",
                "fallback_recommended": False,
            },
        )
        assert fail_resp.status == 200
        assert await fail_resp.json() == {
            "ok": True,
            "task_id": task_id,
            "fallback_triggered": False,
        }
        with pytest.raises(RuntimeError, match="Corrupted input payload"):
            await asyncio.wait_for(submit_coro, timeout=1.0)
    await qm.close()


async def test_worker_server_start_stop_and_loopback_guard(tmp_path: Path) -> None:
    import socket

    import aiohttp

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        free_port = sock.getsockname()[1]

    clock = FakeClock()
    cfg = PluginConfig(
        worker_bind_host="127.0.0.1",
        worker_bind_port=free_port,
        worker_token=TEST_TOKEN,
    )
    storage = TempStorageCleaner(tmp_path, ttl_sec=cfg.temp_file_ttl_sec, time_fn=clock.now)
    signer = MediaSigner(cfg.worker_token)
    qm = QueueManager(cfg, storage, time_fn=clock.now, date_fn=clock.today)
    server = WorkerHttpServer(cfg, qm, signer, storage)

    await server.start()
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(f"http://127.0.0.1:{free_port}/health") as resp:
                assert resp.status == 200
                data = await resp.json()
                assert data["status"] == "ok"
    finally:
        await server.stop()
        await qm.close()

    # 纵深防御：即使被绕过篡改了 worker_bind_host，start() 也拒绝绑定非回环地址
    cfg.worker_bind_host = "0.0.0.0"
    with pytest.raises(ValueError, match="non-loopback"):
        await server.start()


async def test_result_empty_body_and_cancelled_stream_cleanup_part_files(
    tmp_path: Path,
) -> None:
    from types import SimpleNamespace

    _, qm, _, storage, server = _build_stack(tmp_path, enable_local_fallback=True)
    async with TestClient(TestServer(server.create_app())) as client:
        await client.post(
            "/worker/heartbeat",
            headers=_auth_headers(),
            json={"worker_id": "colab-pro-01", "status": "ready"},
        )
        submit_coro = asyncio.create_task(qm.submit_task("user_stream", SYNTHETIC_PNG))
        poll_resp = await client.post(
            "/worker/poll",
            headers=_auth_headers(),
            json={"worker_id": "colab-pro-01", "timeout_sec": 2},
        )
        task_id = (await poll_resp.json())["task_id"]

        # 1. 空请求体返回 400 且无 .part 临时文件残留
        empty_resp = await client.post(
            f"/worker/tasks/{task_id}/result",
            headers={**_auth_headers(), "X-Output-Format": "mp4"},
            data=b"",
        )
        assert empty_resp.status == 400
        assert list(storage.media_dir.glob("*.part")) == []

        # 2. 流式写入途中发生 asyncio.CancelledError / RuntimeError 均立即关闭句柄并清理 .part
        class _InterruptingContent:
            def __init__(self, exc: BaseException) -> None:
                self._exc = exc

            async def iter_chunked(self, size: int):
                del size
                yield b"PARTIAL_MP4_BYTES"
                raise self._exc

        for exc in (asyncio.CancelledError("client disconnected"), RuntimeError("boom")):
            fake_req = SimpleNamespace(
                headers={**_auth_headers(), "X-Output-Format": "mp4"},
                content_length=None,
                match_info={"task_id": task_id},
                content=_InterruptingContent(exc),
            )
            with pytest.raises(type(exc)):
                await server._handle_task_result(fake_req)  # type: ignore[arg-type]
            assert list(storage.media_dir.glob("*.part")) == []

        # 正常释放等待中的任务
        qm.fail_gpu_task(task_id, fallback_recommended=True)
        await asyncio.wait_for(submit_coro, timeout=1.0)

    await qm.close()


async def test_task_fail_endpoint_logs_warning_without_token(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    _, qm, _, _, server = _build_stack(tmp_path, enable_local_fallback=True)
    caplog.set_level(logging.WARNING, logger="astrbot_live2d.worker_server")

    async with TestClient(TestServer(server.create_app())) as client:
        await client.post(
            "/worker/heartbeat",
            headers=_auth_headers(),
            json={"worker_id": "colab-pro-01", "status": "ready"},
        )
        submit_coro = asyncio.create_task(qm.submit_task("user_fail_log", SYNTHETIC_PNG))
        poll_resp = await client.post(
            "/worker/poll",
            headers=_auth_headers(),
            json={"worker_id": "colab-pro-01", "timeout_sec": 2},
        )
        task_id = (await poll_resp.json())["task_id"]

        fail_resp = await client.post(
            f"/worker/tasks/{task_id}/fail",
            headers=_auth_headers(),
            json={
                "error_code": WorkerErrorCode.INFERENCE_FAILED.value,
                "message": f"cold read timeout token={TEST_TOKEN}",
                "fallback_recommended": True,
            },
        )
        assert fail_resp.status == 200
        await asyncio.wait_for(submit_coro, timeout=1.0)

    await qm.close()

    warning_logs = [
        rec.getMessage() for rec in caplog.records if rec.levelno == logging.WARNING
    ]
    assert any(
        task_id in msg and WorkerErrorCode.INFERENCE_FAILED.value in msg
        for msg in warning_logs
    )
    assert all(TEST_TOKEN not in msg for msg in warning_logs)
