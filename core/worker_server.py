"""仅绑定本机回环地址的 `aiohttp` 反向连接与签名媒体 HTTP 服务（Wave 1）。

职责说明：
- 默认绑定 `127.0.0.1:6190`（纵深校验仅允许回环地址），由 Caddy 方式 A 通过
  `handle_path /_l2d_api/* { reverse_proxy 127.0.0.1:6190 }` 对外暴露。
- 严格实现 `docs/02_worker_protocol.md` 全部 7 个端点：
  1. `GET  /health`
  2. `POST /worker/heartbeat`
  3. `POST /worker/poll`
  4. `GET  /worker/tasks/{task_id}/input`
  5. `POST /worker/tasks/{task_id}/result`
  6. `POST /worker/tasks/{task_id}/fail`
  7. `GET  /media/{media_id}?sig=...&exp=...`
- 全部 `/worker/*` 接口使用 `hmac.compare_digest` 强制校验 Bearer Token（空 Token 拒绝放行）。
- JSON 请求体限 `<= 1 MiB`；`/result` 流式写入临时文件并严格限 `<= 32 MiB`，超限立即中断、
  删除临时文件并返回 `413 ERR_PAYLOAD_TOO_LARGE`。
"""

from __future__ import annotations

import asyncio
import hmac
import ipaddress
import json
import logging
import secrets
from pathlib import Path
from typing import Any

from aiohttp import web

from .config import PluginConfig
from .media_utils import MAX_UPLOAD_BYTES, MediaSigner, TempStorageCleaner
from .models import OutputFormat, WorkerErrorCode
from .queue_manager import QueueManager, TaskStateError

__all__ = [
    "MAX_JSON_BODY_BYTES",
    "MAX_RESULT_BODY_BYTES",
    "RECOMMENDED_HEARTBEAT_SEC",
    "RECOMMENDED_POLL_SEC",
    "WorkerHttpServer",
]

logger = logging.getLogger("astrbot_live2d.worker_server")

MAX_JSON_BODY_BYTES = 1 * 1024 * 1024
MAX_RESULT_BODY_BYTES = MAX_UPLOAD_BYTES
RECOMMENDED_HEARTBEAT_SEC = 10
RECOMMENDED_POLL_SEC = 20
_STREAM_CHUNK_SIZE = 65536


class _PayloadTooLargeError(Exception):
    """内部控制异常：请求体超过允许大小上限。"""


def _error_response(
    status: int,
    error_code: WorkerErrorCode | str,
    message: str,
) -> web.Response:
    code_str = error_code.value if isinstance(error_code, WorkerErrorCode) else str(error_code)
    return web.json_response(
        {
            "ok": False,
            "error_code": code_str,
            "message": message,
        },
        status=status,
    )


def _is_loopback_host(host: str) -> bool:
    normalized = host.strip().lower()
    if normalized == "localhost":
        return True
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return False


def _resolve_output_format(request: web.Request) -> tuple[OutputFormat, str] | None:
    fmt_header = request.headers.get("X-Output-Format", "").strip().lower()
    raw_content_type = request.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()

    if fmt_header:
        if fmt_header == OutputFormat.MP4.value:
            return OutputFormat.MP4, "video/mp4"
        if fmt_header == OutputFormat.GIF.value:
            return OutputFormat.GIF, "image/gif"
        return None

    if raw_content_type == "video/mp4":
        return OutputFormat.MP4, "video/mp4"
    if raw_content_type == "image/gif":
        return OutputFormat.GIF, "image/gif"
    return None


async def _read_json_limited(
    request: web.Request,
    *,
    max_bytes: int | None = None,
) -> dict[str, Any]:
    limit = MAX_JSON_BODY_BYTES if max_bytes is None else max_bytes
    if request.content_length is not None and request.content_length > limit:
        raise _PayloadTooLargeError(f"JSON payload exceeds {limit} bytes.")

    chunks: list[bytes] = []
    total = 0
    async for chunk in request.content.iter_chunked(_STREAM_CHUNK_SIZE):
        total += len(chunk)
        if total > limit:
            raise _PayloadTooLargeError(f"JSON payload exceeds {limit} bytes.")
        chunks.append(chunk)

    raw_bytes = b"".join(chunks)
    if not raw_bytes:
        return {}
    try:
        parsed = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid JSON payload: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("JSON payload must be an object.")
    return parsed


async def _stream_file_response(
    request: web.Request,
    file_path: Path,
    *,
    headers: dict[str, str],
) -> web.StreamResponse:
    file_size = await asyncio.to_thread(lambda p: p.stat().st_size, file_path)
    resp_headers = dict(headers)
    resp_headers["Content-Length"] = str(file_size)

    response = web.StreamResponse(status=200, headers=resp_headers)
    await response.prepare(request)

    fp = await asyncio.to_thread(file_path.open, "rb")
    try:
        while True:
            chunk = await asyncio.to_thread(fp.read, _STREAM_CHUNK_SIZE)
            if not chunk:
                break
            await response.write(chunk)
    finally:
        await asyncio.to_thread(fp.close)

    await response.write_eof()
    return response


class WorkerHttpServer:
    """仅监听本机回环地址的 `aiohttp` Worker 反向连接与媒体签名服务。"""

    def __init__(
        self,
        config: PluginConfig,
        queue_manager: QueueManager,
        media_signer: MediaSigner,
        storage: TempStorageCleaner,
    ) -> None:
        self.config = config
        self.queue_manager = queue_manager
        self.media_signer = media_signer
        self.storage = storage

        self._app: web.Application | None = None
        self._runner: web.AppRunner | None = None
        self._site: web.TCPSite | None = None

    def create_app(self) -> web.Application:
        """创建并配置 `aiohttp.web.Application`（便于线上启动与 `TestClient` 离线测试）。"""
        app = web.Application(client_max_size=0)
        app.router.add_get("/health", self._handle_health)
        app.router.add_post("/worker/heartbeat", self._handle_heartbeat)
        app.router.add_post("/worker/poll", self._handle_poll)
        app.router.add_get("/worker/tasks/{task_id}/input", self._handle_task_input)
        app.router.add_post("/worker/tasks/{task_id}/result", self._handle_task_result)
        app.router.add_post("/worker/tasks/{task_id}/fail", self._handle_task_fail)
        app.router.add_get("/media/{media_id}", self._handle_media_download)
        self._app = app
        return app

    async def start(self) -> None:
        """启动本机 HTTP 服务，严格绑定回环地址 `worker_bind_host:worker_bind_port`。"""
        if self._runner is not None:
            return
        if not _is_loopback_host(self.config.worker_bind_host):
            raise ValueError(
                f"Refusing to bind non-loopback host: {self.config.worker_bind_host!r}."
            )

        app = self.create_app()
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        site = web.TCPSite(
            runner,
            host=self.config.worker_bind_host,
            port=self.config.worker_bind_port,
        )
        try:
            await site.start()
        except Exception:
            await runner.cleanup()
            raise

        self._runner = runner
        self._site = site
        logger.info(
            "WorkerHttpServer listening on http://%s:%d",
            self.config.worker_bind_host,
            self.config.worker_bind_port,
        )

    async def stop(self) -> None:
        """优雅关闭 HTTP 服务并释放监听套接字。"""
        runner = self._runner
        self._runner = None
        self._site = None
        self._app = None
        if runner is not None:
            await runner.cleanup()

    # ------------------------------------------------------------------
    # 鉴权工具
    # ------------------------------------------------------------------
    def _check_worker_auth(self, request: web.Request) -> web.Response | None:
        expected_token = self.config.worker_token
        if not expected_token:
            return _error_response(
                401,
                WorkerErrorCode.UNAUTHORIZED,
                "Worker token is not configured on server.",
            )

        auth_header = request.headers.get("Authorization", "")
        parts = auth_header.split(" ", 1)
        if len(parts) != 2 or parts[0] != "Bearer" or not parts[1]:
            return _error_response(
                401,
                WorkerErrorCode.UNAUTHORIZED,
                "Invalid or missing bearer token.",
            )

        provided = parts[1].encode()
        expected = expected_token.encode()
        if not hmac.compare_digest(provided, expected):
            return _error_response(
                401,
                WorkerErrorCode.UNAUTHORIZED,
                "Invalid or missing bearer token.",
            )
        return None

    # ------------------------------------------------------------------
    # 端点 1: GET /health
    # ------------------------------------------------------------------
    async def _handle_health(self, request: web.Request) -> web.Response:
        del request
        return web.json_response(
            {
                "status": "ok",
                "service": "astrbot-live2d",
                "worker_online": self.queue_manager.is_worker_online(),
            },
            status=200,
        )

    # ------------------------------------------------------------------
    # 端点 2: POST /worker/heartbeat
    # ------------------------------------------------------------------
    async def _handle_heartbeat(self, request: web.Request) -> web.Response:
        auth_err = self._check_worker_auth(request)
        if auth_err is not None:
            return auth_err

        try:
            payload = await _read_json_limited(request)
        except _PayloadTooLargeError as exc:
            return _error_response(413, WorkerErrorCode.PAYLOAD_TOO_LARGE, str(exc))
        except ValueError as exc:
            return _error_response(400, WorkerErrorCode.INFERENCE_FAILED, str(exc))

        worker_id = payload.get("worker_id")
        if not isinstance(worker_id, str) or not worker_id.strip():
            return _error_response(
                400,
                WorkerErrorCode.INFERENCE_FAILED,
                "Field 'worker_id' must be a non-empty string.",
            )

        gpu_name = payload.get("gpu_name", "unknown")
        if not isinstance(gpu_name, str):
            return _error_response(
                400,
                WorkerErrorCode.INFERENCE_FAILED,
                "Field 'gpu_name' must be a string.",
            )

        vram_free_mb = payload.get("vram_free_mb", 0)
        if isinstance(vram_free_mb, bool) or not isinstance(vram_free_mb, int) or vram_free_mb < 0:
            return _error_response(
                400,
                WorkerErrorCode.INFERENCE_FAILED,
                "Field 'vram_free_mb' must be a non-negative integer.",
            )

        loaded_models = payload.get("loaded_models", [])
        if not isinstance(loaded_models, list) or not all(
            isinstance(item, str) for item in loaded_models
        ):
            return _error_response(
                400,
                WorkerErrorCode.INFERENCE_FAILED,
                "Field 'loaded_models' must be a list of strings.",
            )

        idle_sec = payload.get("idle_sec", 0.0)
        if isinstance(idle_sec, bool) or not isinstance(idle_sec, int | float) or idle_sec < 0:
            return _error_response(
                400,
                WorkerErrorCode.INFERENCE_FAILED,
                "Field 'idle_sec' must be a non-negative number.",
            )

        status_raw = payload.get("status", "ready")
        if not isinstance(status_raw, str):
            return _error_response(
                400,
                WorkerErrorCode.INFERENCE_FAILED,
                "Field 'status' must be a string.",
            )

        try:
            self.queue_manager.record_heartbeat(
                worker_id=worker_id,
                gpu_name=gpu_name,
                vram_free_mb=vram_free_mb,
                loaded_models=loaded_models,
                idle_sec=float(idle_sec),
                status=status_raw,
            )
        except ValueError as exc:
            return _error_response(400, WorkerErrorCode.INFERENCE_FAILED, str(exc))

        return web.json_response(
            {
                "ok": True,
                "server_time": round(self.queue_manager.now(), 3),
                "recommended_heartbeat_sec": RECOMMENDED_HEARTBEAT_SEC,
                "recommended_poll_sec": RECOMMENDED_POLL_SEC,
            },
            status=200,
        )

    # ------------------------------------------------------------------
    # 端点 3: POST /worker/poll
    # ------------------------------------------------------------------
    async def _handle_poll(self, request: web.Request) -> web.Response:
        auth_err = self._check_worker_auth(request)
        if auth_err is not None:
            return auth_err

        try:
            payload = await _read_json_limited(request)
        except _PayloadTooLargeError as exc:
            return _error_response(413, WorkerErrorCode.PAYLOAD_TOO_LARGE, str(exc))
        except ValueError as exc:
            return _error_response(400, WorkerErrorCode.INFERENCE_FAILED, str(exc))

        worker_id = payload.get("worker_id")
        if not isinstance(worker_id, str) or not worker_id.strip():
            return _error_response(
                400,
                WorkerErrorCode.INFERENCE_FAILED,
                "Field 'worker_id' must be a non-empty string.",
            )

        timeout_sec = payload.get("timeout_sec", RECOMMENDED_POLL_SEC)
        if isinstance(timeout_sec, bool) or not isinstance(timeout_sec, int | float):
            return _error_response(
                400,
                WorkerErrorCode.INFERENCE_FAILED,
                "Field 'timeout_sec' must be a number.",
            )

        supported_motions = payload.get("supported_motions")
        if supported_motions is not None:
            if not isinstance(supported_motions, list) or not all(
                isinstance(m, str) for m in supported_motions
            ):
                return _error_response(
                    400,
                    WorkerErrorCode.INFERENCE_FAILED,
                    "Field 'supported_motions' must be a list of strings.",
                )

        task = await self.queue_manager.poll_next_task(
            worker_id=worker_id,
            timeout_sec=float(timeout_sec),
            supported_motions=supported_motions,
        )
        if task is None:
            return web.Response(status=204)
        return web.json_response(task.to_poll_payload(), status=200)

    # ------------------------------------------------------------------
    # 端点 4: GET /worker/tasks/{task_id}/input
    # ------------------------------------------------------------------
    async def _handle_task_input(self, request: web.Request) -> web.StreamResponse:
        auth_err = self._check_worker_auth(request)
        if auth_err is not None:
            return auth_err

        task_id = request.match_info["task_id"]
        try:
            input_path, content_type = self.queue_manager.get_task_input(task_id)
        except TaskStateError as exc:
            return _error_response(exc.status_code, exc.error_code, exc.message)

        return await _stream_file_response(
            request,
            input_path,
            headers={
                "Content-Type": content_type,
                "X-Task-Id": task_id,
            },
        )

    # ------------------------------------------------------------------
    # 端点 5: POST /worker/tasks/{task_id}/result
    # ------------------------------------------------------------------
    async def _handle_task_result(self, request: web.Request) -> web.Response:
        auth_err = self._check_worker_auth(request)
        if auth_err is not None:
            return auth_err

        task_id = request.match_info["task_id"]

        resolved_fmt = _resolve_output_format(request)
        if resolved_fmt is None:
            return _error_response(
                400,
                WorkerErrorCode.INFERENCE_FAILED,
                "Missing or unsupported X-Output-Format / Content-Type (expected mp4 or gif).",
            )
        output_format, content_type = resolved_fmt

        render_ms: int | None = None
        render_ms_header = request.headers.get("X-Render-Ms")
        if render_ms_header is not None and render_ms_header.strip() != "":
            try:
                render_ms = int(render_ms_header.strip())
                if render_ms < 0:
                    raise ValueError("negative")
            except ValueError:
                return _error_response(
                    400,
                    WorkerErrorCode.INFERENCE_FAILED,
                    "Header 'X-Render-Ms' must be a non-negative integer.",
                )

        if request.content_length is not None and request.content_length > MAX_RESULT_BODY_BYTES:
            return _error_response(
                413,
                WorkerErrorCode.PAYLOAD_TOO_LARGE,
                f"Result payload exceeds maximum limit ({MAX_RESULT_BODY_BYTES} bytes).",
            )

        try:
            self.queue_manager.assert_task_accepting_result(task_id)
        except TaskStateError as exc:
            return _error_response(exc.status_code, exc.error_code, exc.message)

        temp_path = self.storage.allocate_temp_upload_path(
            f"up_{secrets.token_hex(8)}",
            output_format,
        )
        total_bytes = 0
        exceeded_limit = False

        fp = await asyncio.to_thread(temp_path.open, "wb")
        committed = False
        try:
            async for chunk in request.content.iter_chunked(_STREAM_CHUNK_SIZE):
                total_bytes += len(chunk)
                if total_bytes > MAX_RESULT_BODY_BYTES:
                    exceeded_limit = True
                    break
                await asyncio.to_thread(fp.write, chunk)
            committed = not exceeded_limit and total_bytes > 0
        finally:
            try:
                fp.close()
            finally:
                if not committed:
                    self.storage.remove_file_quietly(temp_path)

        if exceeded_limit:
            return _error_response(
                413,
                WorkerErrorCode.PAYLOAD_TOO_LARGE,
                f"Result payload exceeds maximum limit ({MAX_RESULT_BODY_BYTES} bytes).",
            )

        if total_bytes == 0:
            return _error_response(
                400,
                WorkerErrorCode.INFERENCE_FAILED,
                "Result payload must not be empty.",
            )

        try:
            result = await self.queue_manager.complete_gpu_task(
                task_id=task_id,
                temp_file_path=temp_path,
                output_format=output_format,
                content_type=content_type,
                bytes_size=total_bytes,
                render_ms=render_ms,
            )
        except TaskStateError as exc:
            self.storage.remove_file_quietly(temp_path)
            return _error_response(exc.status_code, exc.error_code, exc.message)

        return web.json_response(
            {
                "ok": True,
                "task_id": result.task_id,
                "media_id": result.media_id,
                "bytes_received": result.bytes_size,
            },
            status=200,
        )

    # ------------------------------------------------------------------
    # 端点 6: POST /worker/tasks/{task_id}/fail
    # ------------------------------------------------------------------
    async def _handle_task_fail(self, request: web.Request) -> web.Response:
        auth_err = self._check_worker_auth(request)
        if auth_err is not None:
            return auth_err

        task_id = request.match_info["task_id"]
        try:
            payload = await _read_json_limited(request)
        except _PayloadTooLargeError as exc:
            return _error_response(413, WorkerErrorCode.PAYLOAD_TOO_LARGE, str(exc))
        except ValueError as exc:
            return _error_response(400, WorkerErrorCode.INFERENCE_FAILED, str(exc))

        error_code_raw = payload.get("error_code", WorkerErrorCode.INFERENCE_FAILED.value)
        if not isinstance(error_code_raw, str):
            return _error_response(
                400,
                WorkerErrorCode.INFERENCE_FAILED,
                "Field 'error_code' must be a string.",
            )

        message_raw = payload.get("message", "Worker reported failure.")
        if not isinstance(message_raw, str):
            return _error_response(
                400,
                WorkerErrorCode.INFERENCE_FAILED,
                "Field 'message' must be a string.",
            )

        fallback_recommended = payload.get("fallback_recommended", True)
        if not isinstance(fallback_recommended, bool):
            return _error_response(
                400,
                WorkerErrorCode.INFERENCE_FAILED,
                "Field 'fallback_recommended' must be a boolean.",
            )

        try:
            fallback_triggered = self.queue_manager.fail_gpu_task(
                task_id=task_id,
                error_code=error_code_raw,
                message=message_raw,
                fallback_recommended=fallback_recommended,
            )
        except TaskStateError as exc:
            return _error_response(exc.status_code, exc.error_code, exc.message)

        safe_message = message_raw
        if self.config.worker_token and self.config.worker_token in safe_message:
            safe_message = safe_message.replace(self.config.worker_token, "***")
        logger.warning(
            "Worker reported failure for task_id=%s error_code=%s fallback_triggered=%s message=%s",
            task_id,
            error_code_raw,
            fallback_triggered,
            safe_message[:300],
        )

        return web.json_response(
            {
                "ok": True,
                "task_id": task_id,
                "fallback_triggered": fallback_triggered,
            },
            status=200,
        )

    # ------------------------------------------------------------------
    # 端点 7: GET /media/{media_id}?sig=<hex>&exp=<unix_ts>
    # ------------------------------------------------------------------
    async def _handle_media_download(self, request: web.Request) -> web.StreamResponse:
        media_id = request.match_info["media_id"]
        sig = request.query.get("sig")
        exp = request.query.get("exp")
        now = self.queue_manager.now()

        ok, status_code, error_code = self.media_signer.verify(
            media_id=media_id,
            sig=sig,
            exp=exp,
            now=now,
        )
        if not ok:
            assert error_code is not None
            msg = (
                "Media link has expired."
                if error_code == WorkerErrorCode.MEDIA_EXPIRED
                else "Invalid media signature."
            )
            return _error_response(status_code, error_code, msg)

        record = self.storage.get_media_record(media_id, now=now)
        if record is None:
            return _error_response(
                404,
                WorkerErrorCode.MEDIA_EXPIRED,
                "Media file not found or has been cleaned up.",
            )

        media_path = Path(record.file_path)
        if not await asyncio.to_thread(media_path.is_file):
            return _error_response(
                404,
                WorkerErrorCode.MEDIA_EXPIRED,
                "Media file not found or has been cleaned up.",
            )

        return await _stream_file_response(
            request,
            media_path,
            headers={
                "Content-Type": record.content_type,
                "Cache-Control": "private, max-age=300",
                "X-Content-Type-Options": "nosniff",
            },
        )
