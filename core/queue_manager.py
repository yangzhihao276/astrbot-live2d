"""任务队列、Worker 心跳追踪、用户限流与双引擎降级调度（Wave 1）。

职责说明：
- 维护 Colab Worker 心跳活性状态（超时阈值由 `heartbeat_timeout_sec` 控制，默认 30s；
  收到 `status=draining` 心跳时立即视为离线并唤醒排队中任务触发降级或报错）。
- 维护单用户冷却计时（`user_cooldown_sec`）与自然日配额（`daily_limit_per_user`），
  在图像安全校验通过后再扣减配额，支持 `0` 不限制与跨日自动清零。
- 协调 Colab GPU 长轮询任务队列（`QUEUED -> DISPATCHED -> COMPLETED`）、90s 单任务超时、
  `/fail` 主动上报降级与 `/l2d local` 强制本地渲染。
- 通过 `asyncio.Semaphore(1)` 严格串行化全部 4C4G 本地 CPU 2.5D 渲染任务。
- 严格保障迟到 `/input`、`/result`、`/fail` 幂等返回 `410 ERR_TASK_EXPIRED`，绝不覆盖结果。
"""

from __future__ import annotations

import asyncio
import os
import secrets
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any, Protocol

from .config import PluginConfig
from .local_engine import LocalRenderOptions
from .media_utils import MediaProcessor, MediaSigner, TempStorageCleaner
from .models import (
    EngineKind,
    MotionPreset,
    OutputFormat,
    RenderResult,
    RenderTask,
    TaskStatus,
    WorkerErrorCode,
    WorkerHeartbeat,
    WorkerStatus,
)

__all__ = [
    "CooldownActiveError",
    "GpuUnavailableError",
    "LocalRenderEngineProtocol",
    "QueueManager",
    "QuotaExceededError",
    "TaskExecutionError",
    "TaskStateError",
]

_MAX_POLL_TIMEOUT_SEC = 25.0


class CooldownActiveError(RuntimeError):
    """单用户处于指令冷却期内时抛出。"""

    def __init__(
        self,
        user_id: str,
        remaining_sec: float,
        message: str | None = None,
    ) -> None:
        self.user_id = user_id
        self.remaining_sec = max(0.0, float(remaining_sec))
        super().__init__(
            message or f"User '{user_id}' is on cooldown ({self.remaining_sec:.1f}s remaining)."
        )


class QuotaExceededError(RuntimeError):
    """单用户超出当日最大生成次数时抛出。"""

    def __init__(
        self,
        user_id: str,
        limit: int,
        used: int,
        message: str | None = None,
    ) -> None:
        self.user_id = user_id
        self.limit = limit
        self.used = used
        super().__init__(
            message or f"User '{user_id}' exceeded daily quota ({used}/{limit})."
        )


class GpuUnavailableError(RuntimeError):
    """GPU Worker 不可用且未启用本地降级时抛出。"""

    def __init__(self, reason: str, message: str | None = None) -> None:
        self.reason = reason
        super().__init__(message or f"GPU worker is unavailable ({reason}).")


class TaskExecutionError(RuntimeError):
    """任务在 GPU 或本地引擎执行失败且无法降级时抛出。"""

    def __init__(
        self,
        task_id: str,
        error_code: WorkerErrorCode | None,
        message: str,
    ) -> None:
        self.task_id = task_id
        self.error_code = error_code
        self.detail = message
        super().__init__(message)


class TaskStateError(RuntimeError):
    """Worker HTTP 回调针对不存在、已过期或非活跃任务时抛出。"""

    def __init__(
        self,
        status_code: int,
        error_code: WorkerErrorCode,
        message: str,
    ) -> None:
        self.status_code = status_code
        self.error_code = error_code
        self.message = message
        super().__init__(message)


class LocalRenderEngineProtocol(Protocol):
    """本地 2.5D 渲染引擎依赖注入契约（与 Wave 2 `Local25DEngine` 对齐）。"""

    async def render(
        self,
        input_path: Path,
        output_path: Path,
        *,
        motion: MotionPreset,
        output_format: OutputFormat,
        options: LocalRenderOptions | None = None,
    ) -> Path:
        """将输入图渲染为目标格式的循环动效并输出至 `output_path`。"""
        ...


@dataclass(slots=True)
class _TaskEntry:
    task: RenderTask
    state_event: asyncio.Event = field(default_factory=asyncio.Event)
    result: RenderResult | None = None
    fallback_requested: bool = False
    terminal_error: Exception | None = None
    finished_at: float | None = None


def _parse_motion(motion: MotionPreset | str) -> MotionPreset:
    if isinstance(motion, MotionPreset):
        return motion
    return MotionPreset(str(motion).strip().lower())


def _parse_output_format(
    output_format: OutputFormat | str | None,
    default_format: str,
) -> OutputFormat:
    if output_format is None:
        return OutputFormat(default_format)
    if isinstance(output_format, OutputFormat):
        return output_format
    return OutputFormat(str(output_format).strip().lower())


def _parse_worker_status(status: WorkerStatus | str) -> WorkerStatus:
    if isinstance(status, WorkerStatus):
        return status
    return WorkerStatus(str(status).strip().lower())


def _parse_error_code(error_code: WorkerErrorCode | str | None) -> WorkerErrorCode:
    if isinstance(error_code, WorkerErrorCode):
        return error_code
    if isinstance(error_code, str):
        try:
            return WorkerErrorCode(error_code.strip())
        except ValueError:
            return WorkerErrorCode.INFERENCE_FAILED
    return WorkerErrorCode.INFERENCE_FAILED


class QueueManager:
    """双引擎任务调度、心跳判定与单用户限流管理器。"""

    def __init__(
        self,
        config: PluginConfig,
        storage: TempStorageCleaner,
        *,
        local_engine: LocalRenderEngineProtocol | None = None,
        media_processor: MediaProcessor | None = None,
        time_fn: Callable[[], float] | None = None,
        date_fn: Callable[[], date] | None = None,
    ) -> None:
        self.config = config
        self.storage = storage
        self._local_engine = local_engine
        self._media_processor = media_processor or MediaProcessor(
            max_image_side=config.max_image_side,
            ffmpeg_threads=config.ffmpeg_threads,
        )
        self._time_fn: Callable[[], float] = time_fn or time.time
        self._date_fn: Callable[[], date] = date_fn or (
            lambda: datetime.fromtimestamp(self._time_fn()).date()
        )

        self._local_semaphore = asyncio.Semaphore(1)
        self._heartbeat: WorkerHeartbeat | None = None
        self._tasks: dict[str, _TaskEntry] = {}
        self._pending_queue: deque[str] = deque()
        self._poll_waiters: set[asyncio.Event] = set()

        self._last_user_request: dict[str, float] = {}
        self._daily_usage_date: date = self._date_fn()
        self._daily_usage: dict[str, int] = {}
        self._closed = False

    def now(self) -> float:
        """返回当前逻辑时间戳（遵循注入时钟）。"""
        return self._time_fn()

    # ------------------------------------------------------------------
    # Worker 心跳与活性判定
    # ------------------------------------------------------------------
    def record_heartbeat(
        self,
        *,
        worker_id: str,
        gpu_name: str = "unknown",
        vram_free_mb: int = 0,
        loaded_models: Sequence[str] = (),
        idle_sec: float = 0.0,
        status: WorkerStatus | str = WorkerStatus.READY,
    ) -> WorkerHeartbeat:
        """更新最新 Worker 心跳；若收到 `draining`，立即唤醒全部排队中的 GPU 任务。"""
        if not isinstance(worker_id, str) or not worker_id.strip():
            raise ValueError("worker_id must be a non-empty string.")
        parsed_status = _parse_worker_status(status)
        hb = WorkerHeartbeat(
            worker_id=worker_id.strip(),
            gpu_name=str(gpu_name) if gpu_name else "unknown",
            vram_free_mb=int(vram_free_mb),
            loaded_models=tuple(str(m) for m in loaded_models),
            idle_sec=float(idle_sec),
            status=parsed_status,
            received_at=self._time_fn(),
        )
        self._heartbeat = hb

        if parsed_status == WorkerStatus.DRAINING:
            self._wake_queued_tasks_for_offline()
            self._notify_pollers()
        return hb

    def is_worker_online(self, now: float | None = None) -> bool:
        """判定 Colab GPU Worker 当前是否在线可派单。"""
        if self._heartbeat is None:
            return False
        current_now = self._time_fn() if now is None else now
        return self._heartbeat.is_online(current_now, self.config.heartbeat_timeout_sec)

    def _offline_reason(self, now: float) -> str:
        if self._heartbeat is None:
            return "worker_offline"
        if self._heartbeat.status == WorkerStatus.DRAINING:
            return "worker_draining"
        if (now - self._heartbeat.received_at) > self.config.heartbeat_timeout_sec:
            return "heartbeat_timeout"
        return "worker_offline"

    def _wake_queued_tasks_for_offline(self) -> None:
        while self._pending_queue:
            task_id = self._pending_queue.popleft()
            entry = self._tasks.get(task_id)
            if entry is not None and entry.task.status == TaskStatus.QUEUED:
                entry.state_event.set()

    def _remove_from_pending(self, task_id: str) -> None:
        try:
            self._pending_queue.remove(task_id)
        except ValueError:
            pass

    def _notify_pollers(self) -> None:
        for waiter in list(self._poll_waiters):
            waiter.set()

    # ------------------------------------------------------------------
    # 单用户冷却与自然日配额
    # ------------------------------------------------------------------
    def _rollover_daily_quota_if_needed(self) -> None:
        today = self._date_fn()
        if today != self._daily_usage_date:
            self._daily_usage.clear()
            self._daily_usage_date = today

    def _check_and_consume_quota(self, user_id: str, now: float) -> None:
        if self.config.user_cooldown_sec > 0:
            last_ts = self._last_user_request.get(user_id)
            if last_ts is not None:
                elapsed = now - last_ts
                if elapsed < self.config.user_cooldown_sec:
                    raise CooldownActiveError(
                        user_id=user_id,
                        remaining_sec=self.config.user_cooldown_sec - elapsed,
                    )

        self._rollover_daily_quota_if_needed()
        if self.config.daily_limit_per_user > 0:
            used = self._daily_usage.get(user_id, 0)
            if used >= self.config.daily_limit_per_user:
                raise QuotaExceededError(
                    user_id=user_id,
                    limit=self.config.daily_limit_per_user,
                    used=used,
                )

        self._last_user_request[user_id] = now
        self._daily_usage[user_id] = self._daily_usage.get(user_id, 0) + 1

    # ------------------------------------------------------------------
    # 任务提交与双引擎路由编排
    # ------------------------------------------------------------------
    async def submit_task(
        self,
        user_id: str,
        image_bytes: bytes,
        *,
        motion: MotionPreset | str = MotionPreset.IDLE,
        output_format: OutputFormat | str | None = None,
        force_local: bool = False,
    ) -> RenderResult:
        """提交一张图片执行 Live2D 动效渲染，自动完成限流、路由与降级。"""
        if self._closed:
            raise RuntimeError("QueueManager is closed.")
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("user_id must be a non-empty string.")

        parsed_motion = _parse_motion(motion)
        parsed_format = _parse_output_format(output_format, self.config.default_output_format)

        # 1. 先校验并缩放输入图片：避免非法图片误扣用户冷却或自然日配额
        normalized_bytes, content_type = await self._media_processor.prepare_image_async(
            image_bytes,
            max_image_side=self.config.max_image_side,
        )

        # 2. 清理过期终态任务；若无可用 GPU 且关闭降级，直接拒绝避免误扣冷却与配额
        now = self._time_fn()
        self.prune_expired_tasks(now)
        if (
            not force_local
            and not self.is_worker_online(now)
            and not self.config.enable_local_fallback
        ):
            reason = self._offline_reason(now)
            raise GpuUnavailableError(
                reason,
                f"GPU worker unavailable ({reason}) with local fallback disabled.",
            )

        # 3. 检查并扣减单用户冷却与自然日配额
        self._check_and_consume_quota(user_id, now)

        # 4. 落盘预处理输入图并创建任务记录
        task_id = f"t_{secrets.token_hex(8)}"
        input_path = await self.storage.save_input_image_async(
            task_id, normalized_bytes, content_type
        )
        task = RenderTask(
            task_id=task_id,
            user_id=user_id,
            motion=parsed_motion,
            output_format=parsed_format,
            force_local=force_local,
            status=TaskStatus.QUEUED,
            input_path=str(input_path),
            input_content_type=content_type,
            max_image_side=self.config.max_image_side,
            created_at=now,
        )
        entry = _TaskEntry(task=task)
        self._tasks[task_id] = entry

        # 5. 路由决策：显式 force_local 无条件走本地 2.5D
        if force_local:
            task.status = TaskStatus.FALLBACK_RUNNING
            return await self._run_local_render(entry, fallback_reason=None)

        # 6. Worker 当前离线 / 心跳超时 / draining：按 enable_local_fallback 决策
        if not self.is_worker_online(now):
            reason = self._offline_reason(now)
            return await self._handle_gpu_unavailable(entry, reason=reason, is_timeout=False)

        # 7. Worker 在线：入队并唤醒长轮询等待者
        self._pending_queue.append(task_id)
        self._notify_pollers()
        return await self._wait_for_gpu_or_fallback(entry)

    async def _wait_for_gpu_or_fallback(self, entry: _TaskEntry) -> RenderResult:
        while True:
            if entry.result is not None:
                return entry.result
            if entry.terminal_error is not None:
                raise entry.terminal_error
            if entry.fallback_requested:
                return await self._run_local_render(
                    entry, fallback_reason=entry.task.fallback_reason
                )

            now = self._time_fn()
            status = entry.task.status

            if status == TaskStatus.QUEUED:
                if not self.is_worker_online(now):
                    self._remove_from_pending(entry.task.task_id)
                    return await self._handle_gpu_unavailable(
                        entry,
                        reason=self._offline_reason(now),
                        is_timeout=False,
                    )
                rem_queue = (entry.task.created_at + self.config.gpu_task_timeout_sec) - now
                if rem_queue <= 0:
                    self._remove_from_pending(entry.task.task_id)
                    return await self._handle_gpu_unavailable(
                        entry,
                        reason="gpu_queue_timeout",
                        is_timeout=True,
                    )
                assert self._heartbeat is not None
                rem_hb = (self._heartbeat.received_at + self.config.heartbeat_timeout_sec) - now
                wait_sec = max(0.001, min(rem_queue, max(0.001, rem_hb)))
            elif status == TaskStatus.DISPATCHED:
                assert entry.task.deadline_ts is not None
                rem_gpu = entry.task.deadline_ts - now
                if rem_gpu <= 0:
                    return await self._handle_gpu_unavailable(
                        entry,
                        reason="gpu_task_timeout",
                        is_timeout=True,
                    )
                wait_sec = max(0.001, rem_gpu)
            elif status == TaskStatus.COMPLETED:
                # 极短瞬间：complete_gpu_task 正在原子重命名文件并写回 entry.result
                wait_sec = 0.05
            else:
                raise TaskExecutionError(
                    entry.task.task_id,
                    entry.task.error_code,
                    entry.task.error_message or f"Task entered unexpected status {status.value}.",
                )

            entry.state_event.clear()
            try:
                await asyncio.wait_for(entry.state_event.wait(), timeout=wait_sec)
            except TimeoutError:
                continue

    async def _handle_gpu_unavailable(
        self,
        entry: _TaskEntry,
        *,
        reason: str,
        is_timeout: bool,
    ) -> RenderResult:
        if self.config.enable_local_fallback:
            entry.task.status = TaskStatus.FALLBACK_RUNNING
            entry.task.fallback_reason = reason
            return await self._run_local_render(entry, fallback_reason=reason)

        self._mark_terminal(entry, TaskStatus.FAILED)
        if is_timeout:
            entry.task.error_code = WorkerErrorCode.TASK_EXPIRED
            entry.task.error_message = (
                f"GPU task timed out ({reason}) with local fallback disabled."
            )
            raise TaskExecutionError(
                entry.task.task_id,
                WorkerErrorCode.TASK_EXPIRED,
                entry.task.error_message,
            )

        entry.task.error_message = (
            f"GPU worker unavailable ({reason}) with local fallback disabled."
        )
        raise GpuUnavailableError(reason, entry.task.error_message)

    async def _run_local_render(
        self,
        entry: _TaskEntry,
        *,
        fallback_reason: str | None,
    ) -> RenderResult:
        if self._local_engine is None:
            self._mark_terminal(entry, TaskStatus.FAILED)
            entry.task.error_code = WorkerErrorCode.INFERENCE_FAILED
            entry.task.error_message = "Local 2.5D engine is not configured."
            raise TaskExecutionError(
                entry.task.task_id,
                WorkerErrorCode.INFERENCE_FAILED,
                entry.task.error_message,
            )

        media_id = MediaSigner.generate_media_id()
        output_path = self.storage.allocate_media_path(media_id, entry.task.output_format)
        content_type = (
            "video/mp4" if entry.task.output_format == OutputFormat.MP4 else "image/gif"
        )
        options = LocalRenderOptions(
            max_image_side=self.config.max_image_side,
            enable_matting=self.config.local_enable_matting,
            motion_strength=self.config.local_motion_strength,
            enable_atmosphere=self.config.local_enable_atmosphere,
            ffmpeg_threads=self.config.ffmpeg_threads,
            models_dir=getattr(self._local_engine, "models_dir", None),
        )

        async with self._local_semaphore:
            start_ts = self._time_fn()
            try:
                rendered_path = await self._local_engine.render(
                    Path(entry.task.input_path),
                    output_path,
                    motion=entry.task.motion,
                    output_format=entry.task.output_format,
                    options=options,
                )
            except Exception as exc:
                self.storage.remove_file_quietly(output_path)
                self._mark_terminal(entry, TaskStatus.FAILED)
                entry.task.error_code = WorkerErrorCode.INFERENCE_FAILED
                entry.task.error_message = f"Local 2.5D render failed: {exc}"
                raise TaskExecutionError(
                    entry.task.task_id,
                    WorkerErrorCode.INFERENCE_FAILED,
                    entry.task.error_message,
                ) from exc

            elapsed_ms = max(0, int((self._time_fn() - start_ts) * 1000))
            resolved_rendered = Path(rendered_path)
            bytes_size = await asyncio.to_thread(lambda p: p.stat().st_size, resolved_rendered)

        record = self.storage.register_media(
            media_id=media_id,
            file_path=resolved_rendered,
            content_type=content_type,
            ttl_sec=self.config.temp_file_ttl_sec,
            now=self._time_fn(),
        )
        self._mark_terminal(entry, TaskStatus.COMPLETED)
        entry.task.fallback_reason = fallback_reason
        result = RenderResult(
            task_id=entry.task.task_id,
            engine=EngineKind.LOCAL_25D,
            output_format=entry.task.output_format,
            media_id=media_id,
            file_path=record.file_path,
            fallback_reason=fallback_reason,
            render_ms=elapsed_ms,
            bytes_size=bytes_size,
        )
        entry.result = result
        return result

    # ------------------------------------------------------------------
    # Worker 长轮询与任务回调操作
    # ------------------------------------------------------------------
    async def poll_next_task(
        self,
        worker_id: str,
        timeout_sec: float = 20.0,
        supported_motions: Sequence[str] | None = None,
    ) -> RenderTask | None:
        """长轮询拉取下一个待渲染 GPU 任务；`timeout_sec` 严格上限 `25s`。"""
        if self._closed:
            return None
        if not isinstance(worker_id, str) or not worker_id.strip():
            raise ValueError("worker_id must be a non-empty string.")
        if self._heartbeat is not None and self._heartbeat.status == WorkerStatus.DRAINING:
            return None

        clamped_timeout = max(0.0, min(float(timeout_sec), _MAX_POLL_TIMEOUT_SEC))
        motion_filter: set[str] | None = (
            {str(m).strip().lower() for m in supported_motions if str(m).strip()}
            if supported_motions
            else None
        )

        monotonic_deadline = time.monotonic() + clamped_timeout
        waiter = asyncio.Event()
        self._poll_waiters.add(waiter)
        try:
            while not self._closed:
                if self._heartbeat is not None and self._heartbeat.status == WorkerStatus.DRAINING:
                    return None

                task = self._pop_matching_task(motion_filter)
                if task is not None:
                    return task

                remaining = monotonic_deadline - time.monotonic()
                if remaining <= 0:
                    return None

                waiter.clear()
                try:
                    await asyncio.wait_for(waiter.wait(), timeout=remaining)
                except TimeoutError:
                    return None
        finally:
            self._poll_waiters.discard(waiter)
        return None

    def _pop_matching_task(self, motion_filter: set[str] | None) -> RenderTask | None:
        now = self._time_fn()
        for task_id in list(self._pending_queue):
            entry = self._tasks.get(task_id)
            if entry is None or entry.task.status != TaskStatus.QUEUED:
                self._remove_from_pending(task_id)
                continue

            if (now - entry.task.created_at) >= self.config.gpu_task_timeout_sec:
                self._remove_from_pending(task_id)
                entry.state_event.set()
                continue

            if motion_filter is not None and entry.task.motion.value not in motion_filter:
                continue

            self._remove_from_pending(task_id)
            entry.task.status = TaskStatus.DISPATCHED
            entry.task.dispatched_at = now
            entry.task.deadline_ts = now + self.config.gpu_task_timeout_sec
            entry.state_event.set()
            return entry.task
        return None

    def _require_active_dispatched_entry(self, task_id: str) -> _TaskEntry:
        entry = self._tasks.get(task_id)
        if entry is None:
            raise TaskStateError(
                404,
                WorkerErrorCode.TASK_NOT_FOUND,
                f"Task '{task_id}' not found.",
            )

        now = self._time_fn()
        if entry.task.status != TaskStatus.DISPATCHED:
            raise TaskStateError(
                410,
                WorkerErrorCode.TASK_EXPIRED,
                f"Task '{task_id}' is no longer dispatched (status={entry.task.status.value}).",
            )

        if entry.task.deadline_ts is not None and now >= entry.task.deadline_ts:
            # 唤醒等待协程立即转入超时降级或失败，并拒绝当前迟到请求
            entry.state_event.set()
            raise TaskStateError(
                410,
                WorkerErrorCode.TASK_EXPIRED,
                f"Task '{task_id}' exceeded GPU deadline.",
            )

        return entry

    def assert_task_accepting_result(self, task_id: str) -> RenderTask:
        """校验任务当前是否允许接收 `/result` 上传（在落盘大文件前提前校验）。"""
        return self._require_active_dispatched_entry(task_id).task

    def get_task_input(self, task_id: str) -> tuple[Path, str]:
        """获取处于 `DISPATCHED` 且未过期任务的输入图片路径与 MIME 类型。"""
        entry = self._require_active_dispatched_entry(task_id)
        input_path = Path(entry.task.input_path)
        if not input_path.is_file():
            raise TaskStateError(
                410,
                WorkerErrorCode.TASK_EXPIRED,
                f"Input image for task '{task_id}' is no longer available.",
            )
        return input_path, entry.task.input_content_type

    async def complete_gpu_task(
        self,
        task_id: str,
        temp_file_path: Path,
        *,
        output_format: OutputFormat | str,
        content_type: str,
        bytes_size: int,
        render_ms: int | None = None,
    ) -> RenderResult:
        """原子提交 Colab GPU 渲染成品，防止迟到回调覆盖已超时降级或已完成结果。"""
        try:
            entry = self._require_active_dispatched_entry(task_id)
        except TaskStateError:
            self.storage.remove_file_quietly(temp_file_path)
            raise

        parsed_format = _parse_output_format(output_format, self.config.default_output_format)
        media_id = MediaSigner.generate_media_id()
        final_path = self.storage.allocate_media_path(media_id, parsed_format)

        # 在让出事件循环前原子占用终态，杜绝并发 /result /fail 或超时竞态
        self._mark_terminal(entry, TaskStatus.COMPLETED)
        try:
            await asyncio.to_thread(os.replace, temp_file_path, final_path)
        except OSError as exc:
            self.storage.remove_file_quietly(temp_file_path)
            self._mark_terminal(entry, TaskStatus.FAILED)
            entry.task.error_code = WorkerErrorCode.INFERENCE_FAILED
            entry.task.error_message = f"Failed to persist GPU result file: {exc}"
            entry.terminal_error = TaskExecutionError(
                task_id,
                WorkerErrorCode.INFERENCE_FAILED,
                entry.task.error_message,
            )
            entry.state_event.set()
            raise

        record = self.storage.register_media(
            media_id=media_id,
            file_path=final_path,
            content_type=content_type,
            ttl_sec=self.config.temp_file_ttl_sec,
            now=self._time_fn(),
        )
        result = RenderResult(
            task_id=task_id,
            engine=EngineKind.COLAB_LIVEPORTRAIT,
            output_format=parsed_format,
            media_id=media_id,
            file_path=record.file_path,
            fallback_reason=None,
            render_ms=render_ms,
            bytes_size=bytes_size,
        )
        entry.result = result
        entry.state_event.set()
        return result

    def fail_gpu_task(
        self,
        task_id: str,
        *,
        error_code: WorkerErrorCode | str = WorkerErrorCode.INFERENCE_FAILED,
        message: str = "Worker reported failure.",
        fallback_recommended: bool = True,
    ) -> bool:
        """处理 Worker `/fail` 上报；返回 `fallback_triggered` 标志。"""
        entry = self._require_active_dispatched_entry(task_id)
        parsed_code = _parse_error_code(error_code)
        detail = message or parsed_code.value

        entry.task.error_code = parsed_code
        entry.task.error_message = detail

        if fallback_recommended and self.config.enable_local_fallback:
            entry.task.status = TaskStatus.FALLBACK_RUNNING
            entry.task.fallback_reason = parsed_code.value
            entry.fallback_requested = True
            entry.state_event.set()
            return True

        self._mark_terminal(entry, TaskStatus.FAILED)
        entry.terminal_error = TaskExecutionError(task_id, parsed_code, detail)
        entry.state_event.set()
        return False

    def _mark_terminal(
        self,
        entry: _TaskEntry,
        status: TaskStatus,
        now: float | None = None,
    ) -> None:
        entry.task.status = status
        entry.finished_at = self._time_fn() if now is None else now

    def prune_expired_tasks(self, now: float | None = None) -> int:
        """裁剪已进入终态且超过 `temp_file_ttl_sec` 的历史任务记录，防止内存无界增长。"""
        current_now = self._time_fn() if now is None else now
        ttl_sec = self.config.temp_file_ttl_sec
        removed = 0
        for task_id, entry in list(self._tasks.items()):
            if not entry.task.is_terminal():
                continue
            ref_ts = (
                entry.finished_at
                if entry.finished_at is not None
                else entry.task.deadline_ts or entry.task.dispatched_at or entry.task.created_at
            )
            if (current_now - ref_ts) > ttl_sec:
                self._tasks.pop(task_id, None)
                removed += 1
        return removed

    def check_timeouts(self) -> int:
        """主动扫描并唤醒已超时的在途/排队任务（便于假时钟确定性测试）。"""
        now = self._time_fn()
        woken = 0
        for entry in list(self._tasks.values()):
            task = entry.task
            if task.status == TaskStatus.QUEUED:
                if (
                    not self.is_worker_online(now)
                    or (now - task.created_at) >= self.config.gpu_task_timeout_sec
                ):
                    entry.state_event.set()
                    woken += 1
            elif task.status == TaskStatus.DISPATCHED:
                if task.deadline_ts is not None and now >= task.deadline_ts:
                    entry.state_event.set()
                    woken += 1
        self.prune_expired_tasks(now)
        return woken

    def get_task(self, task_id: str) -> RenderTask | None:
        """按 `task_id` 查询只读任务快照。"""
        entry = self._tasks.get(task_id)
        return None if entry is None else entry.task

    # ------------------------------------------------------------------
    # 状态快照与停机清理
    # ------------------------------------------------------------------
    def get_status_snapshot(self, user_id: str | None = None) -> dict[str, Any]:
        """导出可供 `/l2d status` 安全展示的运行状态快照（绝不包含敏感令牌）。"""
        now = self._time_fn()
        self._rollover_daily_quota_if_needed()

        queued_count = sum(
            1 for entry in self._tasks.values() if entry.task.status == TaskStatus.QUEUED
        )
        in_flight_count = sum(
            1 for entry in self._tasks.values() if entry.task.status == TaskStatus.DISPATCHED
        )

        snapshot: dict[str, Any] = {
            "worker_online": self.is_worker_online(now),
            "heartbeat": None if self._heartbeat is None else self._heartbeat.to_safe_dict(now),
            "queue_depth": queued_count,
            "in_flight_gpu_tasks": in_flight_count,
            "local_fallback_enabled": self.config.enable_local_fallback,
            "local_engine_busy": self._local_semaphore.locked(),
            "default_output_format": self.config.default_output_format,
        }

        if user_id is not None:
            cooldown_remaining = 0.0
            if self.config.user_cooldown_sec > 0:
                last_ts = self._last_user_request.get(user_id)
                if last_ts is not None:
                    cooldown_remaining = max(0.0, self.config.user_cooldown_sec - (now - last_ts))

            used = self._daily_usage.get(user_id, 0)
            limit = self.config.daily_limit_per_user
            remaining = None if limit == 0 else max(0, limit - used)
            snapshot["user"] = {
                "cooldown_remaining_sec": round(cooldown_remaining, 2),
                "daily_used": used,
                "daily_limit": limit,
                "daily_remaining": remaining,
            }

        return snapshot

    async def close(self) -> None:
        """优雅关闭队列管理器，唤醒所有长轮询与等待中的任务避免协程悬挂。"""
        self._closed = True
        self._notify_pollers()
        self._pending_queue.clear()
        for entry in list(self._tasks.values()):
            if not entry.task.is_terminal() and entry.terminal_error is None:
                self._mark_terminal(entry, TaskStatus.FAILED)
                entry.task.error_message = "QueueManager closed."
                entry.terminal_error = TaskExecutionError(
                    entry.task.task_id,
                    entry.task.error_code,
                    "QueueManager closed.",
                )
                entry.state_event.set()
