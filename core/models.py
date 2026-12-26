"""领域数据模型与枚举定义（Wave 1）。

职责说明：
- 定义任务生命周期状态（queued / dispatched / fallback_running / completed / failed）。
- 定义引擎类型（colab_liveportrait / local_25d）、动作预设与输出格式（mp4 / gif）。
- 定义 Worker 状态（ready / busy / draining）、心跳快照、任务模型、渲染结果与签名媒体元数据。
- 严格与 AstrBot 解耦，仅使用 Python 标准库。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

__all__ = [
    "EngineKind",
    "MediaRecord",
    "MotionPreset",
    "OutputFormat",
    "RenderResult",
    "RenderTask",
    "TaskStatus",
    "WorkerErrorCode",
    "WorkerHeartbeat",
    "WorkerStatus",
]


class TaskStatus(StrEnum):
    """渲染任务生命周期状态枚举。"""

    QUEUED = "queued"
    DISPATCHED = "dispatched"
    FALLBACK_RUNNING = "fallback_running"
    COMPLETED = "completed"
    FAILED = "failed"


class WorkerStatus(StrEnum):
    """Colab GPU Worker 运行状态枚举。"""

    READY = "ready"
    BUSY = "busy"
    DRAINING = "draining"


class EngineKind(StrEnum):
    """渲染引擎类型枚举。"""

    COLAB_LIVEPORTRAIT = "colab_liveportrait"
    LOCAL_25D = "local_25d"


class OutputFormat(StrEnum):
    """输出动图封装格式枚举。"""

    MP4 = "mp4"
    GIF = "gif"


class MotionPreset(StrEnum):
    """动作预设枚举（对应 Colab 驱动模板与本地 2.5D 参数预设）。"""

    IDLE = "idle"
    BLINK = "blink"
    SMILE = "smile"
    NOD = "nod"
    WINK = "wink"


class WorkerErrorCode(StrEnum):
    """反向连接 HTTP 协议标准化错误码（与 docs/02_worker_protocol.md 对齐）。"""

    UNAUTHORIZED = "ERR_UNAUTHORIZED"
    TASK_NOT_FOUND = "ERR_TASK_NOT_FOUND"
    TASK_EXPIRED = "ERR_TASK_EXPIRED"
    NO_FACE_DETECTED = "ERR_NO_FACE_DETECTED"
    GPU_OOM = "ERR_GPU_OOM"
    INFERENCE_FAILED = "ERR_INFERENCE_FAILED"
    PAYLOAD_TOO_LARGE = "ERR_PAYLOAD_TOO_LARGE"
    MEDIA_EXPIRED = "ERR_MEDIA_EXPIRED"
    INVALID_SIGNATURE = "ERR_INVALID_SIGNATURE"


@dataclass(slots=True)
class WorkerHeartbeat:
    """Colab Worker 心跳快照。"""

    worker_id: str
    gpu_name: str = "unknown"
    vram_free_mb: int = 0
    loaded_models: tuple[str, ...] = ()
    idle_sec: float = 0.0
    status: WorkerStatus = WorkerStatus.READY
    received_at: float = 0.0

    def is_online(self, now: float, timeout_sec: float) -> bool:
        """判断心跳在当前时间点是否视为在线。

        `status == draining` 或 `now - received_at > timeout_sec` 时判定离线。
        """
        if self.status == WorkerStatus.DRAINING:
            return False
        if timeout_sec <= 0:
            return False
        return (now - self.received_at) <= timeout_sec

    def to_safe_dict(self, now: float | None = None) -> dict[str, Any]:
        """导出可安全展示于日志或 `/l2d status` 的字典表示。"""
        data: dict[str, Any] = {
            "worker_id": self.worker_id,
            "gpu_name": self.gpu_name,
            "vram_free_mb": self.vram_free_mb,
            "loaded_models": list(self.loaded_models),
            "idle_sec": self.idle_sec,
            "status": self.status.value,
            "received_at": self.received_at,
        }
        if now is not None:
            data["age_sec"] = round(max(0.0, now - self.received_at), 3)
        return data


@dataclass(slots=True)
class RenderTask:
    """单个图片转 Live2D 渲染任务模型。"""

    task_id: str
    user_id: str
    motion: MotionPreset = MotionPreset.IDLE
    output_format: OutputFormat = OutputFormat.MP4
    force_local: bool = False
    status: TaskStatus = TaskStatus.QUEUED
    input_path: str = ""
    input_content_type: str = "image/png"
    max_image_side: int = 720
    created_at: float = 0.0
    dispatched_at: float | None = None
    deadline_ts: float | None = None
    fallback_reason: str | None = None
    error_code: WorkerErrorCode | None = None
    error_message: str | None = None

    def is_terminal(self) -> bool:
        """判断任务是否已进入终态（COMPLETED 或 FAILED）。"""
        return self.status in {TaskStatus.COMPLETED, TaskStatus.FAILED}

    def to_poll_payload(self) -> dict[str, Any]:
        """构造 `POST /worker/poll` 200 OK 协议载荷（绝不暴露服务端本地路径）。"""
        return {
            "task_id": self.task_id,
            "motion": self.motion.value,
            "output_format": self.output_format.value,
            "max_image_side": self.max_image_side,
            "input_path": f"/worker/tasks/{self.task_id}/input",
            "deadline_ts": self.deadline_ts,
        }


@dataclass(slots=True)
class RenderResult:
    """渲染完成结果模型。"""

    task_id: str
    engine: EngineKind
    output_format: OutputFormat
    media_id: str
    file_path: str
    fallback_reason: str | None = None
    render_ms: int | None = None
    bytes_size: int = 0


@dataclass(slots=True)
class MediaRecord:
    """临时媒体文件索引记录。"""

    media_id: str
    file_path: str
    content_type: str
    expires_at: float
    created_at: float = 0.0

    def is_expired(self, now: float) -> bool:
        """判断媒体记录在指定时间戳是否已过期（`now > expires_at` 视为过期）。"""
        return now > self.expires_at
