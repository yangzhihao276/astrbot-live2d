"""Google Colab Pro LivePortrait（动漫模式）纯出站反向连接 Worker（Wave 4）。

设计红线与约束：
- 纯出站 HTTP(S) 反向连接，绝不监听任何本地端口（与同机 `8000` 端口服务和平共存）。
- 独立于服务端 `core/` 与 `astrbot`，仅依赖 Python 标准库与 `aiohttp`，可直接拷入 Colab 运行。
- 所有 `/worker/*` 请求携带 `Authorization: Bearer <WORKER_TOKEN>`；日志、`__repr__` 与
  `to_safe_dict()` 严禁输出真实 Token。
- 所有 `torch` / CUDA / `google.colab` 依赖均采用懒加载，保证纯 CPU 本地离线环境可无报错导入。
- 空闲达到 `IDLE_UNASSIGN_MINUTES` 且无在途任务时，严格按顺序：
  1. 停止轮询与后台心跳任务；
  2. 发送一次 `status="draining"` 心跳通知服务端立即切回本地降级；
  3. 调用 `unassign_fn()`（默认 `google.colab.runtime.unassign()`）释放 GPU 省 CU。
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import gc
import inspect
import logging
import math
import os
import pickle
import re
import shutil
import sys
import tempfile
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Protocol
from urllib.parse import urlsplit

import aiohttp

__all__ = [
    "ANIME_LIP_KP_INDICES",
    "ANIME_MOTION_CLI_PROFILES",
    "ANIME_TEMPLATE_VERSION",
    "ANIME_WINK_EYE_KP_INDICES",
    "DEFAULT_DRIVE_ROOT",
    "DEFAULT_SUPPORTED_MOTIONS",
    "DEFAULT_WORKER_ID",
    "ERR_GPU_OOM",
    "ERR_INFERENCE_FAILED",
    "ERR_NO_FACE_DETECTED",
    "GpuOomError",
    "InferenceFailedError",
    "LivePortraitCliEngine",
    "LivePortraitEngineProtocol",
    "LivePortraitResidentEngine",
    "LivePortraitWorker",
    "MAX_POLL_TIMEOUT_SEC",
    "MAX_UPLOAD_BYTES",
    "NoFaceDetectedError",
    "Safe25DPostProcessor",
    "WORKER_CODE_VERSION",
    "WorkerConfig",
    "WorkerInferenceError",
    "_euler_deg_to_rot",
    "apply_hybrid_25d_postprocess",
    "build_face_protection_masks",
    "classify_inference_error",
    "default_cuda_cleanup",
    "default_gpu_probe",
    "default_unassign",
    "generate_anime_motion_templates",
    "main",
    "resolve_driving_template",
    "sample_v3_motion_spec",
]

logger = logging.getLogger("astrbot_live2d.colab_worker")

WORKER_CODE_VERSION = "3.0.0"

DEFAULT_WORKER_ID = "colab-pro-worker-01"
DEFAULT_DRIVE_ROOT = "/content/drive/MyDrive/astrbot_live2d"
DEFAULT_HEARTBEAT_INTERVAL_SEC = 10.0
DEFAULT_POLL_TIMEOUT_SEC = 20.0
DEFAULT_IDLE_UNASSIGN_MINUTES = 20.0
DEFAULT_SUPPORTED_MOTIONS: tuple[str, ...] = ("idle", "blink", "smile", "nod", "wink")

# 二次元 .pkl 运动模板版本（v3：官方转置欧拉角 + 零畸变微幅动作 + 严格锁唇/锁 kp17/kp19）
ANIME_TEMPLATE_VERSION = 3

# LivePortrait 官方关键点定义中嘴唇 6 个索引（非 smile 动作严格锁定为 0.0，杜绝乱动嘴）
ANIME_LIP_KP_INDICES: tuple[int, ...] = (6, 12, 14, 17, 19, 20)

# v3b 单眼 wink 允许激活的唯一关键点索引（杜绝牵动另一只眼或嘴唇）
ANIME_WINK_EYE_KP_INDICES: tuple[int, ...] = (11, 13, 1)

# 二次元专项动作 CLI / 降级配置（v3：crop_scale=2.3、det_thresh=0.30、driving_multiplier=0.70）
ANIME_MOTION_CLI_PROFILES: dict[str, dict[str, Any]] = {
    "wink": {
        "driving_multiplier": 0.70,
        "video_animation_region": "eyes",
        "crop_scale": 2.3,
        "det_thresh": 0.30,
        "flag_normalize_lip": False,
    },
    "blink": {
        "driving_multiplier": 0.70,
        "video_animation_region": "eyes",
        "crop_scale": 2.3,
        "det_thresh": 0.30,
        "flag_normalize_lip": False,
    },
    "nod": {
        "driving_multiplier": 0.70,
        "video_animation_region": "pose",
        "crop_scale": 2.3,
        "det_thresh": 0.30,
        "flag_normalize_lip": False,
    },
    "idle": {
        "driving_multiplier": 0.70,
        "video_animation_region": "all",
        "crop_scale": 2.3,
        "det_thresh": 0.30,
        "flag_normalize_lip": False,
    },
    "smile": {
        "driving_multiplier": 0.70,
        "video_animation_region": "exp",
        "crop_scale": 2.3,
        "det_thresh": 0.30,
        "flag_normalize_lip": False,
    },
}

MAX_POLL_TIMEOUT_SEC = 25.0
MAX_UPLOAD_BYTES = 32 * 1024 * 1024
_MASKED_SECRET = "***"
_MOTION_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,32}$")
_SAFE_TASK_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")

ERR_NO_FACE_DETECTED = "ERR_NO_FACE_DETECTED"
ERR_GPU_OOM = "ERR_GPU_OOM"
ERR_INFERENCE_FAILED = "ERR_INFERENCE_FAILED"

_NO_FACE_MARKERS = (
    "no face",
    "no frontal face",
    "face not detected",
    "failed to detect face",
    "no landmark",
    "0 faces",
    "zero face",
)
_OOM_MARKERS = (
    "out of memory",
    "cuda oom",
    "cuda error: out of memory",
    "cudnn_status_alloc_failed",
    "memoryerror",
)


# ---------------------------------------------------------------------------
# 标准推理异常与错误码映射
# ---------------------------------------------------------------------------
class WorkerInferenceError(RuntimeError):
    """Worker 侧标准化推理异常（对齐 `docs/02_worker_protocol.md` 错误码表）。"""

    def __init__(
        self,
        message: str,
        *,
        error_code: str = ERR_INFERENCE_FAILED,
        fallback_recommended: bool = True,
    ) -> None:
        self.error_code = error_code
        self.fallback_recommended = bool(fallback_recommended)
        self.message = message
        super().__init__(message)


class NoFaceDetectedError(WorkerInferenceError):
    """未检出适合 LivePortrait 驱动的正脸（如过肩侧颜/背影/静物）。"""

    def __init__(
        self,
        message: str = "No frontal face landmarks detected for LivePortrait driving.",
        *,
        fallback_recommended: bool = True,
    ) -> None:
        super().__init__(
            message,
            error_code=ERR_NO_FACE_DETECTED,
            fallback_recommended=fallback_recommended,
        )


class GpuOomError(WorkerInferenceError):
    """Colab GPU 显存不足异常（可能与同机 8000 服务竞争显存）。"""

    def __init__(
        self,
        message: str = "CUDA out of memory during LivePortrait inference.",
        *,
        fallback_recommended: bool = True,
    ) -> None:
        super().__init__(
            message,
            error_code=ERR_GPU_OOM,
            fallback_recommended=fallback_recommended,
        )


class InferenceFailedError(WorkerInferenceError):
    """LivePortrait 推理或封装过程中的通用失败异常。"""

    def __init__(
        self,
        message: str = "LivePortrait inference failed.",
        *,
        fallback_recommended: bool = True,
    ) -> None:
        super().__init__(
            message,
            error_code=ERR_INFERENCE_FAILED,
            fallback_recommended=fallback_recommended,
        )


class _UnauthorizedError(RuntimeError):
    """内部控制异常：收到 HTTP 401，立即终止 Worker。"""


class _TransientHttpError(RuntimeError):
    """内部控制异常：网络故障或 HTTP 5xx，允许受限退避重试。"""


def classify_inference_error(output_text: str) -> WorkerInferenceError:
    """根据子进程错误日志关键字映射为标准 `WorkerInferenceError`。"""
    lowered = output_text.lower()
    snippet = output_text.strip().splitlines()
    summary = snippet[-1][:300] if snippet else "LivePortrait subprocess failed."
    if any(marker in lowered for marker in _OOM_MARKERS):
        return GpuOomError(f"GPU OOM detected: {summary}")
    if any(marker in lowered for marker in _NO_FACE_MARKERS):
        return NoFaceDetectedError(f"No frontal face detected: {summary}")
    return InferenceFailedError(f"Inference failed: {summary}")


# ---------------------------------------------------------------------------
# 配置模型（脱敏安全）
# ---------------------------------------------------------------------------
def _parse_bool_env(name: str, raw: str | None, default: bool) -> bool:
    if raw is None or raw.strip() == "":
        return default
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Environment variable '{name}' must be a boolean, got {raw!r}.")


def _parse_float_env(name: str, raw: str | None, default: float) -> float:
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Environment variable '{name}' must be a number, got {raw!r}.") from exc


def _validate_api_base(raw_url: str) -> str:
    if not isinstance(raw_url, str):
        raise ValueError("Config 'api_base' must be a string.")
    normalized = raw_url.strip().rstrip("/")
    if not normalized:
        raise ValueError("Config 'api_base' (L2D_API_BASE) is required and must not be empty.")
    parsed = urlsplit(normalized)
    if parsed.scheme.lower() not in {"http", "https"}:
        raise ValueError("Config 'api_base' must use http:// or https:// scheme.")
    if not parsed.netloc or not parsed.hostname:
        raise ValueError("Config 'api_base' must include a valid host.")
    if parsed.query or parsed.fragment:
        raise ValueError("Config 'api_base' must not contain query parameters or fragments.")
    return normalized


@dataclass(slots=True, repr=False)
class WorkerConfig:
    """Colab Pro Worker 运行配置（与 `deploy/env.example` 环境变量逐字对齐）。"""

    api_base: str
    worker_token: str
    worker_id: str = DEFAULT_WORKER_ID
    drive_root: str = DEFAULT_DRIVE_ROOT
    heartbeat_interval_sec: float = DEFAULT_HEARTBEAT_INTERVAL_SEC
    poll_timeout_sec: float = DEFAULT_POLL_TIMEOUT_SEC
    idle_unassign_minutes: float = DEFAULT_IDLE_UNASSIGN_MINUTES
    enable_auto_unassign: bool = True
    enable_resident_engine: bool = True
    enable_hybrid_postprocess: bool = True
    supported_motions: tuple[str, ...] = DEFAULT_SUPPORTED_MOTIONS

    def __post_init__(self) -> None:
        self.api_base = _validate_api_base(self.api_base)

        if not isinstance(self.worker_token, str) or not self.worker_token.strip():
            raise ValueError(
                "Config 'worker_token' (WORKER_TOKEN) is required and must not be empty."
            )
        self.worker_token = self.worker_token.strip()

        if not isinstance(self.worker_id, str) or not self.worker_id.strip():
            raise ValueError("Config 'worker_id' must be a non-empty string.")
        self.worker_id = self.worker_id.strip()

        if not isinstance(self.drive_root, str) or not self.drive_root.strip():
            raise ValueError("Config 'drive_root' must be a non-empty string.")
        self.drive_root = self.drive_root.strip()

        if (
            isinstance(self.heartbeat_interval_sec, bool)
            or not isinstance(self.heartbeat_interval_sec, int | float)
            or self.heartbeat_interval_sec <= 0
        ):
            raise ValueError("Config 'heartbeat_interval_sec' must be a positive number.")
        self.heartbeat_interval_sec = float(self.heartbeat_interval_sec)

        if (
            isinstance(self.poll_timeout_sec, bool)
            or not isinstance(self.poll_timeout_sec, int | float)
            or self.poll_timeout_sec <= 0
        ):
            raise ValueError("Config 'poll_timeout_sec' must be a positive number.")
        self.poll_timeout_sec = min(float(self.poll_timeout_sec), MAX_POLL_TIMEOUT_SEC)

        if (
            isinstance(self.idle_unassign_minutes, bool)
            or not isinstance(self.idle_unassign_minutes, int | float)
            or self.idle_unassign_minutes <= 0
        ):
            raise ValueError("Config 'idle_unassign_minutes' must be a positive number.")
        self.idle_unassign_minutes = float(self.idle_unassign_minutes)

        if not isinstance(self.enable_auto_unassign, bool):
            raise ValueError("Config 'enable_auto_unassign' must be a boolean.")
        if not isinstance(self.enable_resident_engine, bool):
            raise ValueError("Config 'enable_resident_engine' must be a boolean.")
        if not isinstance(self.enable_hybrid_postprocess, bool):
            raise ValueError("Config 'enable_hybrid_postprocess' must be a boolean.")

        normalized_motions: list[str] = []
        for item in self.supported_motions:
            clean = str(item).strip().lower()
            if not clean or not _MOTION_NAME_RE.fullmatch(clean):
                raise ValueError(f"Invalid motion preset name: {item!r}.")
            if clean not in normalized_motions:
                normalized_motions.append(clean)
        if not normalized_motions:
            raise ValueError("Config 'supported_motions' must contain at least one motion.")
        self.supported_motions = tuple(normalized_motions)

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> WorkerConfig:
        """从环境变量字典构造 `WorkerConfig`。"""
        env = os.environ if environ is None else environ
        raw_motions = env.get("SUPPORTED_MOTIONS")
        if raw_motions and raw_motions.strip():
            motions = tuple(part.strip() for part in raw_motions.split(",") if part.strip())
        else:
            motions = DEFAULT_SUPPORTED_MOTIONS

        return cls(
            api_base=env.get("L2D_API_BASE", ""),
            worker_token=env.get("WORKER_TOKEN", ""),
            worker_id=env.get("WORKER_ID", DEFAULT_WORKER_ID) or DEFAULT_WORKER_ID,
            drive_root=env.get("DRIVE_ROOT", DEFAULT_DRIVE_ROOT) or DEFAULT_DRIVE_ROOT,
            heartbeat_interval_sec=_parse_float_env(
                "HEARTBEAT_INTERVAL_SEC",
                env.get("HEARTBEAT_INTERVAL_SEC"),
                DEFAULT_HEARTBEAT_INTERVAL_SEC,
            ),
            poll_timeout_sec=_parse_float_env(
                "POLL_TIMEOUT_SEC",
                env.get("POLL_TIMEOUT_SEC"),
                DEFAULT_POLL_TIMEOUT_SEC,
            ),
            idle_unassign_minutes=_parse_float_env(
                "IDLE_UNASSIGN_MINUTES",
                env.get("IDLE_UNASSIGN_MINUTES"),
                DEFAULT_IDLE_UNASSIGN_MINUTES,
            ),
            enable_auto_unassign=_parse_bool_env(
                "ENABLE_AUTO_UNASSIGN",
                env.get("ENABLE_AUTO_UNASSIGN"),
                True,
            ),
            enable_resident_engine=_parse_bool_env(
                "ENABLE_RESIDENT_ENGINE",
                env.get("ENABLE_RESIDENT_ENGINE"),
                True,
            ),
            enable_hybrid_postprocess=_parse_bool_env(
                "ENABLE_HYBRID_POSTPROCESS",
                env.get("ENABLE_HYBRID_POSTPROCESS"),
                True,
            ),
            supported_motions=motions,
        )

    def to_safe_dict(self) -> dict[str, Any]:
        """导出脱敏字典，`worker_token` 固定掩码为 `'***'`。"""
        return {
            "api_base": self.api_base,
            "worker_token": _MASKED_SECRET if self.worker_token else "",
            "worker_id": self.worker_id,
            "drive_root": self.drive_root,
            "heartbeat_interval_sec": self.heartbeat_interval_sec,
            "poll_timeout_sec": self.poll_timeout_sec,
            "idle_unassign_minutes": self.idle_unassign_minutes,
            "enable_auto_unassign": self.enable_auto_unassign,
            "enable_resident_engine": self.enable_resident_engine,
            "enable_hybrid_postprocess": self.enable_hybrid_postprocess,
            "supported_motions": list(self.supported_motions),
        }

    def __repr__(self) -> str:
        safe_items = ", ".join(f"{k}={v!r}" for k, v in self.to_safe_dict().items())
        return f"WorkerConfig({safe_items})"


# ---------------------------------------------------------------------------
# 二次元 Live2D v3b 运动曲线、官方欧拉角公式与 `.pkl` 模板生成器
# ---------------------------------------------------------------------------
def _raised_cosine_pulse(
    t: float,
    t_start: float,
    t_end: float,
    *,
    hold_frac: float = 0.0,
) -> float:
    """C¹ 平滑对称梯形余弦脉冲，区间外严格为 0.0。"""
    if t <= t_start or t >= t_end:
        return 0.0
    dur = max(t_end - t_start, 1e-6)
    hold_dur = max(0.0, min(dur, dur * hold_frac))
    edge = max(0.5 * (dur - hold_dur), 1e-6)
    if t < t_start + edge:
        return 0.5 * (1.0 - math.cos(math.pi * (t - t_start) / edge))
    if t <= t_end - edge:
        return 1.0
    return 0.5 * (1.0 + math.cos(math.pi * (t - (t_end - edge)) / edge))


def _blink_envelope(
    t: float,
    t_start: float,
    t_end: float,
    *,
    close_frac: float = 0.32,
    hold_frac: float = 0.14,
) -> float:
    """C¹ 平滑非对称瞬眨包络（快闭、短停、略慢睁），区间外严格为 0.0。"""
    if t <= t_start or t >= t_end:
        return 0.0
    dur = max(t_end - t_start, 1e-6)
    close_dur = max(dur * close_frac, 1e-6)
    hold_dur = max(0.0, dur * hold_frac)
    open_start = t_start + close_dur + hold_dur
    open_dur = max(t_end - open_start, 1e-6)
    if t < t_start + close_dur:
        return 0.5 * (1.0 - math.cos(math.pi * (t - t_start) / close_dur))
    if t <= open_start:
        return 1.0
    return 0.5 * (1.0 + math.cos(math.pi * (t - open_start) / open_dur))


def _euler_deg_to_rot(
    pitch_deg: float,
    yaw_deg: float,
    roll_deg: float,
    np_mod: Any | None = None,
) -> Any:
    """严格对齐 LivePortrait 官方 `src/utils/camera.py:get_rotation_matrix`。

    使用 `rot = rot_z @ rot_y @ rot_x` 并返回转置 `rot.T`（shape `(3, 3)` float32 正交矩阵），
    确保 `x_c_s @ R_new` 与 LivePortrait 官方坐标系完全一致。
    """
    if np_mod is None:
        import numpy as np_mod  # type: ignore[import-not-found,no-redef]

    rx = math.radians(pitch_deg)
    ry = math.radians(yaw_deg)
    rz = math.radians(roll_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    rot_x = np_mod.array(
        [[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]],
        dtype=np_mod.float32,
    )
    rot_y = np_mod.array(
        [[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]],
        dtype=np_mod.float32,
    )
    rot_z = np_mod.array(
        [[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]],
        dtype=np_mod.float32,
    )
    return (rot_z @ rot_y @ rot_x).T.astype(np_mod.float32)


def sample_v3_motion_spec(
    motion: str,
    t_sec: float,
    duration_sec: float = 3.0,
) -> dict[str, Any]:
    """采样 T4 视觉验收通过的 v3b 5 套闭环动作瞬时控制参数（75 帧 25fps 3.0s）。"""
    clean_motion = str(motion).strip().lower()
    dur = max(float(duration_sec), 1e-6)
    t = max(0.0, min(dur, float(t_sec)))
    u = t / dur
    omega = 2.0 * math.pi * u

    pitch = 0.0
    yaw = 0.0
    roll = 0.0
    eye_weight = 0.0
    eye_scale = 0.0
    eye_target = 0.06
    wink_isolated = False
    smile_weight = 0.0

    if clean_motion == "idle":
        yaw = 1.0 * math.sin(omega)
        roll = 0.7 * math.sin(2.0 * omega)
        pitch = 0.5 * math.sin(omega)
        eye_weight = _blink_envelope(t, 1.26, 1.54)
        eye_scale = 0.64
        eye_target = 0.06
    elif clean_motion == "blink":
        yaw = 0.7 * math.sin(omega)
        roll = 0.5 * math.sin(2.0 * omega)
        pitch = 0.4 * math.sin(omega)
        b1 = _blink_envelope(t, 0.65, 0.93)
        b2 = _blink_envelope(t, 1.85, 2.13)
        eye_weight = max(b1, b2)
        eye_scale = 0.64
        eye_target = 0.06
    elif clean_motion == "wink":
        # 短促灵动 wink（t=0.76~1.52s，峰值保持约 0.36s）
        w = _blink_envelope(t, 0.76, 1.52, close_frac=0.21, hold_frac=0.474)
        pose_w = _raised_cosine_pulse(t, 0.55, 1.75, hold_frac=0.30)
        roll = -1.5 * pose_w
        yaw = 1.0 * pose_w
        pitch = 0.3 * pose_w
        eye_weight = w
        eye_scale = 0.60
        eye_target = 0.06
        wink_isolated = True
    elif clean_motion == "smile":
        # 平滑微笑包络（t=0.40~2.55s），闭口/微扬微笑 + 温和笑眼
        s = _raised_cosine_pulse(t, 0.40, 2.55, hold_frac=0.48)
        pitch = 0.9 * s
        roll = 0.8 * s
        yaw = 0.6 * math.sin(omega)
        smile_weight = s
        eye_weight = s
        eye_scale = 0.32
        eye_target = 0.22
    elif clean_motion == "nod":
        # 温和点头 pitch=+2.5°（t=0.55~1.65s）+ 轻柔 yaw/roll + 瞬眨（t=1.26~1.54s）
        n = _raised_cosine_pulse(t, 0.55, 1.65, hold_frac=0.22)
        pitch = 2.5 * n
        yaw = 0.6 * math.sin(omega)
        roll = 0.4 * math.sin(2.0 * omega)
        eye_weight = _blink_envelope(t, 1.26, 1.54)
        eye_scale = 0.64
        eye_target = 0.06
    else:
        raise InferenceFailedError(f"Unsupported anime motion preset: {motion!r}.")

    return {
        "pitch": pitch,
        "yaw": yaw,
        "roll": roll,
        "eye_weight": eye_weight,
        "eye_scale": eye_scale,
        "eye_target": eye_target,
        "wink_isolated": wink_isolated,
        "smile_weight": smile_weight,
    }


def _build_v3_smile_exp_delta(np_mod: Any, smile_weight: float) -> Any:
    """构造 v3b 闭口微扬微笑关键点增量（严格锁零 `kp[19]` 与 `kp[17]`）。"""
    delta = np_mod.zeros((1, 21, 3), dtype=np_mod.float32)
    s = float(smile_weight)
    if s > 0.0:
        delta[0, 14, 1] = -0.007 * s
        delta[0, 20, 1] = -0.010 * s
    # 硬锁零防开口黑洞
    delta[0, 17, :] = 0.0
    delta[0, 19, :] = 0.0
    return delta


def _motion_region_for_template(motion: str, template_path: Path | None) -> tuple[str, float]:
    clean_motion = str(motion).strip().lower()
    profile = ANIME_MOTION_CLI_PROFILES.get(
        clean_motion,
        {
            "driving_multiplier": 0.70,
            "video_animation_region": "all",
            "crop_scale": 2.3,
            "det_thresh": 0.30,
        },
    )
    multiplier = float(profile["driving_multiplier"])
    if template_path is not None and template_path.suffix.lower() == ".pkl":
        return "all", multiplier
    return str(profile["video_animation_region"]), multiplier


def _motion_crop_scale(motion: str) -> float:
    clean_motion = str(motion).strip().lower()
    profile = ANIME_MOTION_CLI_PROFILES.get(clean_motion)
    if profile is not None and "crop_scale" in profile:
        return float(profile["crop_scale"])
    return 2.3


def _motion_det_thresh(motion: str) -> float:
    clean_motion = str(motion).strip().lower()
    profile = ANIME_MOTION_CLI_PROFILES.get(clean_motion)
    if profile is not None and "det_thresh" in profile:
        return float(profile["det_thresh"])
    return 0.30


def _build_single_anime_template(np_mod: Any, motion: str) -> dict[str, Any]:
    """构建单个兼容人类版 LivePortrait 管线的 v3 零畸变 `.pkl` 运动模板（75 帧 25 FPS）。"""
    n_frames = 75
    output_fps = 25
    duration_sec = n_frames / float(output_fps)

    def _raw_pose_and_exp(t_sec: float) -> tuple[float, float, float, Any]:
        spec = sample_v3_motion_spec(motion, t_sec, duration_sec=duration_sec)
        exp = np_mod.zeros((1, 21, 3), dtype=np_mod.float32)

        w_eye = float(spec["eye_weight"]) * float(spec["eye_scale"])
        if motion == "wink":
            # 仅激活 [11, 13, 1]，杜绝右眼/嘴唇联动与眼眶横拉
            exp[0, 11, 1] = 0.022 * w_eye
            exp[0, 13, 1] = -0.005 * w_eye
            exp[0, 1, 1] = 0.0022 * w_eye
        elif motion == "smile":
            # 闭口微扬微笑：仅 kp[14].y=-0.007、kp[20].y=-0.010，严格锁零 kp[19]/kp[17]
            exp += _build_v3_smile_exp_delta(np_mod, float(spec["smile_weight"]))
            # 温和笑眼（无 gaze_x 横拉、无 kp[3]/kp[7]/kp[17]）
            squint = float(spec["eye_weight"]) * float(spec["eye_scale"])
            exp[0, 11, 1] = 0.010 * squint
            exp[0, 13, 1] = -0.003 * squint
            exp[0, 15, 1] = 0.010 * squint
            exp[0, 16, 1] = -0.003 * squint
        else:
            # idle / blink / nod：纯净双眼瞬眨（无 gaze_x、无 kp[3]/kp[7]/kp[17]）
            exp[0, 11, 1] = 0.022 * w_eye
            exp[0, 13, 1] = -0.005 * w_eye
            exp[0, 15, 1] = 0.022 * w_eye
            exp[0, 16, 1] = -0.005 * w_eye

        # 严格安全护栏：清除 kp[3]/kp[7] 与水平眼眶横拉
        exp[0, 3, :] = 0.0
        exp[0, 7, :] = 0.0
        exp[0, 11, 0] = 0.0
        exp[0, 15, 0] = 0.0

        if motion != "smile":
            for lip_idx in ANIME_LIP_KP_INDICES:
                exp[0, lip_idx, :] = 0.0
        else:
            exp[0, 17, :] = 0.0
            exp[0, 19, :] = 0.0

        return float(spec["pitch"]), float(spec["yaw"]), float(spec["roll"]), exp

    pitch0, yaw0, roll0, exp0 = _raw_pose_and_exp(0.0)
    motion_list: list[dict[str, Any]] = []
    c_eyes_lst: list[Any] = []
    c_lip_lst: list[Any] = []

    for frame_idx in range(n_frames):
        t_sec = frame_idx / float(output_fps)
        pitch, yaw, roll, exp = _raw_pose_and_exp(t_sec)
        rel_exp = (exp - exp0).astype(np_mod.float32)
        rel_exp[0, 3, :] = 0.0
        rel_exp[0, 7, :] = 0.0
        if motion != "smile":
            for lip_idx in ANIME_LIP_KP_INDICES:
                rel_exp[0, lip_idx, :] = 0.0
        else:
            rel_exp[0, 17, :] = 0.0
            rel_exp[0, 19, :] = 0.0

        rot = _euler_deg_to_rot(
            pitch - pitch0, yaw - yaw0, roll - roll0, np_mod=np_mod
        ).reshape(1, 3, 3)
        trans = np_mod.zeros((1, 3), dtype=np_mod.float32)
        scale = np_mod.array([[1.0]], dtype=np_mod.float32)
        motion_list.append(
            {
                "scale": scale,
                "R": rot,
                "exp": rel_exp,
                "t": trans,
            }
        )
        c_eyes_lst.append(np_mod.array([[0.35, 0.35]], dtype=np_mod.float32))
        c_lip_lst.append(np_mod.array([[0.0]], dtype=np_mod.float32))

    return {
        "template_version": ANIME_TEMPLATE_VERSION,
        "n_frames": n_frames,
        "output_fps": output_fps,
        "motion": motion_list,
        "c_eyes_lst": c_eyes_lst,
        "c_lip_lst": c_lip_lst,
    }


def generate_anime_motion_templates(
    templates_dir: Path,
    *,
    overwrite: bool = False,
) -> dict[str, Path]:
    """懒加载 NumPy 生成 5 个二次元 Live2D 运动模板（`.pkl`）至指定目录。"""
    import numpy as np  # type: ignore[import-not-found]

    target_dir = Path(templates_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    generated: dict[str, Path] = {}

    for motion in DEFAULT_SUPPORTED_MOTIONS:
        out_path = target_dir / f"{motion}.pkl"
        if out_path.is_file() and not overwrite:
            generated[motion] = out_path
            continue

        template = _build_single_anime_template(np, motion)
        fd, tmp_name = tempfile.mkstemp(
            dir=str(target_dir),
            prefix=f".{motion}_",
            suffix=".pkl.tmp",
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as fp:
                pickle.dump(template, fp, protocol=4)
            os.replace(tmp_path, out_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
        generated[motion] = out_path

    return generated


def resolve_driving_template(drive_root: Path, motion: str) -> Path:
    """解析动作驱动模板路径，兼容 `.pkl` 运动模板与 `.mp4` 驱动视频。

    查找顺序：
    1. `<drive_root>/driving_templates/<motion>.pkl`
    2. `<drive_root>/driving_templates/<motion>.mp4`
    3. `<drive_root>/driving_templates/idle.pkl`
    4. `<drive_root>/driving_templates/idle.mp4`
    全部缺失时抛出 `InferenceFailedError`。
    """
    clean_motion = str(motion).strip().lower()
    if not _MOTION_NAME_RE.fullmatch(clean_motion):
        raise InferenceFailedError(f"Invalid motion preset name: {motion!r}.")

    templates_dir = Path(drive_root) / "driving_templates"
    candidates = (
        templates_dir / f"{clean_motion}.pkl",
        templates_dir / f"{clean_motion}.mp4",
        templates_dir / "idle.pkl",
        templates_dir / "idle.mp4",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate

    raise InferenceFailedError(
        f"Driving template not found for motion '{clean_motion}' "
        f"and fallback 'idle.pkl'/'idle.mp4' are missing in {templates_dir}."
    )


def default_gpu_probe() -> tuple[str, int, list[str]]:
    """探测当前 GPU 型号与空闲显存（懒加载 `torch`，无 CUDA 环境安全降级）。"""
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            gpu_name = str(torch.cuda.get_device_name(0))
            free_bytes, _total_bytes = torch.cuda.mem_get_info(0)
            vram_free_mb = max(0, int(free_bytes // (1024 * 1024)))
            return gpu_name, vram_free_mb, ["liveportrait_anime"]
    except Exception:
        pass
    return "cpu", 0, []


def default_cuda_cleanup() -> None:
    """释放 PyTorch CUDA 缓存显存（懒加载 `torch`，安全忽略无 CUDA 异常）。"""
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass


def default_unassign() -> None:
    """调用 Google Colab `runtime.unassign()` 自动释放 GPU 省 CU。"""
    from google.colab import runtime  # type: ignore[import-not-found]

    runtime.unassign()


# ---------------------------------------------------------------------------
# v3 203 点精确人脸硬保护 Safe 2.5D 后处理管线（零脸部畸变硬保证）
# ---------------------------------------------------------------------------
def _extract_valid_landmarks_2d(
    landmarks_ori: Any | None,
    width: int,
    height: int,
    np_mod: Any,
) -> Any | None:
    """校验并规整原图坐标系 2D 关键点 `(N, 2)`，异常或越界时返回 `None`。"""
    if landmarks_ori is None:
        return None
    try:
        pts = np_mod.asarray(landmarks_ori, dtype=np_mod.float32)
    except Exception:
        return None
    if pts.ndim == 3 and pts.shape[0] == 1:
        pts = pts[0]
    if pts.ndim != 2 or pts.shape[0] < 5 or pts.shape[1] < 2:
        return None
    pts_2d = pts[:, :2]
    finite_mask = np_mod.all(np_mod.isfinite(pts_2d), axis=1)
    pts_2d = pts_2d[finite_mask]
    if pts_2d.shape[0] < 5:
        return None

    # 护栏：防止误乘 M_c2o 等导致关键点整体飞出画幅
    in_bounds = (
        (pts_2d[:, 0] >= -0.15 * width)
        & (pts_2d[:, 0] <= 1.15 * width)
        & (pts_2d[:, 1] >= -0.15 * height)
        & (pts_2d[:, 1] <= 1.15 * height)
    )
    if float(np_mod.mean(in_bounds)) < 0.75:
        logger.warning(
            "Discarding out-of-bounds landmarks_ori (in_bounds=%.2f) for Safe25DPostProcessor.",
            float(np_mod.mean(in_bounds)),
        )
        return None
    return pts_2d


def build_face_protection_masks(
    width: int,
    height: int,
    landmarks_ori: Any | None,
    *,
    np_mod: Any | None = None,
    cv2_mod: Any | None = None,
    ellipse_expand: float = 1.36,
) -> tuple[Any, Any, float, float, bool]:
    """基于原图坐标系 203 点关键点构建硬保护人脸掩码与安全非刚体掩码。

    返回 `(core_protect_mask, nonrigid_mask, chin_y, face_h, has_landmarks)`：
    - 当 `landmarks_ori` 有效时：`core_protect_mask` 覆盖凸包 + 外扩拟合椭圆（额头、刘海、
      双耳、双颊、下颌、下巴）并适度膨胀；强制 `nonrigid_mask[core_protect_mask > 0.5] == 0.0`。
    - 当 `landmarks_ori` 为 `None` 或无效时：绝不使用帧差猜测掩码，返回全保护
      (`nonrigid_mask == 0.0`)，由 `Safe25DPostProcessor` 仅执行纯刚体微呼吸缩放。
    """
    if np_mod is None:
        import numpy as np_mod  # type: ignore[import-not-found,no-redef]
    if cv2_mod is None:
        import cv2 as cv2_mod  # type: ignore[import-not-found,no-redef]

    pts = _extract_valid_landmarks_2d(landmarks_ori, width, height, np_mod)
    if pts is None:
        core_all = np_mod.ones((height, width), dtype=np_mod.float32)
        nonrigid_none = np_mod.zeros((height, width), dtype=np_mod.float32)
        return core_all, nonrigid_none, float(height), float(height), False

    pts_clipped = np_mod.empty_like(pts, dtype=np_mod.float32)
    pts_clipped[:, 0] = np_mod.clip(pts[:, 0], 0.0, float(max(width - 1, 1)))
    pts_clipped[:, 1] = np_mod.clip(pts[:, 1], 0.0, float(max(height - 1, 1)))

    min_y = float(np_mod.min(pts_clipped[:, 1]))
    chin_y = float(np_mod.max(pts_clipped[:, 1]))
    face_h = max(1.0, chin_y - min_y)
    min_x = float(np_mod.min(pts_clipped[:, 0]))
    max_x = float(np_mod.max(pts_clipped[:, 0]))
    face_w = max(1.0, max_x - min_x)
    face_ref = max(face_w, face_h)

    core_u8 = np_mod.zeros((height, width), dtype=np_mod.uint8)
    hull = cv2_mod.convexHull(pts_clipped.astype(np_mod.float32))
    cv2_mod.fillConvexPoly(core_u8, np_mod.round(hull).astype(np_mod.int32), 255)

    expand = max(1.32, min(1.38, float(ellipse_expand)))
    if len(hull) >= 5:
        try:
            (ecx, ecy), (ma, mi), angle = cv2_mod.fitEllipse(hull.astype(np_mod.float32))
            axes = (
                max(1, int(round(ma * 0.5 * expand))),
                max(1, int(round(mi * 0.5 * expand))),
            )
            center = (int(round(ecx)), int(round(ecy)))
            cv2_mod.ellipse(core_u8, center, axes, float(angle), 0.0, 360.0, 255, -1)
        except Exception:
            cx = 0.5 * (min_x + max_x)
            cy = 0.5 * (min_y + chin_y)
            axes = (
                max(1, int(round(face_w * 0.5 * expand))),
                max(1, int(round(face_h * 0.5 * expand))),
            )
            cv2_mod.ellipse(
                core_u8, (int(round(cx)), int(round(cy))), axes, 0.0, 0.0, 360.0, 255, -1
            )
    else:
        cx = 0.5 * (min_x + max_x)
        cy = 0.5 * (min_y + chin_y)
        axes = (
            max(1, int(round(face_w * 0.5 * expand))),
            max(1, int(round(face_h * 0.5 * expand))),
        )
        cv2_mod.ellipse(core_u8, (int(round(cx)), int(round(cy))), axes, 0.0, 0.0, 360.0, 255, -1)

    # 适度膨胀确保额头/刘海/双耳/下颌边缘完整进入硬保护区
    dilate_k = max(5, int(round(face_ref * 0.08)) | 1)
    kernel = cv2_mod.getStructuringElement(cv2_mod.MORPH_ELLIPSE, (dilate_k, dilate_k))
    core_u8 = cv2_mod.dilate(core_u8, kernel, iterations=1)

    core_protect_mask = (core_u8 > 127).astype(np_mod.float32)

    # 向外宽幅高斯羽化，同时确保 core_protect_mask 内值 >= 1.0
    feather_k = max(15, int(round(min(width, height) * 0.16)) | 1)
    feathered = cv2_mod.GaussianBlur(core_protect_mask, (feather_k, feather_k), 0)
    feathered = np_mod.maximum(feathered, core_protect_mask)

    nonrigid_mask = np_mod.clip(1.0 - feathered, 0.0, 1.0).astype(np_mod.float32)
    # 硬不变量：人脸核心保护区内非刚体位移严格为 0.0
    nonrigid_mask[core_protect_mask > 0.5] = 0.0
    return core_protect_mask, nonrigid_mask, chin_y, face_h, True


class Safe25DPostProcessor:
    """零脸部畸变安全 2.5D 后处理器（203 点精确人脸硬保护 + 纯刚体微呼吸缩放）。

    设计红线：
    - 彻底废弃帧差能量 `face_mask`、亮度伪闪光 `sparkle` 与局部 `unsharp` 锐化；
    - 提供 `landmarks_ori` 时：仅在 `nonrigid_mask > 0` 处施加低频发梢微摆与
      下巴以下胸肩呼吸，`core_protect_mask > 0.5` 内非刚体位移严格为 `0.0`；
    - 未提供 `landmarks_ori` 时：绝不猜测人脸掩码，仅施加绕 `(0.5*W, 0.85*H)` 的
      全图纯刚体 `±0.35%` 等比微呼吸缩放。
    """

    def __init__(
        self,
        *,
        width: int,
        height: int,
        landmarks_ori: Any | None = None,
        np_mod: Any | None = None,
        cv2_mod: Any | None = None,
        strength: float = 1.0,
    ) -> None:
        if np_mod is None:
            import numpy as np_mod  # type: ignore[import-not-found,no-redef]
        if cv2_mod is None:
            import cv2 as cv2_mod  # type: ignore[import-not-found,no-redef]

        self._np = np_mod
        self._cv2 = cv2_mod
        self._w = int(width)
        self._h = int(height)
        self._strength = max(0.0, min(1.5, float(strength)))

        (
            core_protect_mask,
            nonrigid_mask,
            chin_y,
            face_h,
            has_landmarks,
        ) = build_face_protection_masks(
            self._w,
            self._h,
            landmarks_ori,
            np_mod=np_mod,
            cv2_mod=cv2_mod,
        )
        self.core_protect_mask = core_protect_mask
        self.nonrigid_mask = nonrigid_mask
        self.chin_y = chin_y
        self.face_h = face_h
        self.has_landmarks = has_landmarks

        ys, xs = np_mod.mgrid[0:self._h, 0:self._w].astype(np_mod.float32)
        self._base_x = xs
        self._base_y = ys
        yn = ys / max(float(self._h - 1), 1.0)
        self._yn = yn

        # 纯刚体呼吸锚点 (0.5*W, 0.85*H)
        self._anchor_x = float(self._w) * 0.5
        self._anchor_y = float(self._h) * 0.85

        if has_landmarks:
            # 胸肩呼吸仅在 y > chin_y + 0.14 * face_h 处平滑启动
            chest_start = chin_y + 0.14 * face_h
            chest_ramp = np_mod.clip(
                (ys - np_mod.float32(chest_start)) / np_mod.float32(max(0.22 * self._h, 1.0)),
                0.0,
                1.0,
            ).astype(np_mod.float32)
            chest_ramp = chest_ramp * chest_ramp * (
                np_mod.float32(3.0) - np_mod.float32(2.0) * chest_ramp
            )
            self._chest_weight = (chest_ramp * nonrigid_mask).astype(np_mod.float32)
            self._chest_weight[core_protect_mask > 0.5] = 0.0
            self._hair_weight = nonrigid_mask.astype(np_mod.float32)
        else:
            self._chest_weight = np_mod.zeros((self._h, self._w), dtype=np_mod.float32)
            self._hair_weight = np_mod.zeros((self._h, self._w), dtype=np_mod.float32)

        self._wave_y = (yn * math.pi * 1.4).astype(np_mod.float32)
        self._map_x = np_mod.empty((self._h, self._w), dtype=np_mod.float32)
        self._map_y = np_mod.empty((self._h, self._w), dtype=np_mod.float32)

    def compute_nonrigid_displacement(self, phase: float) -> tuple[Any, Any]:
        """计算单帧非刚体位移 `(dx, dy)`；`core_protect_mask > 0.5` 内严格为零。"""
        np_mod = self._np
        if not self.has_landmarks:
            zero = np_mod.zeros((self._h, self._w), dtype=np_mod.float32)
            return zero, zero.copy()

        s = self._strength
        breath_val = math.sin(phase)

        # 胸肩呼吸：±0.0041 * H（上限 2.5 px）
        chest_amp_y = min(2.5, float(self._h) * 0.0041) * s
        chest_dy = np_mod.float32(chest_amp_y * breath_val) * self._chest_weight

        # 外围发梢低频单波微摆：±0.0023 * W（上限 2.2 px）横向 + 0.3x 纵向
        hair_amp_x = min(2.2, float(self._w) * 0.0023) * s
        hair_amp_y = hair_amp_x * 0.3
        lag_phase = phase - 0.55
        hair_wave = np_mod.sin(self._wave_y + np_mod.float32(lag_phase))
        hair_dx = (np_mod.float32(hair_amp_x) * hair_wave * self._hair_weight).astype(
            np_mod.float32
        )
        hair_dy = (
            np_mod.float32(hair_amp_y * math.cos(lag_phase)) * self._hair_weight
        ).astype(np_mod.float32)

        dx = hair_dx
        dy = (chest_dy + hair_dy).astype(np_mod.float32)
        # 硬不变量双保险
        dx[self.core_protect_mask > 0.5] = 0.0
        dy[self.core_protect_mask > 0.5] = 0.0
        return dx, dy

    def process_frame(self, frame_bgr: Any, phase: float) -> Any:
        np_mod = self._np
        cv2_mod = self._cv2
        s = self._strength

        # 1. 全图纯刚体等比微呼吸缩放（±0.35%），锚点 (0.5*W, 0.85*H)
        scale = 1.0 + 0.0035 * s * math.sin(phase)
        inv_scale = np_mod.float32(1.0 / max(scale, 0.90))
        ax = np_mod.float32(self._anchor_x)
        ay = np_mod.float32(self._anchor_y)
        np_mod.subtract(self._base_x, ax, out=self._map_x)
        np_mod.multiply(self._map_x, inv_scale, out=self._map_x)
        np_mod.add(self._map_x, ax, out=self._map_x)
        np_mod.subtract(self._base_y, ay, out=self._map_y)
        np_mod.multiply(self._map_y, inv_scale, out=self._map_y)
        np_mod.add(self._map_y, ay, out=self._map_y)

        # 2. 仅在脸部硬保护区外叠加胸肩呼吸与发梢微摆
        if self.has_landmarks:
            nonrigid_dx, nonrigid_dy = self.compute_nonrigid_displacement(phase)
            np_mod.add(self._map_x, nonrigid_dx, out=self._map_x)
            np_mod.add(self._map_y, nonrigid_dy, out=self._map_y)

        return cv2_mod.remap(
            frame_bgr,
            self._map_x,
            self._map_y,
            interpolation=cv2_mod.INTER_LINEAR,
            borderMode=cv2_mod.BORDER_REFLECT_101,
        )


def _build_h264_ffmpeg_cmd(
    ffmpeg_bin: str,
    *,
    width: int,
    height: int,
    fps: float,
    output_path: Path,
) -> list[str]:
    """构建安全偶数维度 H.264 `yuv420p` ffmpeg 流式编码命令。"""
    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        f"{fps:.3f}",
        "-i",
        "-",
    ]
    if width % 2 != 0 or height % 2 != 0:
        cmd.extend(["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"])
    cmd.extend(
        [
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            "-preset",
            "veryfast",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
    )
    return cmd


def _apply_hybrid_25d_postprocess_sync(
    input_mp4: Path,
    output_mp4: Path,
    *,
    motion: str,
    landmarks_ori: Any | None,
    strength: float,
    ffmpeg_bin: str,
) -> Path:
    import subprocess as _subprocess

    import cv2  # type: ignore[import-not-found]
    import numpy as np  # type: ignore[import-not-found]

    del motion
    cap = cv2.VideoCapture(str(input_mp4))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open input MP4: {input_mp4}")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        if not math.isfinite(fps) or fps <= 1.0:
            fps = 25.0
        total_frames_hint = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        ret0, first_frame = cap.read()
        if not ret0 or first_frame is None:
            raise RuntimeError("Input MP4 contains zero readable frames.")
        if height <= 0 or width <= 0:
            height, width = first_frame.shape[:2]

        # 使用真实总帧数保证严格闭环（废弃旧版 max(..., 75.0) 硬下限）
        if total_frames_hint > 0:
            actual_total_frames = total_frames_hint
        else:
            counted = 1
            while True:
                ok, _frm = cap.read()
                if not ok:
                    break
                counted += 1
            actual_total_frames = counted

        processor = Safe25DPostProcessor(
            width=width,
            height=height,
            landmarks_ori=landmarks_ori,
            np_mod=np,
            cv2_mod=cv2,
            strength=strength,
        )

        # 复位到第 0 帧并启动偶数维度安全的 ffmpeg 流式编码管线
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0.0)
        output_mp4.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = output_mp4.with_suffix(".safe25d.tmp.mp4")
        frame_denom = float(max(actual_total_frames, 1))

        ffmpeg_cmd = _build_h264_ffmpeg_cmd(
            ffmpeg_bin,
            width=width,
            height=height,
            fps=fps,
            output_path=tmp_out,
        )
        proc = _subprocess.Popen(
            ffmpeg_cmd,
            stdin=_subprocess.PIPE,
            stdout=_subprocess.PIPE,
            stderr=_subprocess.PIPE,
        )
        written = 0
        try:
            assert proc.stdin is not None
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if frame.shape[:2] != (height, width):
                    frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)
                phase = 2.0 * math.pi * (written / frame_denom)
                processed = processor.process_frame(frame, phase)
                proc.stdin.write(processed.tobytes())
                written += 1
            proc.stdin.close()
            stderr_bytes = proc.stderr.read() if proc.stderr is not None else b""
            rc = proc.wait(timeout=45)
        except Exception:
            proc.kill()
            proc.wait(timeout=5)
            tmp_out.unlink(missing_ok=True)
            raise

        if rc != 0 or written == 0 or not tmp_out.is_file() or tmp_out.stat().st_size == 0:
            tmp_out.unlink(missing_ok=True)
            err_text = stderr_bytes.decode("utf-8", errors="replace").strip()[:240]
            raise RuntimeError(
                f"ffmpeg safe 2.5D encode failed (rc={rc}, frames={written}): {err_text}"
            )

        os.replace(tmp_out, output_mp4)
        return output_mp4
    finally:
        cap.release()


async def apply_hybrid_25d_postprocess(
    input_mp4: Path,
    output_mp4: Path,
    *,
    motion: str = "idle",
    landmarks_ori: Any | None = None,
    enable_face_clarity: bool = False,
    strength: float = 1.0,
) -> Path:
    """安全 2.5D 后处理管线（未安装 `ffmpeg` 或异常时安全回退 `input_mp4`）。

    注：`enable_face_clarity` 参数仅作签名兼容保留，v3 已彻底废弃局部 unsharp 锐化。
    """
    del enable_face_clarity
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        logger.warning(
            "ffmpeg not found; skipping Safe 2.5D postprocess and returning raw GPU MP4."
        )
        return input_mp4

    try:
        return await asyncio.to_thread(
            _apply_hybrid_25d_postprocess_sync,
            Path(input_mp4),
            Path(output_mp4),
            motion=motion,
            landmarks_ori=landmarks_ori,
            strength=strength,
            ffmpeg_bin=ffmpeg_bin,
        )
    except Exception as exc:
        logger.warning(
            "Safe 2.5D postprocess failed (%s); falling back to raw GPU MP4.",
            str(exc)[:240],
        )
        return input_mp4


# ---------------------------------------------------------------------------
# 推理引擎契约、CLI 适配器与常驻 VRAM 引擎（P3）
# ---------------------------------------------------------------------------
class LivePortraitEngineProtocol(Protocol):
    """可注入 LivePortrait 推理引擎契约（便于离线 Mock 测试与多后端扩展）。"""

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
        """执行推理并将成品写入 `output_path`。"""
        ...


class LivePortraitCliEngine:
    """调用 LivePortrait 官方 CLI 的动漫模式推理适配器。

    说明：
    - 从 `LIVEPORTRAIT_DIR` 或 `<drive_root>/models/liveportrait` 查找 `inference.py`。
    - 启用 `--flag_do_crop` 适配动漫角色头肩/全身图。
    - 若目标格式为 `gif`，自动调用 `ffmpeg` 执行两阶段调色板无限循环 GIF 转换。
    """

    def __init__(
        self,
        drive_root: Path | str,
        *,
        liveportrait_dir: Path | str | None = None,
        subprocess_timeout_sec: float = 85.0,
        enable_hybrid_postprocess: bool = True,
    ) -> None:
        self.drive_root = Path(drive_root)
        env_dir = os.environ.get("LIVEPORTRAIT_DIR", "").strip()
        if liveportrait_dir is not None:
            self.liveportrait_dir: Path | None = Path(liveportrait_dir)
        elif env_dir:
            self.liveportrait_dir = Path(env_dir)
        else:
            self.liveportrait_dir = None
        self.subprocess_timeout_sec = float(subprocess_timeout_sec)
        self.enable_hybrid_postprocess = bool(enable_hybrid_postprocess)

    def _find_inference_script(self) -> Path:
        candidates: list[Path] = []
        if self.liveportrait_dir is not None:
            candidates.append(self.liveportrait_dir / "inference.py")
        candidates.append(self.drive_root / "models" / "liveportrait" / "inference.py")
        candidates.append(
            self.drive_root / "models" / "liveportrait" / "LivePortrait" / "inference.py"
        )
        for script in candidates:
            if script.is_file():
                return script
        raise InferenceFailedError(
            "LivePortrait inference.py not found. Set LIVEPORTRAIT_DIR or cache repository under "
            f"{self.drive_root / 'models' / 'liveportrait'}."
        )

    @staticmethod
    def _is_cuda_available() -> bool:
        try:
            import torch  # type: ignore[import-not-found]

            return bool(torch.cuda.is_available())
        except Exception:
            return False

    def _build_inference_cmd(
        self,
        *,
        script_path: Path,
        input_path: Path,
        driving_template: Path,
        work_dir: Path,
        motion: str,
    ) -> tuple[list[str], str, float]:
        """构建二次元友好且按动作定制的 v3 LivePortrait CLI 降级命令。"""
        animation_region, driving_multiplier = _motion_region_for_template(
            motion, driving_template
        )
        crop_scale = _motion_crop_scale(motion)
        det_thresh = _motion_det_thresh(motion)
        cmd = [
            sys.executable,
            str(script_path),
            "-s",
            str(input_path),
            "-d",
            str(driving_template),
            "-o",
            str(work_dir),
            "--flag_do_crop",
            "--flag_stitching",
            "--flag_pasteback",
            "--flag_relative_motion",
            "--no_flag_normalize_lip",
            "--driving_option",
            "expression-friendly",
            "--det_thresh",
            str(det_thresh),
            "--scale",
            str(crop_scale),
            "--animation_region",
            animation_region,
            "--driving_multiplier",
            str(driving_multiplier),
        ]
        if not self._is_cuda_available():
            cmd.append("--flag_force_cpu")
        return cmd, animation_region, driving_multiplier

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
        if driving_template is not None and driving_template.is_file():
            resolved_template = driving_template
        else:
            try:
                resolved_template = resolve_driving_template(self.drive_root, motion)
            except InferenceFailedError:
                templates_dir = self.drive_root / "driving_templates"
                logger.info(
                    "Driving templates missing in %s; auto-generating anime .pkl templates.",
                    templates_dir,
                )
                await asyncio.to_thread(generate_anime_motion_templates, templates_dir)
                resolved_template = resolve_driving_template(self.drive_root, motion)

        script_path = self._find_inference_script()
        work_dir = output_path.parent / "lp_out"
        await asyncio.to_thread(work_dir.mkdir, parents=True, exist_ok=True)

        cmd, animation_region, driving_multiplier = self._build_inference_cmd(
            script_path=script_path,
            input_path=input_path,
            driving_template=resolved_template,
            work_dir=work_dir,
            motion=motion,
        )
        logger.info(
            "Running LivePortrait: motion=%s template=%s animation_region=%s multiplier=%.2f",
            motion,
            resolved_template.name,
            animation_region,
            driving_multiplier,
        )

        stdout_text, stderr_text, returncode = await self._run_subprocess(
            cmd, cwd=script_path.parent
        )
        if returncode != 0:
            raise classify_inference_error(f"{stdout_text}\n{stderr_text}")

        mp4_candidates = sorted(
            (p for p in work_dir.rglob("*.mp4") if "_concat" not in p.name.lower()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if not mp4_candidates:
            combined = f"{stdout_text}\n{stderr_text}".strip()
            if combined:
                raise classify_inference_error(combined)
            raise InferenceFailedError("LivePortrait completed without producing an MP4 output.")

        rendered_mp4 = mp4_candidates[0]
        await asyncio.to_thread(output_path.parent.mkdir, parents=True, exist_ok=True)
        if self.enable_hybrid_postprocess:
            hybrid_mp4 = output_path.parent / "hybrid_out.mp4"
            rendered_mp4 = await apply_hybrid_25d_postprocess(
                rendered_mp4,
                hybrid_mp4,
                motion=motion,
            )

        fmt = output_format.strip().lower()
        if fmt == "mp4":
            await asyncio.to_thread(shutil.move, str(rendered_mp4), str(output_path))
        elif fmt == "gif":
            await self._convert_mp4_to_gif(
                rendered_mp4, output_path, max_image_side=max_image_side
            )
        else:
            raise InferenceFailedError(f"Unsupported output format: {output_format!r}.")

        if not output_path.is_file() or output_path.stat().st_size == 0:
            raise InferenceFailedError("Rendered output file is missing or empty.")
        return output_path

    async def _convert_mp4_to_gif(
        self,
        mp4_path: Path,
        gif_path: Path,
        *,
        max_image_side: int,
    ) -> None:
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is None:
            raise InferenceFailedError("ffmpeg binary not found; cannot encode GIF output.")

        palette_path = gif_path.parent / "palette.png"
        safe_side = max(64, int(max_image_side))
        scale_filter = (
            f"scale='min(iw,{safe_side})':'min(ih,{safe_side})'"
            ":force_original_aspect_ratio=decrease:flags=lanczos"
        )

        pass1 = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(mp4_path),
            "-vf",
            f"{scale_filter},palettegen=stats_mode=diff",
            str(palette_path),
        ]
        out1, err1, rc1 = await self._run_subprocess(pass1)
        if rc1 != 0 or not palette_path.is_file():
            raise InferenceFailedError(
                f"ffmpeg palettegen failed (rc={rc1}): {(err1 or out1)[:240]}"
            )

        pass2 = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(mp4_path),
            "-i",
            str(palette_path),
            "-lavfi",
            f"{scale_filter} [x]; [x][1:v] paletteuse=dither=bayer:bayer_scale=3",
            "-loop",
            "0",
            str(gif_path),
        ]
        out2, err2, rc2 = await self._run_subprocess(pass2)
        if rc2 != 0:
            raise InferenceFailedError(
                f"ffmpeg paletteuse failed (rc={rc2}): {(err2 or out2)[:240]}"
            )

    async def _run_subprocess(
        self,
        cmd: Sequence[str],
        *,
        cwd: Path | None = None,
    ) -> tuple[str, str, int]:
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=str(cwd) if cwd is not None else None,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except OSError as exc:
            raise InferenceFailedError(f"Failed to start subprocess {cmd[0]!r}: {exc}") from exc

        try:
            stdout_bytes, stderr_bytes = await asyncio.wait_for(
                proc.communicate(),
                timeout=self.subprocess_timeout_sec,
            )
        except TimeoutError as exc:
            proc.kill()
            await proc.communicate()
            raise InferenceFailedError(
                f"Subprocess timed out after {self.subprocess_timeout_sec:.1f}s."
            ) from exc

        stdout_text = stdout_bytes.decode("utf-8", errors="replace")
        stderr_text = stderr_bytes.decode("utf-8", errors="replace")
        return stdout_text, stderr_text, int(proc.returncode or 0)


class LivePortraitResidentEngine:
    """常驻 GPU 显存的 v3 LivePortrait 直驱推理引擎（`LivePortraitWrapper` + `Cropper`）。

    核心特性：
    - 显式管理常驻生命周期：`load()` / `is_loaded` / `unload()`（释放显存并执行
      `gc.collect()` + `torch.cuda.empty_cache()` + `torch.cuda.ipc_collect()`）；
    - 分级人脸检测阈值：优先 `det_thresh=0.35`，未检出再降一次到 `0.25`（绝不压至 `0.1`）；
    - 显式合成 T4 视觉验收通过的 5 套 v3b 动作曲线（75 帧 25fps 3.0s 完美闭环），
      使用官方转置欧拉角 `R_new = R_delta @ R_s`；
    - 直接读取原图坐标系 203 点关键点传给 `Safe25DPostProcessor`（绝不再乘 `M_c2o`！）；
    - 输出 H.264 `yuv420p` MP4（`crf 18`, `-movflags +faststart`，奇数宽高自动偶数 padding）。
    """

    DET_THRESH_TIERS: tuple[float, ...] = (0.35, 0.25)
    DEFAULT_CROP_SCALE: float = 2.3
    DEFAULT_N_FRAMES: int = 75
    DEFAULT_FPS: int = 25

    def __init__(
        self,
        drive_root: Path | str,
        *,
        liveportrait_dir: Path | str | None = None,
        enable_hybrid_postprocess: bool = True,
        fallback_cli_engine: LivePortraitCliEngine | None = None,
        engine_factory: Callable[[Path], Any] | None = None,
    ) -> None:
        self.drive_root = Path(drive_root)
        env_dir = os.environ.get("LIVEPORTRAIT_DIR", "").strip()
        if liveportrait_dir is not None:
            self.liveportrait_dir: Path | None = Path(liveportrait_dir)
        elif env_dir:
            self.liveportrait_dir = Path(env_dir)
        else:
            self.liveportrait_dir = None
        self.enable_hybrid_postprocess = bool(enable_hybrid_postprocess)
        self._fallback_cli = fallback_cli_engine or LivePortraitCliEngine(
            self.drive_root,
            liveportrait_dir=self.liveportrait_dir,
            enable_hybrid_postprocess=self.enable_hybrid_postprocess,
        )
        self._engine_factory = engine_factory
        self._bundle: Any = None
        self._lock = asyncio.Lock()

    @property
    def is_loaded(self) -> bool:
        """常驻 `LivePortraitWrapper` + `Cropper` 是否已加载到显存/内存。"""
        return self._bundle is not None

    def _resolve_lp_dir(self) -> Path:
        candidates: list[Path] = []
        if self.liveportrait_dir is not None:
            candidates.append(self.liveportrait_dir)
        candidates.append(self.drive_root / "models" / "liveportrait" / "LivePortrait")
        candidates.append(self.drive_root / "models" / "liveportrait")
        for lp_dir in candidates:
            if (lp_dir / "inference.py").is_file():
                return lp_dir
        raise InferenceFailedError(
            "LivePortrait directory not found. Set LIVEPORTRAIT_DIR or cache repository under "
            f"{self.drive_root / 'models' / 'liveportrait'}."
        )

    def _default_engine_factory(self, lp_dir: Path) -> Any:
        lp_str = str(lp_dir)
        if lp_str not in sys.path:
            sys.path.insert(0, lp_str)

        import cv2  # type: ignore[import-not-found]
        import numpy as np  # type: ignore[import-not-found]
        import torch  # type: ignore[import-not-found]
        from src.config.crop_config import CropConfig  # type: ignore[import-not-found]
        from src.config.inference_config import InferenceConfig  # type: ignore[import-not-found]
        from src.live_portrait_wrapper import LivePortraitWrapper  # type: ignore[import-not-found]
        from src.utils.camera import get_rotation_matrix  # type: ignore[import-not-found]
        from src.utils.crop import (  # type: ignore[import-not-found]
            paste_back,
            prepare_paste_back,
        )
        from src.utils.cropper import Cropper  # type: ignore[import-not-found]

        # 默认构造后逐项安全赋值，规避不同 LivePortrait 版本构造函数关键字差异引发 TypeError
        inf_cfg = InferenceConfig()
        for attr, value in (
            ("flag_do_crop", True),
            ("flag_do_rot", True),
            ("flag_stitching", True),
            ("flag_pasteback", True),
            ("flag_normalize_lip", False),
            ("flag_eye_retargeting", False),
            ("flag_lip_retargeting", False),
            ("flag_use_half_precision", True),
        ):
            if hasattr(inf_cfg, attr):
                setattr(inf_cfg, attr, value)
        # 确保 mask_crop 已从资源文件载入（避免 prepare_paste_back 收到 None）
        if getattr(inf_cfg, "mask_crop", None) is None:
            mask_path = getattr(inf_cfg, "mask_crop_path", None)
            if mask_path and Path(str(mask_path)).is_file():
                inf_cfg.mask_crop = cv2.imread(str(mask_path), cv2.IMREAD_COLOR)

        crop_cfg = CropConfig()
        for attr, value in (
            ("scale", self.DEFAULT_CROP_SCALE),
            ("det_thresh", self.DET_THRESH_TIERS[0]),
            ("flag_do_rot", True),
        ):
            if hasattr(crop_cfg, attr):
                setattr(crop_cfg, attr, value)

        wrapper = LivePortraitWrapper(inference_cfg=inf_cfg)
        cropper = Cropper(crop_cfg=crop_cfg)
        return SimpleNamespace(
            wrapper=wrapper,
            cropper=cropper,
            inf_cfg=inf_cfg,
            crop_cfg=crop_cfg,
            get_rotation_matrix=get_rotation_matrix,
            prepare_paste_back=prepare_paste_back,
            paste_back=paste_back,
            np_mod=np,
            cv2_mod=cv2,
            torch_mod=torch,
        )

    def load(self) -> Any:
        """同步加载并缓存 `LivePortraitWrapper` + `Cropper` 实例。"""
        if self._bundle is not None:
            return self._bundle
        lp_dir = self._resolve_lp_dir()
        factory = self._engine_factory or self._default_engine_factory
        load_t0 = time.monotonic()
        self._bundle = factory(lp_dir)
        load_ms = int((time.monotonic() - load_t0) * 1000)
        logger.info(
            "Loaded resident v3 LivePortrait wrapper+cropper from %s in %dms.",
            lp_dir,
            load_ms,
        )
        return self._bundle

    def unload(self) -> None:
        """主动释放常驻显存中的全部模型引用与 CUDA 缓存。"""
        bundle = self._bundle
        self._bundle = None
        if bundle is not None:
            for attr in ("wrapper", "cropper", "prepare_paste_back", "paste_back"):
                if hasattr(bundle, attr):
                    try:
                        setattr(bundle, attr, None)
                    except Exception:
                        try:
                            delattr(bundle, attr)
                        except Exception:
                            pass
            del bundle
        gc.collect()
        default_cuda_cleanup()

    @staticmethod
    def _set_crop_det_thresh(cropper: Any, crop_cfg: Any, thresh: float, scale: float) -> None:
        targets = [
            crop_cfg,
            getattr(cropper, "crop_cfg", None),
        ]
        for cfg in targets:
            if cfg is None:
                continue
            if hasattr(cfg, "det_thresh"):
                cfg.det_thresh = float(thresh)
            if hasattr(cfg, "scale"):
                cfg.scale = float(scale)
            if hasattr(cfg, "flag_do_rot"):
                cfg.flag_do_rot = True
        face_wrapper = getattr(cropper, "face_analysis_wrapper", None)
        det_model = getattr(face_wrapper, "det_model", None) if face_wrapper is not None else None
        if det_model is not None and hasattr(det_model, "det_thresh"):
            det_model.det_thresh = float(thresh)

    def _crop_with_staged_thresh(
        self,
        cropper: Any,
        crop_cfg: Any,
        img_rgb: Any,
    ) -> tuple[dict[str, Any], float]:
        """分级阈值人脸检测：`0.35 -> 0.25`（绝不再压到极易误检的 `0.1`）。"""
        last_err: Exception | None = None
        for thresh in self.DET_THRESH_TIERS:
            self._set_crop_det_thresh(cropper, crop_cfg, thresh, self.DEFAULT_CROP_SCALE)
            try:
                info = cropper.crop_source_image(img_rgb, crop_cfg)
            except TypeError:
                info = cropper.crop_source_image(img_rgb)
            except Exception as exc:
                last_err = exc
                continue
            if isinstance(info, dict) and info.get("img_crop_256x256") is not None:
                return info, thresh
        if last_err is not None:
            classified = classify_inference_error(str(last_err))
            if isinstance(classified, GpuOomError):
                raise classified from last_err
            raise NoFaceDetectedError(
                f"No face detected with det_thresh tiers {self.DET_THRESH_TIERS}: {last_err}"
            ) from last_err
        raise NoFaceDetectedError(
            f"No face detected with det_thresh tiers {self.DET_THRESH_TIERS}."
        )

    @staticmethod
    def _extract_landmarks_ori(crop_info: Mapping[str, Any]) -> Any | None:
        """提取原图坐标系 203 点关键点（绝不再乘 `M_c2o`！）。"""
        if crop_info.get("lmk_ori") is not None:
            return crop_info["lmk_ori"]
        return crop_info.get("lmk_crop")

    @staticmethod
    def _to_numpy_21x3(val: Any, np_mod: Any) -> Any:
        if hasattr(val, "detach"):
            arr = val.detach().cpu().float().numpy()
        else:
            arr = np_mod.asarray(val, dtype=np_mod.float32)
        if arr.ndim == 2 and arr.shape[1] >= 63:
            arr = arr[:, :63].reshape(arr.shape[0], 21, 3)
        return arr.reshape(1, 21, 3).astype(np_mod.float32)

    @staticmethod
    def _compute_eye_delta_np(
        wrapper: Any,
        x_s: Any,
        landmarks_ori: Any | None,
        eye_target: float,
        np_mod: Any,
        torch_mod: Any | None,
    ) -> Any:
        """调用 `wrapper.retarget_eye` 计算单次目标开合度的基础 `(1, 21, 3)` 眼部增量。"""
        if landmarks_ori is None or not hasattr(wrapper, "retarget_eye"):
            return np_mod.zeros((1, 21, 3), dtype=np_mod.float32)
        c_d_eyes = [[float(eye_target)]]
        if hasattr(wrapper, "calc_combined_eye_ratio"):
            combined = wrapper.calc_combined_eye_ratio(c_d_eyes, landmarks_ori)
        else:
            raw_ratio = np_mod.array([[0.35, 0.35, float(eye_target)]], dtype=np_mod.float32)
            combined = (
                torch_mod.from_numpy(raw_ratio)
                if torch_mod is not None and hasattr(torch_mod, "from_numpy")
                else raw_ratio
            )
        delta_raw = wrapper.retarget_eye(x_s, combined)
        return LivePortraitResidentEngine._to_numpy_21x3(delta_raw, np_mod)

    @staticmethod
    def _resolve_source_rotation(
        x_s_info: Mapping[str, Any],
        get_rotation_matrix_fn: Callable[[Any, Any, Any], Any] | None,
        np_mod: Any,
        torch_mod: Any | None,
    ) -> Any:
        """从 `x_s_info` 解析源图旋转矩阵 `R_s`（优先使用 `pitch/yaw/roll`，兼容显式 `R`）。"""
        if "R" in x_s_info and x_s_info["R"] is not None:
            return x_s_info["R"]

        pitch = x_s_info["pitch"]
        yaw = x_s_info["yaw"]
        roll = x_s_info["roll"]

        if (
            get_rotation_matrix_fn is not None
            and torch_mod is not None
            and hasattr(pitch, "device")
        ):
            return get_rotation_matrix_fn(pitch, yaw, roll)

        def _to_float(val: Any) -> float:
            if hasattr(val, "detach"):
                return float(val.detach().cpu().reshape(-1)[0].item())
            return float(np_mod.asarray(val).reshape(-1)[0])

        R_np = _euler_deg_to_rot(
            _to_float(pitch),
            _to_float(yaw),
            _to_float(roll),
            np_mod=np_mod,
        ).reshape(1, 3, 3)
        if torch_mod is not None and hasattr(pitch, "device") and hasattr(torch_mod, "from_numpy"):
            return torch_mod.from_numpy(R_np).to(device=pitch.device, dtype=pitch.dtype)
        return R_np

    @staticmethod
    def _compose_v3_split_deltas(
        motion: str,
        spec: Mapping[str, Any],
        eye_delta_base: Any,
        np_mod: Any,
    ) -> tuple[Any, Any]:
        """分别返回 `(canonical_exp_delta, x_space_eye_delta)`（shape 均为 `(1, 21, 3)`）。

        - `canonical_exp_delta` 位于规范空间，加在 `exp_s` 上（参与 `s_s` 缩放）；
        - `x_space_eye_delta` 位于 `x_s` 空间（来自 `retarget_eye`），**不乘 `s_s`**，
          直接加在 `x_d_i_new` 上，确保近/远景眨眼深度恒定；
        - 两条路径均严格清零全部被禁止的唇部关键点（`smile` 清零 `eye_delta` 全部唇部索引
          以及 `canonical_exp_delta` 的 `kp[17]`/`kp[19]`；非 `smile` 清零全部唇部索引）。
        """
        clean_motion = str(motion).strip().lower()
        canonical_exp_delta = np_mod.zeros((1, 21, 3), dtype=np_mod.float32)
        x_space_eye_delta = np_mod.zeros((1, 21, 3), dtype=np_mod.float32)

        w_eye = float(spec["eye_weight"]) * float(spec["eye_scale"])
        if w_eye > 0.0:
            if spec.get("wink_isolated"):
                masked_eye = np_mod.zeros((1, 21, 3), dtype=np_mod.float32)
                for idx in ANIME_WINK_EYE_KP_INDICES:
                    masked_eye[0, idx, :] = eye_delta_base[0, idx, :]
                x_space_eye_delta += w_eye * masked_eye
            else:
                x_space_eye_delta += w_eye * eye_delta_base

        # 无论是否 smile，均严禁 retarget_eye 残留微扰任何唇部关键点
        for lip_idx in ANIME_LIP_KP_INDICES:
            x_space_eye_delta[0, lip_idx, :] = 0.0

        if clean_motion == "smile":
            canonical_exp_delta += _build_v3_smile_exp_delta(np_mod, float(spec["smile_weight"]))
            canonical_exp_delta[0, 17, :] = 0.0
            canonical_exp_delta[0, 19, :] = 0.0
        else:
            for lip_idx in ANIME_LIP_KP_INDICES:
                canonical_exp_delta[0, lip_idx, :] = 0.0

        return canonical_exp_delta, x_space_eye_delta

    @staticmethod
    def _compose_v3_frame_delta(
        motion: str,
        spec: Mapping[str, Any],
        eye_delta_base: Any,
        np_mod: Any,
    ) -> Any:
        """合成单帧 `(1, 21, 3)` 总增量（保留兼容；推理循环用 `_compose_v3_split_deltas`）。"""
        canon_d, eye_d = LivePortraitResidentEngine._compose_v3_split_deltas(
            motion, spec, eye_delta_base, np_mod
        )
        return canon_d + eye_d

    def _render_direct_sync(
        self,
        bundle: Any,
        *,
        input_path: Path,
        mp4_output_path: Path,
        motion: str,
        max_image_side: int = 720,
    ) -> Path:
        import subprocess as _subprocess

        wrapper = bundle.wrapper
        cropper = bundle.cropper
        inf_cfg = getattr(bundle, "inf_cfg", None)
        crop_cfg = getattr(bundle, "crop_cfg", None) or getattr(cropper, "crop_cfg", None)
        get_rot_fn = getattr(bundle, "get_rotation_matrix", None)
        np_mod = getattr(bundle, "np_mod", None)
        cv2_mod = getattr(bundle, "cv2_mod", None)
        torch_mod = getattr(bundle, "torch_mod", None)
        if np_mod is None:
            import numpy as np_mod  # type: ignore[import-not-found,no-redef]
        if cv2_mod is None:
            import cv2 as cv2_mod  # type: ignore[import-not-found,no-redef]

        img_bgr = cv2_mod.imread(str(input_path), cv2_mod.IMREAD_COLOR)
        if img_bgr is None:
            raise InferenceFailedError(f"Failed to read input image: {input_path}")

        # 超大图预缩放：最长边超过 max_image_side 时等比 INTER_AREA 下采样
        orig_h, orig_w = img_bgr.shape[:2]
        safe_max_side = max(64, int(max_image_side))
        if max(orig_w, orig_h) > safe_max_side:
            resize_scale = safe_max_side / float(max(orig_w, orig_h))
            new_w = max(2, int(round(orig_w * resize_scale)))
            new_h = max(2, int(round(orig_h * resize_scale)))
            img_bgr = cv2_mod.resize(img_bgr, (new_w, new_h), interpolation=cv2_mod.INTER_AREA)
            orig_h, orig_w = img_bgr.shape[:2]

        img_rgb = cv2_mod.cvtColor(img_bgr, cv2_mod.COLOR_BGR2RGB)

        crop_info, used_thresh = self._crop_with_staged_thresh(cropper, crop_cfg, img_rgb)
        landmarks_ori = self._extract_landmarks_ori(crop_info)
        logger.info(
            "Direct v3 crop succeeded: motion=%s size=%dx%d det_thresh=%.2f scale=%.2f has_lmk=%s",
            motion,
            orig_w,
            orig_h,
            used_thresh,
            self.DEFAULT_CROP_SCALE,
            landmarks_ori is not None,
        )

        # 显式强制 pipeline 关键安全开关（不让隐式 retargeting 覆盖 R_new）
        if inf_cfg is not None:
            for attr, value in (
                ("flag_do_rot", True),
                ("flag_stitching", True),
                ("flag_pasteback", True),
                ("flag_normalize_lip", False),
                ("flag_eye_retargeting", False),
                ("flag_lip_retargeting", False),
            ):
                if hasattr(inf_cfg, attr):
                    setattr(inf_cfg, attr, value)

        clean_motion = str(motion).strip().lower()
        target_eye_ratio = 0.22 if clean_motion == "smile" else 0.06
        img_crop_256 = crop_info["img_crop_256x256"]

        def _no_grad() -> Any:
            if torch_mod is not None and hasattr(torch_mod, "no_grad"):
                return torch_mod.no_grad()
            return contextlib.nullcontext()

        with _no_grad():
            I_s = wrapper.prepare_source(img_crop_256)
            x_s_info = wrapper.get_kp_info(I_s)
            f_s = wrapper.extract_feature_3d(I_s)
            x_s = wrapper.transform_keypoint(x_s_info)

            x_c_s = x_s_info["kp"]
            R_s = self._resolve_source_rotation(x_s_info, get_rot_fn, np_mod, torch_mod)
            exp_s = x_s_info["exp"]
            s_s = x_s_info["scale"]
            t_s = x_s_info["t"]

            # 预计算对应动作的眼部 retarget 增量基向量（位于 x_s 空间，只算一次）
            eye_delta_base = self._compute_eye_delta_np(
                wrapper, x_s, landmarks_ori, target_eye_ratio, np_mod, torch_mod
            )

        # 对齐 LivePortrait 真实张量形状：scale (1, 1) -> (1, 1, 1)；t (1, 3) -> 仅加 x,y
        s_s_3d = s_s[..., None] if len(s_s.shape) == 2 else s_s
        t_s_xy = t_s[:, None, 0:2] if len(t_s.shape) == 2 else t_s[:, :, 0:2]

        mask_crop = getattr(inf_cfg, "mask_crop", None) if inf_cfg is not None else None
        M_c2o = crop_info.get("M_c2o")
        prepare_pb = getattr(bundle, "prepare_paste_back", None)
        paste_pb = getattr(bundle, "paste_back", None)
        mask_ori_float = None
        if prepare_pb is not None and paste_pb is not None and M_c2o is not None:
            mask_ori_float = prepare_pb(mask_crop, M_c2o, dsize=(orig_w, orig_h))

        # 安全 2.5D 后处理器直接消费原图坐标系 203 点关键点（绝不乘 M_c2o）
        safe_post = (
            Safe25DPostProcessor(
                width=orig_w,
                height=orig_h,
                landmarks_ori=landmarks_ori,
                np_mod=np_mod,
                cv2_mod=cv2_mod,
                strength=1.0,
            )
            if self.enable_hybrid_postprocess
            else None
        )

        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is None:
            raise InferenceFailedError("ffmpeg binary not found; cannot encode MP4 output.")

        mp4_output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = mp4_output_path.with_suffix(".v3.tmp.mp4")
        ffmpeg_cmd = _build_h264_ffmpeg_cmd(
            ffmpeg_bin,
            width=orig_w,
            height=orig_h,
            fps=float(self.DEFAULT_FPS),
            output_path=tmp_out,
        )

        proc = _subprocess.Popen(
            ffmpeg_cmd,
            stdin=_subprocess.PIPE,
            stdout=_subprocess.PIPE,
            stderr=_subprocess.PIPE,
        )
        n_frames = self.DEFAULT_N_FRAMES
        fps = float(self.DEFAULT_FPS)
        duration_sec = n_frames / fps

        def _as_like(arr: Any, ref: Any) -> Any:
            if (
                torch_mod is not None
                and hasattr(ref, "device")
                and hasattr(torch_mod, "from_numpy")
            ):
                return torch_mod.from_numpy(arr).to(device=ref.device, dtype=ref.dtype)
            return arr

        try:
            assert proc.stdin is not None
            with _no_grad():
                for frame_idx in range(n_frames):
                    t_sec = frame_idx / fps
                    spec = sample_v3_motion_spec(clean_motion, t_sec, duration_sec=duration_sec)
                    R_delta_np = _euler_deg_to_rot(
                        float(spec["pitch"]),
                        float(spec["yaw"]),
                        float(spec["roll"]),
                        np_mod=np_mod,
                    ).reshape(1, 3, 3)
                    R_delta = _as_like(R_delta_np, R_s)
                    # 与 LivePortrait 官方 relative_motion 一致：R_new = R_delta @ R_s
                    R_new = R_delta @ R_s

                    canon_exp_delta_np, x_eye_delta_np = self._compose_v3_split_deltas(
                        clean_motion, spec, eye_delta_base, np_mod
                    )
                    exp_new = exp_s + _as_like(canon_exp_delta_np, exp_s)
                    x_d_i_new = s_s_3d * (x_c_s @ R_new + exp_new)
                    x_d_i_new[:, :, 0:2] = x_d_i_new[:, :, 0:2] + t_s_xy
                    # retarget_eye 增量位于 x_s 空间，直接叠加（绝不再乘 s_s）
                    x_d_i_new = x_d_i_new + _as_like(x_eye_delta_np, x_d_i_new)
                    if hasattr(wrapper, "stitching"):
                        x_d_i_new = wrapper.stitching(x_s, x_d_i_new)

                    out_dct = wrapper.warp_decode(f_s, x_s, x_d_i_new)
                    frame_crop_rgb = wrapper.parse_output(out_dct["out"])[0]
                    if mask_ori_float is not None and paste_pb is not None and M_c2o is not None:
                        frame_rgb = paste_pb(frame_crop_rgb, M_c2o, img_rgb, mask_ori_float)
                    else:
                        frame_rgb = cv2_mod.resize(
                            frame_crop_rgb, (orig_w, orig_h), interpolation=cv2_mod.INTER_LINEAR
                        )
                    frame_bgr = cv2_mod.cvtColor(
                        np_mod.asarray(frame_rgb, dtype=np_mod.uint8),
                        cv2_mod.COLOR_RGB2BGR,
                    )
                    if safe_post is not None:
                        phase = 2.0 * math.pi * (frame_idx / float(n_frames))
                        frame_bgr = safe_post.process_frame(frame_bgr, phase)
                    proc.stdin.write(frame_bgr.tobytes())

            proc.stdin.close()
            stderr_bytes = proc.stderr.read() if proc.stderr is not None else b""
            rc = proc.wait(timeout=60)
        except Exception:
            proc.kill()
            proc.wait(timeout=5)
            tmp_out.unlink(missing_ok=True)
            raise

        if rc != 0 or not tmp_out.is_file() or tmp_out.stat().st_size == 0:
            tmp_out.unlink(missing_ok=True)
            err_text = stderr_bytes.decode("utf-8", errors="replace").strip()[:240]
            raise InferenceFailedError(
                f"ffmpeg v3 encode failed (rc={rc}): {err_text}"
            )

        os.replace(tmp_out, mp4_output_path)
        return mp4_output_path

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
        async with self._lock:
            if not self.is_loaded:
                try:
                    await asyncio.to_thread(self.load)
                except Exception as exc:
                    classified = classify_inference_error(str(exc))
                    if isinstance(classified, GpuOomError):
                        self.unload()
                        raise classified from exc
                    logger.warning(
                        "Resident v3 wrapper+cropper init failed (%s); falling back to CLI engine.",
                        str(exc)[:240],
                    )
                    return await self._fallback_cli.render(
                        input_path=input_path,
                        output_path=output_path,
                        motion=motion,
                        output_format=output_format,
                        max_image_side=max_image_side,
                        driving_template=driving_template,
                    )

            bundle = self._bundle
            raw_mp4 = output_path.parent / "v3_out.mp4"
            logger.info(
                "Running resident v3 direct LivePortrait: motion=%s safe_25d=%s",
                motion,
                self.enable_hybrid_postprocess,
            )
            try:
                rendered_mp4 = await asyncio.to_thread(
                    self._render_direct_sync,
                    bundle,
                    input_path=input_path,
                    mp4_output_path=raw_mp4,
                    motion=motion,
                    max_image_side=max_image_side,
                )
            except WorkerInferenceError as exc:
                if isinstance(exc, GpuOomError):
                    self.unload()
                raise
            except Exception as exc:
                classified = classify_inference_error(str(exc))
                if isinstance(classified, GpuOomError):
                    self.unload()
                    raise classified from exc
                raise classified from exc

        await asyncio.to_thread(output_path.parent.mkdir, parents=True, exist_ok=True)
        fmt = output_format.strip().lower()
        if fmt == "mp4":
            await asyncio.to_thread(shutil.move, str(rendered_mp4), str(output_path))
        elif fmt == "gif":
            await self._fallback_cli._convert_mp4_to_gif(
                rendered_mp4, output_path, max_image_side=max_image_side
            )
        else:
            raise InferenceFailedError(f"Unsupported output format: {output_format!r}.")

        if not output_path.is_file() or output_path.stat().st_size == 0:
            raise InferenceFailedError("Rendered output file is missing or empty.")
        return output_path


# ---------------------------------------------------------------------------
# 纯出站反向连接 Worker 主类
# ---------------------------------------------------------------------------
async def _maybe_await(result: Any) -> Any:
    if inspect.isawaitable(result):
        return await result
    return result


class LivePortraitWorker:
    """纯出站反向连接 LivePortrait Worker（支持依赖注入与空闲 `draining -> unassign`）。"""

    def __init__(
        self,
        config: WorkerConfig,
        *,
        engine: LivePortraitEngineProtocol | None = None,
        session: aiohttp.ClientSession | None = None,
        time_fn: Callable[[], float] | None = None,
        unassign_fn: Callable[[], Any] | None = None,
        gpu_probe_fn: Callable[[], tuple[str, int, Sequence[str]]] | None = None,
        cuda_cleanup_fn: Callable[[], Any] | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] | None = None,
        backoff_base_sec: float = 1.0,
        backoff_max_sec: float = 15.0,
    ) -> None:
        self.config = config
        if engine is not None:
            self._engine: LivePortraitEngineProtocol = engine
        elif config.enable_resident_engine:
            self._engine = LivePortraitResidentEngine(
                config.drive_root,
                enable_hybrid_postprocess=config.enable_hybrid_postprocess,
            )
        else:
            self._engine = LivePortraitCliEngine(
                config.drive_root,
                enable_hybrid_postprocess=config.enable_hybrid_postprocess,
            )
        self._session = session
        self._owns_session = False
        self._time_fn: Callable[[], float] = time_fn or time.time
        self._unassign_fn: Callable[[], Any] = unassign_fn or default_unassign
        self._gpu_probe_fn: Callable[[], tuple[str, int, Sequence[str]]] = (
            gpu_probe_fn or default_gpu_probe
        )
        self._cuda_cleanup_fn: Callable[[], Any] = cuda_cleanup_fn or default_cuda_cleanup
        self._sleep_fn: Callable[[float], Awaitable[None]] = sleep_fn or asyncio.sleep
        self._backoff_base_sec = max(0.01, float(backoff_base_sec))
        self._backoff_max_sec = max(self._backoff_base_sec, float(backoff_max_sec))

        self._heartbeat_interval_sec = config.heartbeat_interval_sec
        self._poll_timeout_sec = min(config.poll_timeout_sec, MAX_POLL_TIMEOUT_SEC)

        self._last_active_ts = self._time_fn()
        self._busy = False
        self._active_task_id: str | None = None
        self._stop_event = asyncio.Event()
        self._heartbeat_task: asyncio.Task[None] | None = None
        self._auth_failed = False
        self._unassign_called = False

    @property
    def auth_failed(self) -> bool:
        """是否因 `401 Unauthorized` 终止。"""
        return self._auth_failed

    @property
    def unassign_called(self) -> bool:
        """是否已触发空闲 `unassign_fn()`。"""
        return self._unassign_called

    @property
    def effective_heartbeat_interval_sec(self) -> float:
        """当前生效的心跳间隔秒数（受服务端建议微调与上下限约束）。"""
        return self._heartbeat_interval_sec

    @property
    def effective_poll_timeout_sec(self) -> float:
        """当前生效的长轮询超时秒数（严格 `<= 25s`）。"""
        return self._poll_timeout_sec

    def request_stop(self) -> None:
        """请求 Worker 优雅停止主循环与后台心跳任务。"""
        self._stop_event.set()

    def _auth_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.config.worker_token}"}

    def _url(self, path: str) -> str:
        rel = path if path.startswith("/") else f"/{path}"
        return f"{self.config.api_base}{rel}"

    def _require_session(self) -> aiohttp.ClientSession:
        if self._session is None:
            raise RuntimeError("HTTP session is not initialized.")
        return self._session

    async def _safe_cuda_cleanup(self) -> None:
        try:
            await _maybe_await(self._cuda_cleanup_fn())
        except Exception as exc:
            logger.debug("Ignoring CUDA cleanup error: %s", exc)

    def _make_task_temp_dir(self, task_id: str) -> Path:
        drive_path = Path(self.config.drive_root)
        base_dir: Path | None = None
        if drive_path.is_dir():
            candidate = drive_path / "cache"
            try:
                candidate.mkdir(parents=True, exist_ok=True)
                base_dir = candidate
            except OSError:
                base_dir = None
        prefix = f"l2d_{task_id}_" if _SAFE_TASK_ID_RE.fullmatch(task_id) else "l2d_task_"
        return Path(tempfile.mkdtemp(prefix=prefix, dir=str(base_dir) if base_dir else None))

    def _apply_server_recommendations(self, data: Mapping[str, Any]) -> None:
        rec_hb = data.get("recommended_heartbeat_sec")
        if isinstance(rec_hb, int | float) and not isinstance(rec_hb, bool) and rec_hb > 0:
            if self.config.heartbeat_interval_sec >= 1.0:
                self._heartbeat_interval_sec = max(2.0, min(float(rec_hb), 25.0))
            else:
                self._heartbeat_interval_sec = min(
                    self.config.heartbeat_interval_sec, float(rec_hb)
                )

        rec_poll = data.get("recommended_poll_sec")
        if isinstance(rec_poll, int | float) and not isinstance(rec_poll, bool) and rec_poll > 0:
            if self.config.poll_timeout_sec >= 1.0:
                self._poll_timeout_sec = max(1.0, min(float(rec_poll), MAX_POLL_TIMEOUT_SEC))
            else:
                self._poll_timeout_sec = min(self.config.poll_timeout_sec, float(rec_poll))

    async def send_heartbeat(self, *, status: str | None = None) -> bool:
        """发送一次心跳上报；遇到 `401` 记录脱敏错误并停止 Worker。"""
        session = self._require_session()
        try:
            gpu_name, vram_free_mb, loaded_models = await _maybe_await(self._gpu_probe_fn())
        except Exception:
            gpu_name, vram_free_mb, loaded_models = "unknown", 0, []

        effective_status = status if status is not None else ("busy" if self._busy else "ready")
        idle_sec = round(max(0.0, self._time_fn() - self._last_active_ts), 3)
        payload = {
            "worker_id": self.config.worker_id,
            "gpu_name": str(gpu_name or "unknown"),
            "vram_free_mb": max(0, int(vram_free_mb)),
            "loaded_models": [str(m) for m in loaded_models],
            "idle_sec": idle_sec,
            "status": effective_status,
        }

        try:
            async with session.post(
                self._url("/worker/heartbeat"),
                json=payload,
                headers=self._auth_headers(),
                timeout=aiohttp.ClientTimeout(total=15.0),
            ) as resp:
                if resp.status == 401:
                    self._auth_failed = True
                    logger.error(
                        "Heartbeat authentication failed (401 Unauthorized) for worker_id=%s; "
                        "verify WORKER_TOKEN.",
                        self.config.worker_id,
                    )
                    self.request_stop()
                    return False
                if resp.status == 200:
                    try:
                        data = await resp.json()
                    except Exception:
                        data = {}
                    if isinstance(data, Mapping):
                        self._apply_server_recommendations(data)
                    return True
                logger.warning(
                    "Heartbeat returned HTTP %d for worker_id=%s (status=%s).",
                    resp.status,
                    self.config.worker_id,
                    effective_status,
                )
                return False
        except (aiohttp.ClientError, TimeoutError, OSError) as exc:
            logger.warning("Heartbeat request error (%s): %s", effective_status, exc)
            return False

    async def _sleep_or_stop(self, seconds: float) -> bool:
        """等待指定秒数，若提前收到 stop 请求则返回 `True`。"""
        if self._stop_event.is_set():
            return True
        wait_sec = max(0.001, float(seconds))
        sleep_task = asyncio.create_task(self._sleep_fn(wait_sec))
        stop_task = asyncio.create_task(self._stop_event.wait())
        try:
            done, pending = await asyncio.wait(
                {sleep_task, stop_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in pending:
                task.cancel()
            for task in pending:
                try:
                    await task
                except asyncio.CancelledError:
                    pass
            return stop_task in done or self._stop_event.is_set()
        finally:
            for task in (sleep_task, stop_task):
                if not task.done():
                    task.cancel()

    async def _heartbeat_loop(self) -> None:
        while not self._stop_event.is_set():
            stopped = await self._sleep_or_stop(self._heartbeat_interval_sec)
            if stopped:
                return
            await self.send_heartbeat()

    async def _stop_heartbeat_task(self) -> None:
        task = self._heartbeat_task
        self._heartbeat_task = None
        if task is None:
            return
        if not task.done():
            task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    async def poll_once(self) -> dict[str, Any] | None:
        """执行单次 `POST /worker/poll` 长轮询。"""
        session = self._require_session()
        poll_timeout = min(self._poll_timeout_sec, MAX_POLL_TIMEOUT_SEC)
        payload = {
            "worker_id": self.config.worker_id,
            "timeout_sec": poll_timeout,
            "supported_motions": list(self.config.supported_motions),
        }

        try:
            async with session.post(
                self._url("/worker/poll"),
                json=payload,
                headers=self._auth_headers(),
                timeout=aiohttp.ClientTimeout(total=poll_timeout + 15.0),
            ) as resp:
                if resp.status == 204:
                    return None
                if resp.status == 200:
                    data = await resp.json()
                    if not isinstance(data, dict):
                        raise _TransientHttpError("Invalid poll payload: expected JSON object.")
                    return data
                if resp.status == 401:
                    self._auth_failed = True
                    logger.error(
                        "Poll authentication failed (401 Unauthorized) for worker_id=%s; "
                        "verify WORKER_TOKEN.",
                        self.config.worker_id,
                    )
                    self.request_stop()
                    raise _UnauthorizedError("Worker token rejected by server.")
                if resp.status >= 500 or resp.status == 429:
                    raise _TransientHttpError(f"Poll returned HTTP {resp.status}.")
                raise _TransientHttpError(f"Unexpected poll HTTP status {resp.status}.")
        except (_UnauthorizedError, _TransientHttpError):
            raise
        except (aiohttp.ClientError, TimeoutError, OSError, ValueError) as exc:
            raise _TransientHttpError(f"Poll network error: {exc}") from exc

    async def _download_input(self, input_path: str, dest_dir: Path) -> Path | None:
        """拉取任务输入图片；遇 `410` / `404` 返回 `None` 指示安全丢弃。"""
        if not input_path.startswith("/"):
            raise InferenceFailedError(f"Invalid input_path from server: {input_path!r}.")
        session = self._require_session()
        async with session.get(
            self._url(input_path),
            headers=self._auth_headers(),
            timeout=aiohttp.ClientTimeout(total=30.0),
        ) as resp:
            if resp.status in {404, 410}:
                logger.info(
                    "Task input unavailable (HTTP %d) at %s; skipping stale task.",
                    resp.status,
                    input_path,
                )
                return None
            if resp.status == 401:
                self._auth_failed = True
                logger.error("Input download authentication failed (401 Unauthorized).")
                self.request_stop()
                raise _UnauthorizedError("Worker token rejected while downloading input.")
            if resp.status != 200:
                raise InferenceFailedError(f"Failed to download input image (HTTP {resp.status}).")

            content_type = resp.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
            ext = ".jpg" if content_type in {"image/jpeg", "image/jpg"} else ".png"
            target = dest_dir / f"input{ext}"
            data = await resp.read()
            if not data:
                raise InferenceFailedError("Downloaded input image is empty.")
            await asyncio.to_thread(target.write_bytes, data)
            return target

    async def _upload_result(
        self,
        task_id: str,
        output_path: Path,
        *,
        output_format: str,
        render_ms: int,
    ) -> None:
        session = self._require_session()
        content_type = "video/mp4" if output_format == "mp4" else "image/gif"
        file_bytes = await asyncio.to_thread(output_path.read_bytes)
        if len(file_bytes) == 0:
            raise InferenceFailedError("Rendered output file is empty.")
        if len(file_bytes) > MAX_UPLOAD_BYTES:
            raise InferenceFailedError(
                f"Rendered output exceeds {MAX_UPLOAD_BYTES} bytes upload limit."
            )

        headers = {
            **self._auth_headers(),
            "Content-Type": content_type,
            "X-Output-Format": output_format,
            "X-Render-Ms": str(max(0, int(render_ms))),
        }
        async with session.post(
            self._url(f"/worker/tasks/{task_id}/result"),
            data=file_bytes,
            headers=headers,
            timeout=aiohttp.ClientTimeout(total=60.0),
        ) as resp:
            if resp.status == 200:
                logger.info(
                    "Uploaded result for task_id=%s format=%s bytes=%d render_ms=%d.",
                    task_id,
                    output_format,
                    len(file_bytes),
                    render_ms,
                )
                return
            if resp.status == 410:
                logger.info(
                    "Result discarded by server (410 Gone) for task_id=%s; already expired.",
                    task_id,
                )
                return
            if resp.status == 401:
                self._auth_failed = True
                logger.error("Result upload authentication failed (401 Unauthorized).")
                self.request_stop()
                raise _UnauthorizedError("Worker token rejected while uploading result.")
            logger.warning(
                "Result upload returned HTTP %d for task_id=%s.", resp.status, task_id
            )

    async def _report_fail(
        self,
        task_id: str,
        *,
        error_code: str,
        message: str,
        fallback_recommended: bool = True,
    ) -> None:
        session = self._require_session()
        payload = {
            "error_code": error_code,
            "message": message[:500],
            "fallback_recommended": bool(fallback_recommended),
        }
        try:
            async with session.post(
                self._url(f"/worker/tasks/{task_id}/fail"),
                json=payload,
                headers=self._auth_headers(),
                timeout=aiohttp.ClientTimeout(total=15.0),
            ) as resp:
                if resp.status == 401:
                    self._auth_failed = True
                    logger.error("Fail report authentication failed (401 Unauthorized).")
                    self.request_stop()
                    return
                if resp.status == 410:
                    logger.info(
                        "Fail report discarded (410 Gone) for already expired task_id=%s.",
                        task_id,
                    )
                    return
                if resp.status != 200:
                    logger.warning(
                        "Fail report returned HTTP %d for task_id=%s.", resp.status, task_id
                    )
        except (aiohttp.ClientError, TimeoutError, OSError) as exc:
            logger.warning("Failed to report /fail for task_id=%s: %s", task_id, exc)

    def _is_deadline_expired(self, deadline_ts: Any) -> bool:
        if deadline_ts is None:
            return False
        if isinstance(deadline_ts, bool) or not isinstance(deadline_ts, int | float):
            return False
        return self._time_fn() >= float(deadline_ts)

    async def _process_task(self, task_data: Mapping[str, Any]) -> None:
        task_id = str(task_data.get("task_id", "")).strip()
        if not task_id:
            logger.warning("Received poll task without task_id; ignoring.")
            return

        motion = str(task_data.get("motion", "idle")).strip().lower() or "idle"
        output_format = str(task_data.get("output_format", "mp4")).strip().lower() or "mp4"
        if output_format not in {"mp4", "gif"}:
            output_format = "mp4"
        max_image_side_raw = task_data.get("max_image_side", 720)
        max_image_side = (
            int(max_image_side_raw)
            if isinstance(max_image_side_raw, int) and not isinstance(max_image_side_raw, bool)
            else 720
        )
        input_path_url = str(
            task_data.get("input_path") or f"/worker/tasks/{task_id}/input"
        )
        deadline_ts = task_data.get("deadline_ts")

        self._busy = True
        self._active_task_id = task_id
        task_dir = await asyncio.to_thread(self._make_task_temp_dir, task_id)
        cleaned = False

        try:
            if self._is_deadline_expired(deadline_ts):
                logger.info("Task %s already past deadline before download; skipping.", task_id)
                return

            local_input = await self._download_input(input_path_url, task_dir)
            if local_input is None:
                return

            if self._is_deadline_expired(deadline_ts):
                logger.info("Task %s past deadline after download; skipping inference.", task_id)
                return

            try:
                driving_template: Path | None = resolve_driving_template(
                    Path(self.config.drive_root), motion
                )
            except InferenceFailedError:
                driving_template = None

            animation_region, _mult = _motion_region_for_template(motion, driving_template)
            template_label = driving_template.name if driving_template is not None else "auto"
            logger.info(
                "Processing task_id=%s motion=%s template=%s animation_region=%s format=%s",
                task_id,
                motion,
                template_label,
                animation_region,
                output_format,
            )

            output_path = task_dir / f"output.{output_format}"
            start_mono = time.monotonic()
            rendered = await self._engine.render(
                input_path=local_input,
                output_path=output_path,
                motion=motion,
                output_format=output_format,
                max_image_side=max_image_side,
                driving_template=driving_template,
            )
            render_ms = max(0, int((time.monotonic() - start_mono) * 1000))
            resolved_output = Path(rendered)
            if not await asyncio.to_thread(resolved_output.is_file):
                raise InferenceFailedError("Engine returned a non-existent output path.")

            size_bytes = await asyncio.to_thread(lambda p: p.stat().st_size, resolved_output)
            if size_bytes == 0:
                raise InferenceFailedError("Rendered output file is empty.")
            if size_bytes > MAX_UPLOAD_BYTES:
                raise InferenceFailedError(
                    f"Rendered output ({size_bytes} bytes) exceeds 32 MiB upload limit."
                )

            await self._upload_result(
                task_id,
                resolved_output,
                output_format=output_format,
                render_ms=render_ms,
            )
            logger.info(
                "Uploaded task_id=%s motion=%s template=%s animation_region=%s render_ms=%d",
                task_id,
                motion,
                template_label,
                animation_region,
                render_ms,
            )
        except _UnauthorizedError:
            return
        except WorkerInferenceError as exc:
            await self._safe_cuda_cleanup()
            cleaned = True
            safe_msg = exc.message
            if self.config.worker_token and self.config.worker_token in safe_msg:
                safe_msg = safe_msg.replace(self.config.worker_token, _MASKED_SECRET)
            logger.warning(
                "Task %s failed (%s, motion=%s, template=%s): %s",
                task_id,
                exc.error_code,
                motion,
                template_label,
                safe_msg[:300],
            )
            await self._report_fail(
                task_id,
                error_code=exc.error_code,
                message=exc.message,
                fallback_recommended=exc.fallback_recommended,
            )
        except Exception as exc:
            await self._safe_cuda_cleanup()
            cleaned = True
            raw_msg = f"Unexpected worker error: {exc}"
            safe_msg = raw_msg
            if self.config.worker_token and self.config.worker_token in safe_msg:
                safe_msg = safe_msg.replace(self.config.worker_token, _MASKED_SECRET)
            logger.warning(
                "Task %s failed (%s, motion=%s, template=%s): %s",
                task_id,
                ERR_INFERENCE_FAILED,
                motion,
                template_label,
                safe_msg[:300],
            )
            await self._report_fail(
                task_id,
                error_code=ERR_INFERENCE_FAILED,
                message=raw_msg,
                fallback_recommended=True,
            )
        finally:
            await asyncio.to_thread(shutil.rmtree, task_dir, True)
            if not cleaned:
                await self._safe_cuda_cleanup()
            self._last_active_ts = self._time_fn()
            self._busy = False
            self._active_task_id = None

    async def _trigger_idle_unassign(self) -> None:
        """空闲超时释放红线：先停心跳 -> 再发 `draining` 心跳 -> 最后 `unassign()`。"""
        logger.info(
            "Idle timeout reached (limit=%.1f min) for worker_id=%s; draining before unassign.",
            self.config.idle_unassign_minutes,
            self.config.worker_id,
        )
        self.request_stop()
        await self._stop_heartbeat_task()
        await self.send_heartbeat(status="draining")
        unload_fn = getattr(self._engine, "unload", None)
        if callable(unload_fn):
            try:
                await _maybe_await(unload_fn())
            except Exception as exc:
                logger.debug("Ignoring engine unload error during idle unassign: %s", exc)
        self._unassign_called = True
        try:
            await _maybe_await(self._unassign_fn())
        except Exception as exc:
            logger.error("Failed to execute runtime unassign hook: %s", exc)

    async def run(self) -> None:
        """启动反向连接心跳与长轮询主循环，直至收到停止信号、401 或触发空闲释放。"""
        self._stop_event.clear()
        self._auth_failed = False
        self._unassign_called = False
        self._last_active_ts = self._time_fn()

        if self._session is None:
            self._session = aiohttp.ClientSession()
            self._owns_session = True

        consecutive_errors = 0
        try:
            logger.info(
                "Starting LivePortraitWorker id=%s api_base=%s auto_unassign=%s idle_min=%.1f",
                self.config.worker_id,
                self.config.api_base,
                self.config.enable_auto_unassign,
                self.config.idle_unassign_minutes,
            )

            await self.send_heartbeat(status="ready")
            if self._stop_event.is_set():
                return

            self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())

            while not self._stop_event.is_set():
                try:
                    task_data = await self.poll_once()
                    consecutive_errors = 0
                except _UnauthorizedError:
                    return
                except _TransientHttpError as exc:
                    consecutive_errors += 1
                    delay = min(
                        self._backoff_max_sec,
                        self._backoff_base_sec * (2 ** (consecutive_errors - 1)),
                    )
                    logger.warning(
                        "Transient poll error (#%d): %s; backing off %.2fs.",
                        consecutive_errors,
                        exc,
                        delay,
                    )
                    stopped = await self._sleep_or_stop(delay)
                    if stopped:
                        return
                    continue

                if task_data is not None:
                    await self._process_task(task_data)
                    continue

                # 204 No Content：检查是否满足省 CU 自动释放条件
                idle_sec = self._time_fn() - self._last_active_ts
                if (
                    self.config.enable_auto_unassign
                    and not self._busy
                    and idle_sec >= self.config.idle_unassign_minutes * 60.0
                ):
                    await self._trigger_idle_unassign()
                    return
        finally:
            self.request_stop()
            await self._stop_heartbeat_task()
            if self._owns_session and self._session is not None:
                await self._session.close()
                self._session = None
                self._owns_session = False


# ---------------------------------------------------------------------------
# CLI 入口
# ---------------------------------------------------------------------------
def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Outbound reverse-connect LivePortrait worker for astrbot-live2d."
    )
    parser.add_argument("--api-base", dest="api_base", help="Override L2D_API_BASE.")
    parser.add_argument("--worker-id", dest="worker_id", help="Override WORKER_ID.")
    parser.add_argument("--drive-root", dest="drive_root", help="Override DRIVE_ROOT.")
    parser.add_argument(
        "--heartbeat-interval",
        dest="heartbeat_interval_sec",
        type=float,
        help="Override HEARTBEAT_INTERVAL_SEC.",
    )
    parser.add_argument(
        "--poll-timeout",
        dest="poll_timeout_sec",
        type=float,
        help="Override POLL_TIMEOUT_SEC (clamped <= 25s).",
    )
    parser.add_argument(
        "--idle-unassign-minutes",
        dest="idle_unassign_minutes",
        type=float,
        help="Override IDLE_UNASSIGN_MINUTES.",
    )
    parser.add_argument(
        "--disable-auto-unassign",
        dest="disable_auto_unassign",
        action="store_true",
        help="Disable automatic Colab runtime.unassign() on idle timeout.",
    )
    parser.add_argument(
        "--log-level",
        dest="log_level",
        default="INFO",
        help="Logging level (default: INFO).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """命令行入口：从环境变量（如 Colab Secrets）读取 `WORKER_TOKEN` 并启动 Worker。"""
    args = _build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    overrides = dict(os.environ)
    if args.api_base is not None:
        overrides["L2D_API_BASE"] = args.api_base
    if args.worker_id is not None:
        overrides["WORKER_ID"] = args.worker_id
    if args.drive_root is not None:
        overrides["DRIVE_ROOT"] = args.drive_root
    if args.heartbeat_interval_sec is not None:
        overrides["HEARTBEAT_INTERVAL_SEC"] = str(args.heartbeat_interval_sec)
    if args.poll_timeout_sec is not None:
        overrides["POLL_TIMEOUT_SEC"] = str(args.poll_timeout_sec)
    if args.idle_unassign_minutes is not None:
        overrides["IDLE_UNASSIGN_MINUTES"] = str(args.idle_unassign_minutes)
    if args.disable_auto_unassign:
        overrides["ENABLE_AUTO_UNASSIGN"] = "false"

    config = WorkerConfig.from_env(overrides)
    logger.info("Worker configuration loaded: %s", config)

    worker = LivePortraitWorker(config)
    try:
        asyncio.run(worker.run())
    except KeyboardInterrupt:
        logger.info("Worker interrupted by user; exiting.")
        return 0
    return 1 if worker.auth_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
