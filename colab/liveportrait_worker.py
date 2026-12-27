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
    "WorkerConfig",
    "WorkerInferenceError",
    "apply_hybrid_25d_postprocess",
    "classify_inference_error",
    "default_cuda_cleanup",
    "default_gpu_probe",
    "default_unassign",
    "generate_anime_motion_templates",
    "main",
    "resolve_driving_template",
]

logger = logging.getLogger("astrbot_live2d.colab_worker")

DEFAULT_WORKER_ID = "colab-pro-worker-01"
DEFAULT_DRIVE_ROOT = "/content/drive/MyDrive/astrbot_live2d"
DEFAULT_HEARTBEAT_INTERVAL_SEC = 10.0
DEFAULT_POLL_TIMEOUT_SEC = 20.0
DEFAULT_IDLE_UNASSIGN_MINUTES = 20.0
DEFAULT_SUPPORTED_MOTIONS: tuple[str, ...] = ("idle", "blink", "smile", "nod", "wink")

# 二次元 .pkl 运动模板版本（v2：非对称快闭慢睁 + 眼神微动 + 挑眉 + 严格锁嘴）
ANIME_TEMPLATE_VERSION = 2

# LivePortrait 官方关键点定义中嘴唇 6 个索引（非 smile 动作严格锁定为 0.0，杜绝乱动嘴）
ANIME_LIP_KP_INDICES: tuple[int, ...] = (6, 12, 14, 17, 19, 20)

# 二次元专项动作 CLI / 常驻引擎配置（统一 crop_scale=2.45）：
# - `.pkl` 干净运动模板嘴唇严格归零（smile 仅温和嘴角上扬且 kp[19]==0），可用 `all`；
# - 外源 `.mp4` 驱动视频按动作限制 `video_animation_region`，防止非微笑动作被带歪动嘴。
ANIME_MOTION_CLI_PROFILES: dict[str, dict[str, Any]] = {
    "wink": {"driving_multiplier": 1.0, "video_animation_region": "eyes", "crop_scale": 2.45},
    "blink": {"driving_multiplier": 0.95, "video_animation_region": "eyes", "crop_scale": 2.45},
    "nod": {"driving_multiplier": 0.95, "video_animation_region": "pose", "crop_scale": 2.45},
    "idle": {"driving_multiplier": 0.95, "video_animation_region": "all", "crop_scale": 2.45},
    "smile": {"driving_multiplier": 0.95, "video_animation_region": "exp", "crop_scale": 2.45},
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
# ---------------------------------------------------------------------------
# 二次元 Live2D 运动模板生成器（.pkl）与驱动模板匹配
# ---------------------------------------------------------------------------
def _asymmetric_pulse(
    phase: float,
    center: float,
    rise_w: float,
    hold_w: float,
    fall_w: float,
) -> float:
    """C¹ 平滑非对称脉冲（快闭、停顿、慢睁），在区间外严格为 0.0。"""
    start = center - rise_w
    hold_end = center + hold_w
    end = hold_end + fall_w
    if phase <= start or phase >= end:
        return 0.0
    if phase < center:
        t = (phase - start) / max(rise_w, 1e-6)
        return 0.5 * (1.0 - math.cos(math.pi * t))
    if phase <= hold_end:
        return 1.0
    t = (phase - hold_end) / max(fall_w, 1e-6)
    return 0.5 * (1.0 + math.cos(math.pi * t))


def _smooth_bump(u: float, center: float, half_width: float) -> float:
    """C¹ 平滑局部凸起，区间外严格为 0，峰值处为 1.0。"""
    d = abs(u - center) / half_width
    if d >= 1.0:
        return 0.0
    return 0.5 * (1.0 + math.cos(math.pi * d))


def _euler_deg_to_rot(np_mod: Any, pitch_deg: float, yaw_deg: float, roll_deg: float) -> Any:
    """将欧拉角（度）转换为 LivePortrait 使用的 `(1, 3, 3)` float32 旋转矩阵。"""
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
    return (rot_x @ rot_y @ rot_z).reshape(1, 3, 3).astype(np_mod.float32)


def _motion_region_for_template(motion: str, template_path: Path | None) -> tuple[str, float]:
    clean_motion = str(motion).strip().lower()
    profile = ANIME_MOTION_CLI_PROFILES.get(
        clean_motion,
        {"driving_multiplier": 0.95, "video_animation_region": "all", "crop_scale": 2.45},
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
    return 2.45


def _build_single_anime_template(np_mod: Any, motion: str) -> dict[str, Any]:
    """构建单个兼容人类版 LivePortrait 管线的 v2 高表现力 `.pkl` 运动模板（75 帧 25 FPS）。"""
    n_frames = 75
    output_fps = 25

    def _raw_pose_and_exp(u: float) -> tuple[float, float, float, float, Any]:
        exp = np_mod.zeros((1, 21, 3), dtype=np_mod.float32)
        pitch = 0.0
        yaw = 0.0
        roll = 0.0
        t_y = 0.0

        if motion == "wink":
            # 俏皮单眼 wink：快闭(0.04) -> 停顿(0.125 ≈ 0.38s) -> 清脆睁眼(0.06)
            w_left = 28.5 * _asymmetric_pulse(u, 0.34, 0.04, 0.125, 0.06)
            exp[0, 11, 1] += w_left * 0.001
            exp[0, 13, 1] += w_left * -0.0003
            exp[0, 3, 1] += w_left * -0.00025
            # 同步挑眉（kp1, kp2 峰值 8.5）
            brow = 8.5 * _asymmetric_pulse(u, 0.34, 0.05, 0.125, 0.07)
            exp[0, 1, 1] += brow * 0.0005
            exp[0, 2, 1] += brow * 0.0005
            # 另一只睁开右眼的俏皮眼神微移（仅水平 x 轴，垂直眨眼轴严格为 0）
            gaze_p = _asymmetric_pulse(u, 0.34, 0.06, 0.125, 0.08)
            exp[0, 15, 0] += 0.0016 * gaze_p
            # 迷人同步歪头
            tilt = _asymmetric_pulse(u, 0.32, 0.09, 0.14, 0.14)
            roll = 4.8 * tilt
            yaw = -4.2 * tilt
            pitch = -2.2 * tilt
            t_y = 0.005 * math.sin(2.0 * math.pi * u)
        elif motion == "blink":
            # 双次非对称自然眨眼（快闭慢睁）+ 轻微眼神流转 + 柔和呼吸头摆
            w = 25.0 * _asymmetric_pulse(u, 0.28, 0.035, 0.02, 0.065) + 21.0 * _asymmetric_pulse(
                u, 0.68, 0.035, 0.02, 0.065
            )
            exp[0, 11, 1] += w * 0.001
            exp[0, 13, 1] += w * -0.0003
            exp[0, 15, 1] += w * 0.001
            exp[0, 16, 1] += w * -0.0003
            # 轻微眼神流转
            gaze_x = 0.0010 * math.sin(2.0 * math.pi * u)
            exp[0, 11, 0] += gaze_x
            exp[0, 15, 0] += gaze_x
            pitch = 2.0 * math.sin(2.0 * math.pi * u)
            roll = 1.8 * math.sin(2.0 * math.pi * u)
            t_y = 0.005 * math.sin(2.0 * math.pi * u)
        elif motion == "idle":
            # 柔和 8 字立体呼吸轻晃 + 随头轻移眼神 + 呼吸眉动 + 非对称双眼眨眼
            w = 25.0 * _asymmetric_pulse(u, 0.52, 0.04, 0.025, 0.07)
            exp[0, 11, 1] += w * 0.001
            exp[0, 13, 1] += w * -0.0003
            exp[0, 15, 1] += w * 0.001
            exp[0, 16, 1] += w * -0.0003
            gaze_x = 0.0012 * math.sin(2.0 * math.pi * u)
            exp[0, 11, 0] += gaze_x
            exp[0, 15, 0] += gaze_x
            brow_wave = 0.0018 * math.sin(2.0 * math.pi * u)
            exp[0, 1, 1] += brow_wave
            exp[0, 2, 1] += brow_wave
            pitch = 2.8 * math.sin(2.0 * math.pi * u)
            yaw = 4.8 * math.sin(2.0 * math.pi * u)
            roll = 2.5 * math.sin(4.0 * math.pi * u)
            t_y = 0.008 * math.sin(2.0 * math.pi * u)
        elif motion == "nod":
            # 清晰友好的柔和双点头 + 轻挑眉 + 一次非对称眨眼
            n1 = _asymmetric_pulse(u, 0.24, 0.08, 0.04, 0.10)
            n2 = _asymmetric_pulse(u, 0.60, 0.08, 0.035, 0.10)
            pitch = 8.5 * n1 + 6.0 * n2
            roll = 1.5 * math.sin(2.0 * math.pi * u)
            t_y = -0.007 * (n1 + 0.7 * n2)
            brow = 5.0 * (n1 + 0.7 * n2)
            exp[0, 1, 1] += brow * 0.0005
            exp[0, 2, 1] += brow * 0.0005
            w = 20.0 * _asymmetric_pulse(u, 0.48, 0.035, 0.02, 0.065)
            exp[0, 11, 1] += w * 0.001
            exp[0, 13, 1] += w * -0.0003
            exp[0, 15, 1] += w * 0.001
            exp[0, 16, 1] += w * -0.0003
        elif motion == "smile":
            # 温柔明媚二次元微笑（峰值 0.65，保持 kp[19] 全 3 轴严格为 0.0 绝不张嘴说话）
            s = 0.65 * _asymmetric_pulse(u, 0.26, 0.12, 0.30, 0.18)
            exp[0, 20, 1] += s * -0.001
            exp[0, 14, 1] += s * -0.002
            exp[0, 17, 1] += s * 0.0065
            exp[0, 17, 2] += s * 0.003
            exp[0, 13, 1] += s * -0.00275
            exp[0, 16, 1] += s * -0.00275
            exp[0, 3, 1] += s * -0.0035
            exp[0, 7, 1] += s * -0.0035
            # 轻挑眉（峰值 6.0）+ 开心眨眼 + 温暖歪头
            brow = 6.0 * _asymmetric_pulse(u, 0.26, 0.10, 0.28, 0.16)
            exp[0, 1, 1] += brow * 0.0005
            exp[0, 2, 1] += brow * 0.0005
            w = 18.0 * _asymmetric_pulse(u, 0.46, 0.035, 0.025, 0.065)
            exp[0, 11, 1] += w * 0.001
            exp[0, 13, 1] += w * -0.0003
            exp[0, 15, 1] += w * 0.001
            exp[0, 16, 1] += w * -0.0003
            tilt = _asymmetric_pulse(u, 0.24, 0.12, 0.30, 0.18)
            roll = 3.5 * tilt
            pitch = -2.5 * tilt
            yaw = 2.5 * tilt
            t_y = 0.004 * math.sin(2.0 * math.pi * u)
        else:
            raise InferenceFailedError(f"Unsupported anime motion template: {motion!r}.")

        if motion != "smile":
            for lip_idx in ANIME_LIP_KP_INDICES:
                exp[0, lip_idx, :] = 0.0
        else:
            exp[0, 19, :] = 0.0

        return pitch, yaw, roll, t_y, exp

    pitch0, yaw0, roll0, ty0, exp0 = _raw_pose_and_exp(0.0)
    motion_list: list[dict[str, Any]] = []
    c_eyes_lst: list[Any] = []
    c_lip_lst: list[Any] = []

    for frame_idx in range(n_frames):
        u = frame_idx / n_frames
        pitch, yaw, roll, t_y, exp = _raw_pose_and_exp(u)
        rel_exp = (exp - exp0).astype(np_mod.float32)
        if motion != "smile":
            for lip_idx in ANIME_LIP_KP_INDICES:
                rel_exp[0, lip_idx, :] = 0.0
        else:
            rel_exp[0, 19, :] = 0.0

        rot = _euler_deg_to_rot(np_mod, pitch - pitch0, yaw - yaw0, roll - roll0)
        trans = np_mod.array([[0.0, t_y - ty0, 0.0]], dtype=np_mod.float32)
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
# P0 + P2：GPU + 2.5D 混合全身后处理管线（免检测器、面部保护 + 防糊锐化）
# ---------------------------------------------------------------------------
def _compute_hybrid_masks(
    sample_frames_bgr: Sequence[Any],
    first_frame_bgr: Any,
    np_mod: Any,
    cv2_mod: Any,
) -> tuple[Any, Any, Any, float, float]:
    """根据相对第 0 帧的时域运动能量自动构建面部保护掩码、身体掩码与高光星芒掩码。"""
    h, w = first_frame_bgr.shape[:2]
    first_f32 = first_frame_bgr.astype(np_mod.float32)

    if len(sample_frames_bgr) >= 2:
        acc = np_mod.zeros((h, w), dtype=np_mod.float32)
        for frame in sample_frames_bgr:
            diff = np_mod.abs(frame.astype(np_mod.float32) - first_f32)
            acc += np_mod.mean(diff, axis=2)
        energy = acc / float(len(sample_frames_bgr))
    else:
        energy = np_mod.zeros((h, w), dtype=np_mod.float32)

    ksize = max(15, int(min(h, w) * 0.14) | 1)
    energy_blur = cv2_mod.GaussianBlur(energy, (ksize, ksize), 0)
    max_val = float(np_mod.max(energy_blur))

    if max_val > 1.5:
        face_mask = np_mod.clip(energy_blur / (max_val * 0.65), 0.0, 1.0).astype(np_mod.float32)
        total_w = float(np_mod.sum(face_mask))
        if total_w > 1e-4:
            ys = np_mod.linspace(0.0, 1.0, h, dtype=np_mod.float32).reshape(h, 1)
            xs = np_mod.linspace(0.0, 1.0, w, dtype=np_mod.float32).reshape(1, w)
            face_cx = float(np_mod.sum(face_mask * xs) / total_w)
            face_cy = float(np_mod.sum(face_mask * ys) / total_w)
        else:
            face_cx, face_cy = 0.5, 0.40
    else:
        face_mask = np_mod.zeros((h, w), dtype=np_mod.float32)
        face_cx, face_cy = 0.5, 0.40

    body_mask = np_mod.clip(1.0 - face_mask * 1.15, 0.0, 1.0).astype(np_mod.float32)

    # 基于第 0 帧高光像素（luma > 215）且严格限定在 body_mask 区域构造柔和星光微闪掩码
    luma = (
        0.114 * first_f32[:, :, 0]
        + 0.587 * first_f32[:, :, 1]
        + 0.299 * first_f32[:, :, 2]
    )
    sparkle_raw = np_mod.clip((luma - 215.0) / 40.0, 0.0, 1.0) * body_mask
    sparkle_mask = cv2_mod.GaussianBlur(sparkle_raw.astype(np_mod.float32), (9, 9), 0)
    return face_mask, body_mask, sparkle_mask, face_cx, face_cy


class _HybridPostProcessor:
    """复用 `float32` 网格与映射缓冲区的单视频逐帧 2.5D 融合处理器。"""

    def __init__(
        self,
        *,
        height: int,
        width: int,
        face_mask: Any,
        body_mask: Any,
        sparkle_mask: Any,
        face_cx: float,
        face_cy: float,
        np_mod: Any,
        cv2_mod: Any,
        enable_face_clarity: bool = True,
        strength: float = 1.0,
    ) -> None:
        self._np = np_mod
        self._cv2 = cv2_mod
        self._h = height
        self._w = width
        self._face_mask = face_mask
        self._face_mask_3 = face_mask[:, :, None]
        self._body_mask = body_mask
        self._sparkle_mask_3 = sparkle_mask[:, :, None]
        self._enable_face_clarity = enable_face_clarity
        self._strength = max(0.0, min(2.0, float(strength)))

        ys, xs = np_mod.mgrid[0:height, 0:width].astype(np_mod.float32)
        self._base_x = xs
        self._base_y = ys
        yn = ys / max(float(height - 1), 1.0)
        xn = xs / max(float(width - 1), 1.0)
        self._xn = xn
        self._yn = yn

        # 胸腹与双肩呼吸权重（聚焦 face_cy - 0.1*H 以下区域）
        torso_start = max(0.0, face_cy - 0.10)
        torso_ramp = np_mod.clip((yn - torso_start) / max(1.0 - torso_start, 0.2), 0.0, 1.0)
        self._torso_weight = (torso_ramp * body_mask).astype(np_mod.float32)

        # 两侧长发与衣摆滞后波浪权重
        side_dist = np_mod.clip(np_mod.abs(xn - face_cx) / 0.35, 0.0, 1.0)
        lower_ramp = np_mod.clip((yn - max(0.0, face_cy - 0.20)) / 0.80, 0.0, 1.0)
        self._hair_weight = (
            (0.35 + 0.65 * side_dist) * lower_ramp * body_mask
        ).astype(np_mod.float32)

        self._map_x = np_mod.empty((height, width), dtype=np_mod.float32)
        self._map_y = np_mod.empty((height, width), dtype=np_mod.float32)
        self._wave_y = (yn * math.pi * 2.2).astype(np_mod.float32)
        self._cx_px = float(width) * 0.5
        self._cy_px = float(height) * 0.5

    def process_frame(self, frame_bgr: Any, phase: float) -> Any:
        np_mod = self._np
        cv2_mod = self._cv2
        s = self._strength

        # 1. 全画幅极轻柔 2.5D 呼吸微浮（±0.45%），受 body_mask 保护不拉扯五官
        breath_val = math.sin(phase)
        scale_delta = 0.0045 * s * breath_val
        inv_scale = 1.0 / max(1.0 + scale_delta, 0.90)
        scale_dx = (self._base_x - self._cx_px) * (inv_scale - 1.0) * self._body_mask
        scale_dy = (self._base_y - self._cy_px) * (inv_scale - 1.0) * self._body_mask

        # 2. 胸腹与双肩呼吸起伏
        breath_amp_y = float(self._h) * 0.0065 * s
        torso_dy = breath_amp_y * breath_val * self._torso_weight

        # 3. 长发与衣摆滞后二次柔顺波浪摇曳（相位滞后 -0.65）
        lag_phase = phase - 0.65
        hair_amp_x = float(self._w) * 0.0055 * s
        hair_amp_y = float(self._h) * 0.0022 * s
        hair_wave = np_mod.sin(self._wave_y + lag_phase)
        hair_dx = hair_amp_x * hair_wave * self._hair_weight
        hair_dy = hair_amp_y * math.cos(lag_phase) * self._hair_weight

        np_mod.add(self._base_x, scale_dx + hair_dx, out=self._map_x)
        np_mod.add(self._base_y, scale_dy + torso_dy + hair_dy, out=self._map_y)

        warped = cv2_mod.remap(
            frame_bgr,
            self._map_x,
            self._map_y,
            interpolation=cv2_mod.INTER_LINEAR,
            borderMode=cv2_mod.BORDER_REFLECT_101,
        )
        out_f32 = warped.astype(np_mod.float32)

        # 4. 原生高光星芒柔和呼吸微闪（仅在 body_mask 区域）
        sparkle_gain = 10.0 * s * (0.5 + 0.5 * math.sin(phase * 2.0 + 0.4))
        if sparkle_gain > 0.01:
            out_f32 += self._sparkle_mask_3 * sparkle_gain

        # 5. P2 面部选择性防糊锐化（限幅 [-18, 18] 无光晕 Unsharp Mask）
        if self._enable_face_clarity:
            blur = cv2_mod.GaussianBlur(out_f32, (0, 0), sigmaX=1.15, sigmaY=1.15)
            detail = np_mod.clip((out_f32 - blur) * 0.38, -18.0, 18.0)
            out_f32 += detail * self._face_mask_3

        return np_mod.clip(out_f32, 0.0, 255.0).astype(np_mod.uint8)


def _apply_hybrid_25d_postprocess_sync(
    input_mp4: Path,
    output_mp4: Path,
    *,
    motion: str,
    enable_face_clarity: bool,
    strength: float,
    ffmpeg_bin: str,
) -> Path:
    import subprocess as _subprocess

    import cv2  # type: ignore[import-not-found]
    import numpy as np  # type: ignore[import-not-found]

    del motion  # 预留按动作精细调参扩展位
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

        # 快速采样约 12 帧构建时域运动能量掩码
        sample_frames: list[Any] = [first_frame]
        if total_frames_hint > 2:
            sample_count = min(12, total_frames_hint)
            indices = sorted(
                {int(round(i * (total_frames_hint - 1) / (sample_count - 1)))
                 for i in range(1, sample_count)}
            )
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, float(idx))
                ok, frm = cap.read()
                if ok and frm is not None and frm.shape[:2] == (height, width):
                    sample_frames.append(frm)
        else:
            while len(sample_frames) < 12:
                ok, frm = cap.read()
                if not ok or frm is None:
                    break
                if frm.shape[:2] == (height, width):
                    sample_frames.append(frm)

        face_mask, body_mask, sparkle_mask, face_cx, face_cy = _compute_hybrid_masks(
            sample_frames, first_frame, np, cv2
        )
        processor = _HybridPostProcessor(
            height=height,
            width=width,
            face_mask=face_mask,
            body_mask=body_mask,
            sparkle_mask=sparkle_mask,
            face_cx=face_cx,
            face_cy=face_cy,
            np_mod=np,
            cv2_mod=cv2,
            enable_face_clarity=enable_face_clarity,
            strength=strength,
        )

        # 复位到第 0 帧并启动 ffmpeg 流式编码管线
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0.0)
        output_mp4.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = output_mp4.with_suffix(".hybrid.tmp.mp4")
        frame_denom = max(float(total_frames_hint), 75.0)

        ffmpeg_cmd = [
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
            str(tmp_out),
        ]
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
                f"ffmpeg hybrid encode failed (rc={rc}, frames={written}): {err_text}"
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
    enable_face_clarity: bool = True,
    strength: float = 1.0,
) -> Path:
    """GPU + 2.5D 混合全身后处理管线（未安装 `ffmpeg` 或异常时安全回退 `input_mp4`）。"""
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        logger.warning(
            "ffmpeg not found; skipping hybrid 2.5D postprocess and returning raw GPU MP4."
        )
        return input_mp4

    try:
        return await asyncio.to_thread(
            _apply_hybrid_25d_postprocess_sync,
            Path(input_mp4),
            Path(output_mp4),
            motion=motion,
            enable_face_clarity=enable_face_clarity,
            strength=strength,
            ffmpeg_bin=ffmpeg_bin,
        )
    except Exception as exc:
        logger.warning(
            "Hybrid 2.5D postprocess failed (%s); falling back to raw GPU MP4.",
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
        """构建二次元友好且按动作定制的 LivePortrait CLI 命令。"""
        animation_region, driving_multiplier = _motion_region_for_template(
            motion, driving_template
        )
        crop_scale = _motion_crop_scale(motion)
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
            "--driving_option",
            "expression-friendly",
            "--det_thresh",
            "0.1",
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
    """常驻 GPU 显存的 LivePortrait 推理引擎（P3，懒加载 + 动态配置热更新 + OOM 安全卸载）。"""

    def __init__(
        self,
        drive_root: Path | str,
        *,
        liveportrait_dir: Path | str | None = None,
        enable_hybrid_postprocess: bool = True,
        fallback_cli_engine: LivePortraitCliEngine | None = None,
        pipeline_factory: Callable[[Path], Any] | None = None,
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
        self._pipeline_factory = pipeline_factory
        self._pipeline: Any = None
        self._lock = asyncio.Lock()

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

    def _default_pipeline_factory(self, lp_dir: Path) -> Any:
        lp_str = str(lp_dir)
        if lp_str not in sys.path:
            sys.path.insert(0, lp_str)

        from src.config.crop_config import CropConfig  # type: ignore[import-not-found]
        from src.config.inference_config import InferenceConfig  # type: ignore[import-not-found]
        from src.live_portrait_pipeline import LivePortraitPipeline  # type: ignore[import-not-found]

        inf_cfg = InferenceConfig(
            flag_do_crop=True,
            flag_stitching=True,
            flag_pasteback=True,
            flag_relative_motion=True,
            driving_option="expression-friendly",
            flag_normalize_lip=False,
            flag_use_half_precision=True,
        )
        crop_cfg = CropConfig(
            scale=2.45,
            det_thresh=0.1,
        )
        return LivePortraitPipeline(inference_cfg=inf_cfg, crop_cfg=crop_cfg)

    def unload(self) -> None:
        """主动释放常驻显存中的 LivePortraitPipeline 实例与 CUDA 缓存。"""
        pipeline = self._pipeline
        self._pipeline = None
        if pipeline is not None:
            for attr in ("live_portrait_wrapper", "cropper"):
                if hasattr(pipeline, attr):
                    try:
                        setattr(pipeline, attr, None)
                    except Exception:
                        try:
                            delattr(pipeline, attr)
                        except Exception:
                            pass
            del pipeline
        gc.collect()
        default_cuda_cleanup()

    @staticmethod
    def _update_pipeline_configs(
        pipeline: Any,
        *,
        animation_region: str,
        driving_multiplier: float,
        crop_scale: float,
    ) -> None:
        wrapper = getattr(pipeline, "live_portrait_wrapper", None)
        inf_targets = [
            getattr(wrapper, "inference_cfg", None) if wrapper is not None else None,
            getattr(pipeline, "inference_cfg", None),
        ]
        for inf_cfg in inf_targets:
            if inf_cfg is None:
                continue
            for attr, value in (
                ("flag_do_crop", True),
                ("flag_stitching", True),
                ("flag_pasteback", True),
                ("flag_relative_motion", True),
                ("driving_option", "expression-friendly"),
                ("flag_normalize_lip", False),
                ("animation_region", animation_region),
                ("driving_multiplier", driving_multiplier),
            ):
                if hasattr(inf_cfg, attr):
                    setattr(inf_cfg, attr, value)

        cropper = getattr(pipeline, "cropper", None)
        crop_targets = [
            getattr(cropper, "crop_cfg", None) if cropper is not None else None,
            getattr(pipeline, "crop_cfg", None),
        ]
        for crop_cfg in crop_targets:
            if crop_cfg is None:
                continue
            if hasattr(crop_cfg, "scale"):
                crop_cfg.scale = crop_scale
            if hasattr(crop_cfg, "det_thresh"):
                crop_cfg.det_thresh = 0.1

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
                    "Driving templates missing in %s; auto-generating anime v%d .pkl templates.",
                    templates_dir,
                    ANIME_TEMPLATE_VERSION,
                )
                await asyncio.to_thread(generate_anime_motion_templates, templates_dir)
                resolved_template = resolve_driving_template(self.drive_root, motion)

        async with self._lock:
            if self._pipeline is None:
                try:
                    lp_dir = self._resolve_lp_dir()
                    factory = self._pipeline_factory or self._default_pipeline_factory
                    load_t0 = time.monotonic()
                    self._pipeline = await asyncio.to_thread(factory, lp_dir)
                    load_ms = int((time.monotonic() - load_t0) * 1000)
                    logger.info(
                        "Loaded resident LivePortraitPipeline from %s in %dms.",
                        lp_dir,
                        load_ms,
                    )
                except Exception as exc:
                    classified = classify_inference_error(str(exc))
                    if isinstance(classified, GpuOomError):
                        self.unload()
                        raise classified from exc
                    logger.warning(
                        "Resident LivePortraitPipeline init failed (%s); "
                        "falling back to CLI engine.",
                        str(exc)[:240],
                    )
                    return await self._fallback_cli.render(
                        input_path=input_path,
                        output_path=output_path,
                        motion=motion,
                        output_format=output_format,
                        max_image_side=max_image_side,
                        driving_template=resolved_template,
                    )

            animation_region, driving_multiplier = _motion_region_for_template(
                motion, resolved_template
            )
            crop_scale = _motion_crop_scale(motion)
            self._update_pipeline_configs(
                self._pipeline,
                animation_region=animation_region,
                driving_multiplier=driving_multiplier,
                crop_scale=crop_scale,
            )

            work_dir = output_path.parent / "lp_out"
            await asyncio.to_thread(work_dir.mkdir, parents=True, exist_ok=True)
            args = SimpleNamespace(
                source=str(input_path),
                driving=str(resolved_template),
                output_dir=str(work_dir),
                flag_crop_driving_video=False,
                audio_priority="driving",
                flag_do_crop=True,
                flag_stitching=True,
                flag_pasteback=True,
                flag_relative_motion=True,
                driving_option="expression-friendly",
                flag_normalize_lip=False,
                animation_region=animation_region,
                driving_multiplier=driving_multiplier,
                scale=crop_scale,
                det_thresh=0.1,
            )

            logger.info(
                "Running resident LivePortrait: motion=%s template=%s "
                "animation_region=%s multiplier=%.2f scale=%.2f",
                motion,
                resolved_template.name,
                animation_region,
                driving_multiplier,
                crop_scale,
            )
            try:
                exec_result = await asyncio.to_thread(self._pipeline.execute, args)
            except Exception as exc:
                classified = classify_inference_error(str(exc))
                if isinstance(classified, GpuOomError):
                    self.unload()
                    raise classified from exc
                raise classified from exc

        if isinstance(exec_result, tuple | list) and len(exec_result) >= 2:
            wfp_raw, wfp_concat_raw = exec_result[0], exec_result[1]
        else:
            wfp_raw, wfp_concat_raw = exec_result, None

        if wfp_concat_raw:
            concat_path = Path(str(wfp_concat_raw))
            await asyncio.to_thread(concat_path.unlink, missing_ok=True)

        if not wfp_raw:
            raise InferenceFailedError("Resident LivePortrait returned an empty output path.")
        rendered_mp4 = Path(str(wfp_raw))
        if not await asyncio.to_thread(rendered_mp4.is_file):
            raise InferenceFailedError("Resident LivePortrait output MP4 does not exist.")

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
