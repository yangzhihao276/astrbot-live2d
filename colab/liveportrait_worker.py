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
from typing import Any, Protocol
from urllib.parse import urlsplit

import aiohttp

__all__ = [
    "ANIME_LIP_KP_INDICES",
    "ANIME_MOTION_CLI_PROFILES",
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
    "LivePortraitWorker",
    "MAX_POLL_TIMEOUT_SEC",
    "MAX_UPLOAD_BYTES",
    "NoFaceDetectedError",
    "WorkerConfig",
    "WorkerInferenceError",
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

# LivePortrait 官方关键点定义中嘴唇 6 个索引（非 smile 动作严格锁定为 0.0，杜绝乱动嘴）
ANIME_LIP_KP_INDICES: tuple[int, ...] = (6, 12, 14, 17, 19, 20)

# 二次元专项动作 CLI 配置：
# - `.pkl` 干净运动模板嘴唇严格归零（smile 除外），可安全使用 `animation_region=all`；
# - 外源 `.mp4` 驱动视频按动作限制 `video_animation_region`，防止非微笑动作被带歪动嘴。
ANIME_MOTION_CLI_PROFILES: dict[str, dict[str, Any]] = {
    "wink": {"driving_multiplier": 0.90, "video_animation_region": "eyes"},
    "blink": {"driving_multiplier": 0.85, "video_animation_region": "eyes"},
    "nod": {"driving_multiplier": 0.85, "video_animation_region": "pose"},
    "idle": {"driving_multiplier": 0.80, "video_animation_region": "all"},
    "smile": {"driving_multiplier": 0.80, "video_animation_region": "exp"},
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
            "supported_motions": list(self.supported_motions),
        }

    def __repr__(self) -> str:
        safe_items = ", ".join(f"{k}={v!r}" for k, v in self.to_safe_dict().items())
        return f"WorkerConfig({safe_items})"


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# 二次元 Live2D 运动模板生成器（.pkl）与驱动模板匹配
# ---------------------------------------------------------------------------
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
        {"driving_multiplier": 0.80, "video_animation_region": "all"},
    )
    multiplier = float(profile["driving_multiplier"])
    if template_path is not None and template_path.suffix.lower() == ".pkl":
        return "all", multiplier
    return str(profile["video_animation_region"]), multiplier


def _build_single_anime_template(np_mod: Any, motion: str) -> dict[str, Any]:
    """构建单个兼容人类版 LivePortrait 管线的 75 帧 25 FPS `.pkl` 运动模板。"""
    n_frames = 75
    output_fps = 25

    def _raw_pose_and_exp(u: float) -> tuple[float, float, float, float, Any]:
        exp = np_mod.zeros((1, 21, 3), dtype=np_mod.float32)
        pitch = 0.0
        yaw = 0.0
        roll = 0.0
        t_y = 0.0

        if motion == "wink":
            w_left = 24.0 * _smooth_bump(u, 0.45, 0.24)
            exp[0, 11, 1] += w_left * 0.001
            exp[0, 13, 1] += w_left * -0.0003
            exp[0, 3, 1] += w_left * -0.00025
            tilt = _smooth_bump(u, 0.45, 0.30)
            roll = 2.2 * tilt
            yaw = -1.8 * tilt
            pitch = 0.8 * math.sin(2.0 * math.pi * u)
            t_y = 0.003 * math.sin(2.0 * math.pi * u)
        elif motion == "blink":
            w = 22.0 * _smooth_bump(u, 0.35, 0.11) + 18.0 * _smooth_bump(u, 0.72, 0.10)
            exp[0, 11, 1] += w * 0.001
            exp[0, 13, 1] += w * -0.0003
            exp[0, 15, 1] += w * 0.001
            exp[0, 16, 1] += w * -0.0003
            pitch = 1.0 * math.sin(2.0 * math.pi * u)
            roll = 0.8 * math.sin(2.0 * math.pi * u)
            t_y = 0.004 * math.sin(2.0 * math.pi * u)
        elif motion == "idle":
            w = 20.0 * _smooth_bump(u, 0.55, 0.10)
            exp[0, 11, 1] += w * 0.001
            exp[0, 13, 1] += w * -0.0003
            exp[0, 15, 1] += w * 0.001
            exp[0, 16, 1] += w * -0.0003
            pitch = 1.4 * math.sin(2.0 * math.pi * u)
            yaw = 2.4 * math.sin(2.0 * math.pi * u)
            roll = 1.4 * math.sin(4.0 * math.pi * u)
            t_y = 0.005 * math.sin(2.0 * math.pi * u)
        elif motion == "nod":
            nod_w = _smooth_bump(u, 0.30, 0.16) + 0.85 * _smooth_bump(u, 0.68, 0.16)
            pitch = 5.5 * nod_w
            roll = 0.6 * math.sin(2.0 * math.pi * u)
            t_y = -0.005 * nod_w
            w = 18.0 * _smooth_bump(u, 0.50, 0.10)
            exp[0, 11, 1] += w * 0.001
            exp[0, 13, 1] += w * -0.0003
            exp[0, 15, 1] += w * 0.001
            exp[0, 16, 1] += w * -0.0003
        elif motion == "smile":
            # 严格遵循 LivePortrait 官方 gradio_pipeline.py update_delta_new_smile 系数
            s = 0.50 * _smooth_bump(u, 0.50, 0.38)
            exp[0, 20, 1] += s * -0.001
            exp[0, 14, 1] += s * -0.002
            exp[0, 17, 1] += s * 0.0065
            exp[0, 17, 2] += s * 0.003
            exp[0, 13, 1] += s * -0.00275
            exp[0, 16, 1] += s * -0.00275
            exp[0, 3, 1] += s * -0.0035
            exp[0, 7, 1] += s * -0.0035
            w = 12.0 * _smooth_bump(u, 0.48, 0.09)
            exp[0, 11, 1] += w * 0.001
            exp[0, 13, 1] += w * -0.0003
            exp[0, 15, 1] += w * 0.001
            exp[0, 16, 1] += w * -0.0003
            roll = 1.8 * _smooth_bump(u, 0.50, 0.35)
            pitch = 0.8 * math.sin(2.0 * math.pi * u)
            t_y = 0.003 * math.sin(2.0 * math.pi * u)
        else:
            raise InferenceFailedError(f"Unsupported anime motion template: {motion!r}.")

        if motion != "smile":
            for lip_idx in ANIME_LIP_KP_INDICES:
                exp[0, lip_idx, :] = 0.0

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
    except Exception:
        pass


def default_unassign() -> None:
    """调用 Google Colab `runtime.unassign()` 自动释放 GPU 省 CU。"""
    from google.colab import runtime  # type: ignore[import-not-found]

    runtime.unassign()


# ---------------------------------------------------------------------------
# 推理引擎契约与默认 LivePortrait CLI 适配器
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
        self._engine: LivePortraitEngineProtocol = engine or LivePortraitCliEngine(
            config.drive_root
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
