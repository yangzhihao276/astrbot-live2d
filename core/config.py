"""插件配置加载、校验与脱敏序列化（Wave 1）。

职责说明：
- 与根目录 `_conf_schema.json` 的 17 个配置项保持一一对应。
- 严格校验类型（拒绝将 `bool` 误作 `int`）、回环监听地址、端口范围、URL 合法性、
  分辨率上下限、4C4G FFmpeg 线程红线（`1..2`）与限流参数。
- 提供脱敏 `__repr__` 与 `to_safe_dict()`，确保 `worker_token` 绝不出现在日志或状态回显中。
"""

from __future__ import annotations

import ipaddress
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

__all__ = ["PluginConfig"]

_VALID_OUTPUT_FORMATS = frozenset({"mp4", "gif"})
_MIN_IMAGE_SIDE = 64
_MAX_IMAGE_SIDE = 2048
_MIN_FFMPEG_THREADS = 1
_MAX_FFMPEG_THREADS = 2
_MIN_MOTION_STRENGTH = 0.4
_MAX_MOTION_STRENGTH = 2.0
_MASKED_SECRET = "***"


def _require_bool(field_name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"Config '{field_name}' must be a boolean, got {type(value).__name__}.")
    return value


def _require_int(field_name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Config '{field_name}' must be an integer, got {type(value).__name__}.")
    return value


def _require_finite_float(field_name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"Config '{field_name}' must be a float, got {type(value).__name__}.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"Config '{field_name}' must be a finite number, got {value!r}.")
    return result


def _require_str(field_name: str, value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError(f"Config '{field_name}' must be a string, got {type(value).__name__}.")
    return value


def _validate_loopback_host(host: str) -> str:
    normalized = host.strip()
    if not normalized:
        raise ValueError("Config 'worker_bind_host' must not be empty.")
    if normalized.lower() == "localhost":
        return normalized.lower()
    try:
        ip = ipaddress.ip_address(normalized)
    except ValueError as exc:
        raise ValueError(
            f"Config 'worker_bind_host' must be a loopback address (e.g. 127.0.0.1, ::1, "
            f"localhost), got {host!r}."
        ) from exc
    if not ip.is_loopback:
        raise ValueError(
            f"Config 'worker_bind_host' must be a loopback address for security, got {host!r}."
        )
    return normalized


def _validate_public_base_url(raw_url: str) -> str:
    normalized = raw_url.strip().rstrip("/")
    if not normalized:
        return ""
    parsed = urlsplit(normalized)
    if parsed.scheme.lower() not in {"http", "https"}:
        raise ValueError(
            "Config 'public_base_url' must use http:// or https:// scheme when specified."
        )
    if not parsed.netloc or not parsed.hostname:
        raise ValueError("Config 'public_base_url' must include a valid host.")
    if parsed.query or parsed.fragment:
        raise ValueError("Config 'public_base_url' must not contain query parameters or fragments.")
    return normalized


@dataclass(slots=True, repr=False)
class PluginConfig:
    """`astrbot-live2d` 运行时配置模型（对应 `_conf_schema.json` 全部 17 项字段）。"""

    worker_bind_host: str = "127.0.0.1"
    worker_bind_port: int = 6190
    public_base_url: str = ""
    worker_token: str = ""
    heartbeat_timeout_sec: int = 30
    gpu_task_timeout_sec: int = 90
    enable_local_fallback: bool = True
    local_enable_matting: bool = False
    local_motion_strength: float = 1.0
    local_enable_atmosphere: bool = True
    default_output_format: str = "mp4"
    max_image_side: int = 720
    ffmpeg_threads: int = 2
    user_cooldown_sec: int = 30
    daily_limit_per_user: int = 10
    temp_file_ttl_sec: int = 1800
    enable_llm_tool: bool = False

    def __post_init__(self) -> None:
        self.worker_bind_host = _validate_loopback_host(
            _require_str("worker_bind_host", self.worker_bind_host)
        )

        port = _require_int("worker_bind_port", self.worker_bind_port)
        if not (1 <= port <= 65535):
            raise ValueError(f"Config 'worker_bind_port' must be in 1..65535, got {port}.")
        self.worker_bind_port = port

        self.public_base_url = _validate_public_base_url(
            _require_str("public_base_url", self.public_base_url)
        )
        self.worker_token = _require_str("worker_token", self.worker_token)

        hb_timeout = _require_int("heartbeat_timeout_sec", self.heartbeat_timeout_sec)
        if hb_timeout <= 0:
            raise ValueError(
                f"Config 'heartbeat_timeout_sec' must be > 0, got {hb_timeout}."
            )
        self.heartbeat_timeout_sec = hb_timeout

        gpu_timeout = _require_int("gpu_task_timeout_sec", self.gpu_task_timeout_sec)
        if gpu_timeout <= 0:
            raise ValueError(f"Config 'gpu_task_timeout_sec' must be > 0, got {gpu_timeout}.")
        self.gpu_task_timeout_sec = gpu_timeout

        self.enable_local_fallback = _require_bool(
            "enable_local_fallback", self.enable_local_fallback
        )
        self.local_enable_matting = _require_bool(
            "local_enable_matting", self.local_enable_matting
        )
        motion_strength = _require_finite_float(
            "local_motion_strength", self.local_motion_strength
        )
        if not (_MIN_MOTION_STRENGTH <= motion_strength <= _MAX_MOTION_STRENGTH):
            raise ValueError(
                f"Config 'local_motion_strength' must be in "
                f"{_MIN_MOTION_STRENGTH}..{_MAX_MOTION_STRENGTH}, got {motion_strength}."
            )
        self.local_motion_strength = motion_strength
        self.local_enable_atmosphere = _require_bool(
            "local_enable_atmosphere", self.local_enable_atmosphere
        )

        fmt = _require_str("default_output_format", self.default_output_format).strip().lower()
        if fmt not in _VALID_OUTPUT_FORMATS:
            raise ValueError(
                f"Config 'default_output_format' must be one of {sorted(_VALID_OUTPUT_FORMATS)}, "
                f"got {self.default_output_format!r}."
            )
        self.default_output_format = fmt

        max_side = _require_int("max_image_side", self.max_image_side)
        if not (_MIN_IMAGE_SIDE <= max_side <= _MAX_IMAGE_SIDE):
            raise ValueError(
                f"Config 'max_image_side' must be in {_MIN_IMAGE_SIDE}..{_MAX_IMAGE_SIDE}, "
                f"got {max_side}."
            )
        self.max_image_side = max_side

        threads = _require_int("ffmpeg_threads", self.ffmpeg_threads)
        if not (_MIN_FFMPEG_THREADS <= threads <= _MAX_FFMPEG_THREADS):
            raise ValueError(
                f"Config 'ffmpeg_threads' must be in {_MIN_FFMPEG_THREADS}..{_MAX_FFMPEG_THREADS} "
                f"for 4C4G safety, got {threads}."
            )
        self.ffmpeg_threads = threads

        cooldown = _require_int("user_cooldown_sec", self.user_cooldown_sec)
        if cooldown < 0:
            raise ValueError(f"Config 'user_cooldown_sec' must be >= 0, got {cooldown}.")
        self.user_cooldown_sec = cooldown

        daily_limit = _require_int("daily_limit_per_user", self.daily_limit_per_user)
        if daily_limit < 0:
            raise ValueError(f"Config 'daily_limit_per_user' must be >= 0, got {daily_limit}.")
        self.daily_limit_per_user = daily_limit

        ttl_sec = _require_int("temp_file_ttl_sec", self.temp_file_ttl_sec)
        if ttl_sec <= 0:
            raise ValueError(f"Config 'temp_file_ttl_sec' must be > 0, got {ttl_sec}.")
        self.temp_file_ttl_sec = ttl_sec

        self.enable_llm_tool = _require_bool("enable_llm_tool", self.enable_llm_tool)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | None) -> PluginConfig:
        """从 AstrBot 配置字典构造并严格校验 `PluginConfig`。"""
        if raw is None:
            return cls()
        if not isinstance(raw, Mapping):
            raise ValueError(
                f"Plugin configuration must be a mapping, got {type(raw).__name__}."
            )

        known_fields = (
            "worker_bind_host",
            "worker_bind_port",
            "public_base_url",
            "worker_token",
            "heartbeat_timeout_sec",
            "gpu_task_timeout_sec",
            "enable_local_fallback",
            "local_enable_matting",
            "local_motion_strength",
            "local_enable_atmosphere",
            "default_output_format",
            "max_image_side",
            "ffmpeg_threads",
            "user_cooldown_sec",
            "daily_limit_per_user",
            "temp_file_ttl_sec",
            "enable_llm_tool",
        )
        kwargs = {field: raw[field] for field in known_fields if field in raw}
        return cls(**kwargs)

    def to_safe_dict(self) -> dict[str, Any]:
        """导出脱敏配置字典，`worker_token` 非空时固定掩码为 `'***'`。"""
        return {
            "worker_bind_host": self.worker_bind_host,
            "worker_bind_port": self.worker_bind_port,
            "public_base_url": self.public_base_url,
            "worker_token": _MASKED_SECRET if self.worker_token else "",
            "heartbeat_timeout_sec": self.heartbeat_timeout_sec,
            "gpu_task_timeout_sec": self.gpu_task_timeout_sec,
            "enable_local_fallback": self.enable_local_fallback,
            "local_enable_matting": self.local_enable_matting,
            "local_motion_strength": self.local_motion_strength,
            "local_enable_atmosphere": self.local_enable_atmosphere,
            "default_output_format": self.default_output_format,
            "max_image_side": self.max_image_side,
            "ffmpeg_threads": self.ffmpeg_threads,
            "user_cooldown_sec": self.user_cooldown_sec,
            "daily_limit_per_user": self.daily_limit_per_user,
            "temp_file_ttl_sec": self.temp_file_ttl_sec,
            "enable_llm_tool": self.enable_llm_tool,
        }

    def __repr__(self) -> str:
        safe_items = ", ".join(f"{k}={v!r}" for k, v in self.to_safe_dict().items())
        return f"PluginConfig({safe_items})"
