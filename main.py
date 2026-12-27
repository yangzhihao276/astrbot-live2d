"""AstrBot v4.30+ 图片转 Live2D 插件入口薄壳（Wave 3）。

职责边界：
- 仅作为 AstrBot 插件适配薄壳：加载 `PluginConfig`、管理 `WorkerHttpServer`（默认回环
  `127.0.0.1:6190`）与 `TempStorageCleaner` 异步生命周期、解析 `/l2d` 指令组与可选
  LLM Tool、从聊天事件按优先级提取图片，并按平台特性（`qq_official` 签名 HTTPS 直链
  vs 通用平台本地文件）回复媒体消息。
- 所有队列调度、HTTP 反向连接协议、本地 CPU 2.5D 渲染与媒体处理均解耦至 `core/`，
  并保留 `try ... except ImportError` 离线降级占位，确保未安装 `astrbot` 时亦可安全导入
  并执行完整离线 Mock 单测。
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import inspect
import logging
import math
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from urllib.request import url2pathname

import aiohttp

if __package__:
    from .core.anime_detector import resolve_models_dir
    from .core.config import PluginConfig
    from .core.local_engine import Local25DEngine, LocalRenderOptions
    from .core.media_utils import (
        MAX_UPLOAD_BYTES,
        FFmpegEncodingError,
        FFmpegNotFoundError,
        ImageValidationError,
        MediaProcessor,
        MediaSigner,
        TempStorageCleaner,
    )
    from .core.models import EngineKind, MotionPreset, OutputFormat, RenderResult, WorkerErrorCode
    from .core.queue_manager import (
        CooldownActiveError,
        GpuUnavailableError,
        QueueManager,
        QuotaExceededError,
        TaskExecutionError,
    )
    from .core.worker_server import WorkerHttpServer
else:
    from core.anime_detector import resolve_models_dir
    from core.config import PluginConfig
    from core.local_engine import Local25DEngine, LocalRenderOptions
    from core.media_utils import (
        MAX_UPLOAD_BYTES,
        FFmpegEncodingError,
        FFmpegNotFoundError,
        ImageValidationError,
        MediaProcessor,
        MediaSigner,
        TempStorageCleaner,
    )
    from core.models import EngineKind, MotionPreset, OutputFormat, RenderResult, WorkerErrorCode
    from core.queue_manager import (
        CooldownActiveError,
        GpuUnavailableError,
        QueueManager,
        QuotaExceededError,
        TaskExecutionError,
    )
    from core.worker_server import WorkerHttpServer

try:
    from astrbot.api import logger as astrbot_logger
    from astrbot.api.event import AstrMessageEvent, MessageChain, filter
    from astrbot.api.message_components import Image, Plain, Reply, Video
    from astrbot.api.star import Context, Star, register

    try:
        from astrbot.api.star import StarTools
    except ImportError:  # 兼容无 StarTools 的 AstrBot 版本
        StarTools = None  # type: ignore[misc, assignment]
except ImportError:  # 允许在离线开发/单测环境中安全导入本文件而不依赖 astrbot
    astrbot_logger = logging.getLogger("astrbot_live2d")
    AstrMessageEvent = Any  # type: ignore[misc, assignment]
    Context = Any  # type: ignore[misc, assignment]
    StarTools = None  # type: ignore[misc, assignment]

    class Star:  # type: ignore[no-redef]
        """离线模式下的 Star 基类占位。"""

        def __init__(self, context: Any = None, config: dict[str, Any] | None = None) -> None:
            self.context = context
            self.config = config or {}

    def register(*args: Any, **kwargs: Any):  # type: ignore[no-redef]
        """离线模式下的插件注册装饰器占位。"""

        def _decorator(cls: type) -> type:
            return cls

        return _decorator

    class _OfflineFilter:
        """离线模式下的 AstrBot event.filter 装饰器占位。"""

        @staticmethod
        def command(*args: Any, **kwargs: Any):
            def _decorator(func: Callable[..., Any]) -> Callable[..., Any]:
                return func

            return _decorator

        @staticmethod
        def llm_tool(*args: Any, **kwargs: Any):
            def _decorator(func: Callable[..., Any]) -> Callable[..., Any]:
                return func

            return _decorator

        @staticmethod
        def on_astrbot_loaded(*args: Any, **kwargs: Any):
            def _decorator(func: Callable[..., Any]) -> Callable[..., Any]:
                return func

            return _decorator

    filter = _OfflineFilter()  # type: ignore[no-redef]

    @dataclass
    class Plain:  # type: ignore[no-redef]
        """离线模式下的 Plain 文本消息组件占位。"""

        text: str

    @dataclass
    class Image:  # type: ignore[no-redef]
        """离线模式下的 Image 消息组件占位。"""

        file: str | None = None
        path: str | None = None
        url: str | None = None

        @classmethod
        def fromURL(cls, url: str) -> Image:  # noqa: N802
            return cls(file=url, url=url)

        @classmethod
        def fromFileSystem(cls, path: str | Path) -> Image:  # noqa: N802
            path_str = str(path)
            return cls(file=path_str, path=path_str)

    @dataclass
    class Video:  # type: ignore[no-redef]
        """离线模式下的 Video 消息组件占位。"""

        file: str | None = None
        path: str | None = None
        url: str | None = None

        @classmethod
        def fromURL(cls, url: str) -> Video:  # noqa: N802
            return cls(file=url, url=url)

        @classmethod
        def fromFileSystem(cls, path: str | Path) -> Video:  # noqa: N802
            path_str = str(path)
            return cls(file=path_str, path=path_str)

    @dataclass
    class Reply:  # type: ignore[no-redef]
        """离线模式下的 Reply 引用消息组件占位。"""

        id: Any = None
        chain: list[Any] | None = None
        sender_id: Any = None

    @dataclass
    class MessageChain:  # type: ignore[no-redef]
        """离线模式下的 MessageChain 消息链占位。"""

        chain: list[Any] = field(default_factory=list)


__all__ = [
    "IMAGE_DOWNLOAD_TIMEOUT_SEC",
    "LLM_TOOL_NAME",
    "Live2DPlugin",
    "MAX_DOWNLOAD_BYTES",
    "MessageChain",
    "ParsedL2DCommand",
    "parse_l2d_args",
]

LLM_TOOL_NAME = "generate_live2d"
MAX_DOWNLOAD_BYTES = MAX_UPLOAD_BYTES
IMAGE_DOWNLOAD_TIMEOUT_SEC = 15.0
_MAX_SIGNED_URL_TTL_SEC = 1800
_DOWNLOAD_CHUNK_SIZE = 65536
_QQ_OFFICIAL_PLATFORMS = frozenset({"qq_official", "qq_official_webhook"})
_VALID_MOTIONS = frozenset(m.value for m in MotionPreset)
_VALID_FORMATS = frozenset(f.value for f in OutputFormat)
_CMD_PREFIX_RE = re.compile(r"^/?l2d(?:@\S+)?(?:\s+(.*))?$", re.IGNORECASE | re.DOTALL)

_USAGE_TEXT = (
    "用法：\n"
    "- /l2d [动作] [gif|mp4]：生成 Live2D 动效（优先 Colab GPU，离线自动降级本地 2.5D）\n"
    "- /l2d local [动作] [gif|mp4]：强制使用本地 2.5D 引擎生成\n"
    "- /l2d status：查看引擎状态与个人配额\n"
    "- /l2d help：查看本帮助\n"
    "可选动作：idle、blink、smile、nod、wink（动作与格式顺序可互换）\n"
    "提示：请随指令附带图片，或引用/回复包含图片的消息。"
)

_NO_IMAGE_TEXT = (
    "未在当前消息或引用消息中找到图片。请随 /l2d 指令附带图片，或引用包含图片的消息后再试。"
)

_FALLBACK_REASON_TEXT: dict[str, str] = {
    "worker_offline": "GPU 节点当前离线，已自动切换本地 2.5D 引擎生成。",
    "heartbeat_timeout": "GPU 节点心跳超时，已自动切换本地 2.5D 引擎生成。",
    "worker_draining": "GPU 节点正在回收休眠，已自动切换本地 2.5D 引擎生成。",
    WorkerErrorCode.NO_FACE_DETECTED.value: "未检测到清晰正脸，已自动切换本地 2.5D 引擎生成。",
    WorkerErrorCode.GPU_OOM.value: "GPU 显存不足，已自动切换本地 2.5D 引擎生成。",
    "gpu_task_timeout": "GPU 渲染超时，已自动切换本地 2.5D 引擎生成。",
    "gpu_queue_timeout": "GPU 排队超时，已自动切换本地 2.5D 引擎生成。",
    WorkerErrorCode.INFERENCE_FAILED.value: "GPU 推理异常，已自动切换本地 2.5D 引擎生成。",
}

_DATA_URI_B64_RE = re.compile(r"^data:image/[a-zA-Z0-9.+-]+;base64,(.+)$", re.DOTALL)


@dataclass(slots=True, frozen=True)
class ParsedL2DCommand:
    """`/l2d` 指令解析结果。"""

    action: str
    motion: MotionPreset = MotionPreset.IDLE
    output_format: OutputFormat = OutputFormat.MP4
    force_local: bool = False


def parse_l2d_args(raw_args: str, default_format: str = "mp4") -> ParsedL2DCommand:
    """纯函数：解析 `/l2d` 参数字符串并返回结构化命令对象。"""
    if not isinstance(raw_args, str):
        raise ValueError("指令参数必须是文本。")
    try:
        resolved_default_fmt = OutputFormat(default_format.strip().lower())
    except ValueError as exc:
        raise ValueError(f"不支持的默认输出格式：{default_format!r}。") from exc

    tokens = raw_args.strip().lower().split()
    if not tokens:
        return ParsedL2DCommand(
            action="render",
            motion=MotionPreset.IDLE,
            output_format=resolved_default_fmt,
            force_local=False,
        )

    if len(tokens) == 1 and tokens[0] == "status":
        return ParsedL2DCommand(
            action="status",
            motion=MotionPreset.IDLE,
            output_format=resolved_default_fmt,
            force_local=False,
        )
    if len(tokens) == 1 and tokens[0] == "help":
        return ParsedL2DCommand(
            action="help",
            motion=MotionPreset.IDLE,
            output_format=resolved_default_fmt,
            force_local=False,
        )
    if "status" in tokens or "help" in tokens:
        raise ValueError("status 与 help 必须单独使用，不能与其他参数混用。")

    force_local = False
    motion: MotionPreset | None = None
    output_format: OutputFormat | None = None

    for token in tokens:
        if token == "local":
            if force_local:
                raise ValueError("参数冲突：重复指定了 local。")
            force_local = True
        elif token in _VALID_MOTIONS:
            if motion is not None:
                raise ValueError(f"参数冲突：重复指定了动作（{motion.value} 与 {token}）。")
            motion = MotionPreset(token)
        elif token in _VALID_FORMATS:
            if output_format is not None:
                raise ValueError(
                    f"参数冲突：重复指定了输出格式（{output_format.value} 与 {token}）。"
                )
            output_format = OutputFormat(token)
        else:
            raise ValueError(f"未知参数：{token!r}。")

    return ParsedL2DCommand(
        action="render",
        motion=motion or MotionPreset.IDLE,
        output_format=output_format or resolved_default_fmt,
        force_local=force_local,
    )


def _extract_command_args(event: Any) -> str:
    raw = ""
    get_msg_str = getattr(event, "get_message_str", None)
    if callable(get_msg_str):
        val = get_msg_str()
        if isinstance(val, str):
            raw = val
    if not raw:
        attr_val = getattr(event, "message_str", "")
        if isinstance(attr_val, str):
            raw = attr_val
    stripped = raw.strip()
    match = _CMD_PREFIX_RE.match(stripped)
    if match is not None:
        return (match.group(1) or "").strip()
    return stripped


def _extract_event_messages(event: Any) -> list[Any]:
    get_messages = getattr(event, "get_messages", None)
    if callable(get_messages):
        msgs = get_messages()
        if msgs is not None:
            return list(msgs)
    message_obj = getattr(event, "message_obj", None)
    if message_obj is not None:
        chain = getattr(message_obj, "message", None)
        if chain is not None:
            return list(chain)
    return []


def _get_sender_id(event: Any) -> str:
    getter = getattr(event, "get_sender_id", None)
    if callable(getter):
        value = getter()
        if value is not None and str(value).strip():
            return str(value).strip()
    return "unknown"


def _get_platform_name(event: Any) -> str:
    getter = getattr(event, "get_platform_name", None)
    if callable(getter):
        value = getter()
        if isinstance(value, str):
            return value.strip().lower()
    return ""


def _read_local_file_limited(path: Path, max_bytes: int = MAX_DOWNLOAD_BYTES) -> bytes:
    if not path.is_file():
        raise ImageValidationError("图片文件不存在。")
    size = path.stat().st_size
    if size <= 0:
        raise ImageValidationError("图片文件为空。")
    if size > max_bytes:
        raise ImageValidationError(
            f"图片文件超过大小限制（最大 {max_bytes // (1024 * 1024)} MiB）。"
        )
    with path.open("rb") as fp:
        data = fp.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ImageValidationError(
            f"图片文件超过大小限制（最大 {max_bytes // (1024 * 1024)} MiB）。"
        )
    return data


def _decode_base64_image(b64_text: str, max_bytes: int = MAX_DOWNLOAD_BYTES) -> bytes:
    cleaned = "".join(b64_text.split())
    if not cleaned:
        raise ImageValidationError("图片 Base64 数据为空。")
    if (len(cleaned) * 3) // 4 > max_bytes + 3:
        raise ImageValidationError(
            f"图片数据超过大小限制（最大 {max_bytes // (1024 * 1024)} MiB）。"
        )
    try:
        data = base64.b64decode(cleaned, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ImageValidationError("图片 Base64 数据格式无效。") from exc
    if not data:
        raise ImageValidationError("图片 Base64 数据为空。")
    if len(data) > max_bytes:
        raise ImageValidationError(
            f"图片数据超过大小限制（最大 {max_bytes // (1024 * 1024)} MiB）。"
        )
    return data


def _file_uri_to_path(uri: str) -> Path:
    parsed = urlsplit(uri)
    raw_path = url2pathname(parsed.path)
    if parsed.netloc and parsed.netloc.lower() != "localhost":
        raw_path = f"//{parsed.netloc}{raw_path}"
    return Path(raw_path)


def _component_uses_remote_url(comp: Any) -> bool:
    """判断媒体组件是否携带远程 HTTP(S) URL（兼容 AstrBot v4 仅写入 `.file` 的行为）。"""
    if not isinstance(comp, Image | Video):
        return False
    for attr in ("url", "file"):
        value = getattr(comp, attr, None)
        if isinstance(value, str) and value.strip().lower().startswith(("http://", "https://")):
            return True
    return False


def _format_fallback_notice(reason: str) -> str:
    return _FALLBACK_REASON_TEXT.get(reason, "已自动切换本地 2.5D 引擎生成。")


def _resolve_default_storage_dir(storage_dir: Path | str | None) -> Path:
    if storage_dir is not None:
        return Path(storage_dir)
    if StarTools is not None:
        getter = getattr(StarTools, "get_data_dir", None)
        if callable(getter):
            try:
                data_dir = getter()
                if data_dir:
                    return Path(data_dir)
            except Exception as exc:
                astrbot_logger.warning(
                    "Failed to resolve plugin data dir via StarTools, falling back to tmp/: %s",
                    exc,
                )
    return Path(__file__).resolve().parent / "tmp"


@register(
    "astrbot_plugin_live2d",
    "yangzhihao276",
    "图片转 Live2D 动效插件（Colab Pro LivePortrait 主引擎 + 4C4G 本地 2.5D 自动降级）",
    "0.1.0",
    "https://github.com/yangzhihao276/astrbot-live2d",
)
class Live2DPlugin(Star):
    """AstrBot Live2D 插件主类。"""

    def __init__(
        self,
        context: Context,
        config: dict[str, Any] | None = None,
        *,
        storage_dir: Path | str | None = None,
        local_engine: Any = None,
        image_fetcher: Callable[[str], Awaitable[bytes]] | None = None,
    ) -> None:
        super().__init__(context)
        self.raw_config: dict[str, Any] = dict(config) if config is not None else {}
        self.plugin_config = PluginConfig.from_dict(config)
        self._storage_dir = _resolve_default_storage_dir(storage_dir)

        self.storage = TempStorageCleaner(
            self._storage_dir,
            ttl_sec=self.plugin_config.temp_file_ttl_sec,
        )
        self.media_signer = MediaSigner(self.plugin_config.worker_token)
        self.media_processor = MediaProcessor(
            max_image_side=self.plugin_config.max_image_side,
            ffmpeg_threads=self.plugin_config.ffmpeg_threads,
        )
        self._models_dir = self._storage_dir / "models"
        self.local_engine = (
            local_engine
            if local_engine is not None
            else Local25DEngine(
                media_processor=self.media_processor,
                default_options=LocalRenderOptions(
                    max_image_side=self.plugin_config.max_image_side,
                    enable_matting=self.plugin_config.local_enable_matting,
                    motion_strength=self.plugin_config.local_motion_strength,
                    enable_atmosphere=self.plugin_config.local_enable_atmosphere,
                    ffmpeg_threads=self.plugin_config.ffmpeg_threads,
                    models_dir=self._models_dir,
                ),
            )
        )
        astrbot_logger.info(
            "Local 2.5D engine initialized (anime_models_ready=%s).",
            resolve_models_dir(self._models_dir) is not None,
        )
        self.queue_manager = QueueManager(
            self.plugin_config,
            self.storage,
            local_engine=self.local_engine,
            media_processor=self.media_processor,
        )
        self.worker_server = WorkerHttpServer(
            self.plugin_config,
            self.queue_manager,
            self.media_signer,
            self.storage,
        )
        self._image_fetcher = image_fetcher
        self._lifecycle_lock = asyncio.Lock()
        self._started = False
        self._llm_tool_enabled = self.plugin_config.enable_llm_tool
        self._sync_llm_tool_state()

    @property
    def llm_tool_enabled(self) -> bool:
        """只读属性：当前配置下 LLM Tool 是否处于启用状态。"""
        return self._llm_tool_enabled

    def _sync_llm_tool_state(self) -> None:
        if self._llm_tool_enabled:
            return
        ctx = self.context
        if ctx is None:
            return
        deactivate = getattr(ctx, "deactivate_llm_tool", None)
        if callable(deactivate):
            try:
                deactivate(LLM_TOOL_NAME)
            except Exception as exc:
                astrbot_logger.debug("deactivate_llm_tool(%s) skipped: %s", LLM_TOOL_NAME, exc)
            return
        get_manager = getattr(ctx, "get_llm_tool_manager", None)
        if callable(get_manager):
            try:
                manager = get_manager()
                remove_func = getattr(manager, "remove_func", None)
                if callable(remove_func):
                    remove_func(LLM_TOOL_NAME)
            except Exception as exc:
                astrbot_logger.debug(
                    "get_llm_tool_manager().remove_func(%s) skipped: %s",
                    LLM_TOOL_NAME,
                    exc,
                )

    async def _sync_llm_tool_state_async(self) -> None:
        ctx = self.context
        if ctx is None:
            return
        if not self.plugin_config.enable_llm_tool:
            deactivate_async = getattr(ctx, "deactivate_llm_tool_async", None)
            if callable(deactivate_async):
                try:
                    await deactivate_async(LLM_TOOL_NAME)
                except Exception as exc:
                    astrbot_logger.debug(
                        "deactivate_llm_tool_async(%s) skipped: %s",
                        LLM_TOOL_NAME,
                        exc,
                    )
                return
            self._sync_llm_tool_state()
            return

        activate_async = getattr(ctx, "activate_llm_tool_async", None)
        if callable(activate_async):
            try:
                await activate_async(LLM_TOOL_NAME)
            except Exception as exc:
                astrbot_logger.debug(
                    "activate_llm_tool_async(%s) skipped: %s",
                    LLM_TOOL_NAME,
                    exc,
                )
            return

        activate = getattr(ctx, "activate_llm_tool", None)
        if callable(activate):
            try:
                activate(LLM_TOOL_NAME)
            except Exception as exc:
                astrbot_logger.debug("activate_llm_tool(%s) skipped: %s", LLM_TOOL_NAME, exc)

    def _sanitize_text(self, text: str) -> str:
        token = self.plugin_config.worker_token
        if token and token in text:
            return text.replace(token, "***")
        return text

    # ------------------------------------------------------------------
    # 异步生命周期管理
    # ------------------------------------------------------------------
    async def start_services(self) -> None:
        """幂等启动本机回环 HTTP 服务与后台临时文件清理协程。"""
        async with self._lifecycle_lock:
            if self._started:
                return
            await self.worker_server.start()
            try:
                self.storage.start()
            except Exception:
                await self.worker_server.stop()
                raise
            self._started = True

    async def initialize(self) -> None:
        """AstrBot 异步初始化钩子。"""
        await self.start_services()
        await self._sync_llm_tool_state_async()

    @filter.on_astrbot_loaded()
    async def on_astrbot_loaded(self) -> None:
        """AstrBot 全量加载完成钩子（与 `initialize` 共用幂等启动逻辑）。"""
        await self.start_services()
        await self._sync_llm_tool_state_async()

    async def terminate(self) -> None:
        """插件卸载时的幂等优雅停机钩子。"""
        async with self._lifecycle_lock:
            self._started = False
            try:
                await self.queue_manager.close()
            finally:
                try:
                    await self.worker_server.stop()
                finally:
                    await self.storage.stop()

    # ------------------------------------------------------------------
    # 图片提取与安全加载
    # ------------------------------------------------------------------
    async def _fetch_url_bytes(self, url: str) -> bytes:
        if self._image_fetcher is not None:
            try:
                data = await self._image_fetcher(url)
            except ImageValidationError:
                raise
            except Exception as exc:
                raise ImageValidationError("下载图片失败，请确认图片链接可访问。") from exc
            if not isinstance(data, bytes | bytearray) or len(data) == 0:
                raise ImageValidationError("下载到的图片数据为空。")
            if len(data) > MAX_DOWNLOAD_BYTES:
                raise ImageValidationError(
                    f"图片超过大小限制（最大 {MAX_DOWNLOAD_BYTES // (1024 * 1024)} MiB）。"
                )
            return bytes(data)

        timeout = aiohttp.ClientTimeout(total=IMAGE_DOWNLOAD_TIMEOUT_SEC)
        try:
            async with (
                aiohttp.ClientSession(timeout=timeout) as session,
                session.get(url) as resp,
            ):
                if resp.status != 200:
                    raise ImageValidationError(f"下载图片失败（HTTP {resp.status}）。")
                if resp.content_length is not None and resp.content_length > MAX_DOWNLOAD_BYTES:
                    raise ImageValidationError(
                        f"图片超过大小限制（最大 {MAX_DOWNLOAD_BYTES // (1024 * 1024)} MiB）。"
                    )
                chunks: list[bytes] = []
                total = 0
                async for chunk in resp.content.iter_chunked(_DOWNLOAD_CHUNK_SIZE):
                    total += len(chunk)
                    if total > MAX_DOWNLOAD_BYTES:
                        raise ImageValidationError(
                            f"图片超过大小限制（最大 {MAX_DOWNLOAD_BYTES // (1024 * 1024)} MiB）。"
                        )
                    chunks.append(chunk)
        except ImageValidationError:
            raise
        except (aiohttp.ClientError, TimeoutError, OSError) as exc:
            raise ImageValidationError("下载图片超时或网络异常，请稍后重试。") from exc

        payload = b"".join(chunks)
        if not payload:
            raise ImageValidationError("下载到的图片数据为空。")
        return payload

    async def _load_image_from_component(self, component: Any) -> bytes | None:
        candidates: list[str] = []
        for attr in ("file", "path", "url"):
            raw = getattr(component, attr, None)
            if isinstance(raw, str):
                cleaned = raw.strip()
                if cleaned and cleaned not in candidates:
                    candidates.append(cleaned)

        last_error: ImageValidationError | None = None
        for candidate in candidates:
            lower = candidate.lower()
            try:
                if lower.startswith("base64://"):
                    return await asyncio.to_thread(_decode_base64_image, candidate[9:])
                match = _DATA_URI_B64_RE.match(candidate)
                if match is not None:
                    return await asyncio.to_thread(_decode_base64_image, match.group(1))
                if lower.startswith(("http://", "https://")):
                    return await self._fetch_url_bytes(candidate)
                if lower.startswith("file://"):
                    local_path = _file_uri_to_path(candidate)
                    return await asyncio.to_thread(_read_local_file_limited, local_path)

                candidate_path = Path(candidate)
                if await asyncio.to_thread(candidate_path.is_file):
                    return await asyncio.to_thread(_read_local_file_limited, candidate_path)
            except ImageValidationError as exc:
                last_error = exc
                continue

        convert_fn = getattr(component, "convert_to_file_path", None)
        if callable(convert_fn):
            try:
                converted = convert_fn()
                if inspect.isawaitable(converted):
                    converted = await converted
                if isinstance(converted, str | Path) and str(converted).strip():
                    converted_path = Path(str(converted).strip())
                    return await asyncio.to_thread(_read_local_file_limited, converted_path)
            except ImageValidationError as exc:
                last_error = exc
            except Exception as exc:
                astrbot_logger.debug("Image.convert_to_file_path() fallback failed: %s", exc)

        if last_error is not None:
            raise last_error
        return None

    async def extract_event_image(self, event: Any) -> bytes | None:
        """按契约优先级提取图片：当前消息附图 > 引用/回复消息中的图片。"""
        messages = _extract_event_messages(event)

        # 1. 优先检查当前消息直附的 Image 组件
        for comp in messages:
            if isinstance(comp, Image):
                data = await self._load_image_from_component(comp)
                if data is not None:
                    return data

        # 2. 其次检查引用/回复消息 Reply.chain 中的 Image 组件
        for comp in messages:
            if isinstance(comp, Reply):
                reply_chain = getattr(comp, "chain", None) or []
                for sub_comp in reply_chain:
                    if isinstance(sub_comp, Image):
                        data = await self._load_image_from_component(sub_comp)
                        if data is not None:
                            return data

        return None

    # ------------------------------------------------------------------
    # 状态展示、错误映射与多平台媒体下发
    # ------------------------------------------------------------------
    def format_status_text(self, user_id: str) -> str:
        """生成不含任何敏感凭据的 `/l2d status` 中文状态文本。"""
        snapshot = self.queue_manager.get_status_snapshot(user_id=user_id)
        worker_online = bool(snapshot.get("worker_online", False))
        heartbeat = snapshot.get("heartbeat")

        lines = [
            "Live2D 引擎状态：",
            f"- Colab GPU 节点：{'在线' if worker_online else '离线'}",
        ]
        if isinstance(heartbeat, dict):
            gpu_name = heartbeat.get("gpu_name", "unknown")
            vram_free_mb = heartbeat.get("vram_free_mb", 0)
            age_sec = heartbeat.get("age_sec", 0.0)
            hb_status = heartbeat.get("status", "unknown")
            lines.append(f"- GPU 型号与显存：{gpu_name}（剩余 {vram_free_mb} MB）")
            lines.append(f"- 最近心跳：{age_sec:.1f}s 前（状态：{hb_status}）")
        else:
            lines.append("- 最近心跳：暂无")

        lines.extend(
            [
                f"- 队列深度：{snapshot.get('queue_depth', 0)}（"
                f"在途 GPU 任务：{snapshot.get('in_flight_gpu_tasks', 0)}）",
                f"- 本地 2.5D 降级："
                f"{'已启用' if snapshot.get('local_fallback_enabled') else '已关闭'}"
                f"（{'渲染中' if snapshot.get('local_engine_busy') else '空闲'}）",
                f"- 默认输出格式：{str(snapshot.get('default_output_format', 'mp4')).upper()}",
            ]
        )

        user_info = snapshot.get("user")
        if isinstance(user_info, dict):
            cooldown_rem = float(user_info.get("cooldown_remaining_sec", 0.0))
            daily_used = int(user_info.get("daily_used", 0))
            daily_limit = int(user_info.get("daily_limit", 0))
            daily_remaining = user_info.get("daily_remaining")
            cooldown_text = f"{cooldown_rem:.1f}s" if cooldown_rem > 0 else "无"
            quota_text = (
                f"已用 {daily_used} 次（不限）"
                if daily_limit == 0
                else f"已用 {daily_used}/{daily_limit}，剩余 {daily_remaining} 次"
            )
            lines.append(f"- 你的冷却剩余：{cooldown_text}")
            lines.append(f"- 你的当日配额：{quota_text}")

        return self._sanitize_text("\n".join(lines))

    def _build_signed_media_url(self, result: RenderResult) -> str | None:
        base_url = self.plugin_config.public_base_url
        if not base_url or not self.media_signer.is_configured:
            return None
        ttl_sec = min(self.plugin_config.temp_file_ttl_sec, _MAX_SIGNED_URL_TTL_SEC)
        return self.media_signer.build_signed_url(
            base_url,
            result.media_id,
            ttl_sec=ttl_sec,
            now=self.queue_manager.now(),
        )

    def _build_media_components(self, result: RenderResult, platform_name: str) -> list[Any]:
        components: list[Any] = []
        if result.engine == EngineKind.LOCAL_25D and result.fallback_reason:
            components.append(Plain(_format_fallback_notice(result.fallback_reason)))

        normalized_platform = (platform_name or "").strip().lower()
        is_mp4 = result.output_format == OutputFormat.MP4

        if normalized_platform in _QQ_OFFICIAL_PLATFORMS:
            signed_url = self._build_signed_media_url(result)
            if signed_url is not None:
                media_comp = Video.fromURL(signed_url) if is_mp4 else Image.fromURL(signed_url)
                components.append(media_comp)
                return components
            astrbot_logger.warning(
                "Platform '%s' requires public_base_url and worker_token for signed URL; "
                "falling back to local file path.",
                normalized_platform,
            )

        media_comp = (
            Video.fromFileSystem(result.file_path)
            if is_mp4
            else Image.fromFileSystem(result.file_path)
        )
        components.append(media_comp)
        return components

    def _format_error_message(self, exc: Exception) -> str:
        if isinstance(exc, CooldownActiveError):
            wait_sec = max(1, math.ceil(exc.remaining_sec))
            return f"操作太频繁啦，请等待 {wait_sec} 秒后再试。"
        if isinstance(exc, QuotaExceededError):
            return f"你今日的 Live2D 生成次数已达上限（{exc.used}/{exc.limit}），请明天再来。"
        if isinstance(exc, ImageValidationError):
            return self._sanitize_text(f"图片校验失败：{exc}")
        if isinstance(exc, GpuUnavailableError):
            return (
                "当前 GPU 节点不可用，且未开启本地 2.5D 降级。"
                "你可使用 /l2d local 尝试本地生成，或稍后重试。"
            )
        if isinstance(exc, FFmpegNotFoundError):
            return "服务器未检测到 ffmpeg，暂时无法编码动图，请联系管理员检查环境。"
        if isinstance(exc, FFmpegEncodingError):
            return "动图编码失败，请稍后重试或尝试更换图片。"
        if isinstance(exc, TaskExecutionError):
            if isinstance(exc.__cause__, FFmpegNotFoundError):
                return "服务器未检测到 ffmpeg，暂时无法编码动图，请联系管理员检查环境。"
            if isinstance(exc.__cause__, FFmpegEncodingError):
                return "动图编码失败，请稍后重试或尝试更换图片。"
            if exc.error_code == WorkerErrorCode.NO_FACE_DETECTED:
                return "未检测到清晰正脸，无法使用 GPU 引擎生成，可尝试 /l2d local。"
            if exc.error_code == WorkerErrorCode.GPU_OOM:
                return "GPU 显存不足，请稍后重试或使用 /l2d local。"
            if exc.error_code == WorkerErrorCode.TASK_EXPIRED:
                return "GPU 任务已超时，请稍后重试或使用 /l2d local。"
            return "Live2D 渲染失败，请稍后重试。"
        return "Live2D 生成时发生异常，请稍后重试。"

    # ------------------------------------------------------------------
    # 指令处理与可选 LLM Tool
    # ------------------------------------------------------------------
    async def process_l2d_command(self, event: Any, raw_args: str) -> list[Any]:
        """执行 `/l2d` 指令并返回 AstrBot 事件结果列表（便于单测直接调用）。"""
        try:
            cmd = parse_l2d_args(raw_args, default_format=self.plugin_config.default_output_format)
        except ValueError as exc:
            return [event.plain_result(f"{exc}\n\n{_USAGE_TEXT}")]

        user_id = _get_sender_id(event)
        if cmd.action == "help":
            return [event.plain_result(_USAGE_TEXT)]
        if cmd.action == "status":
            return [event.plain_result(self.format_status_text(user_id))]

        try:
            image_bytes = await self.extract_event_image(event)
        except ImageValidationError as exc:
            return [event.plain_result(self._format_error_message(exc))]
        except Exception as exc:
            astrbot_logger.warning("Failed to extract image for /l2d: %s", exc)
            return [event.plain_result("读取图片时发生异常，请稍后重试。")]

        if image_bytes is None:
            return [event.plain_result(_NO_IMAGE_TEXT)]

        try:
            result = await self.queue_manager.submit_task(
                user_id=user_id,
                image_bytes=image_bytes,
                motion=cmd.motion,
                output_format=cmd.output_format,
                force_local=cmd.force_local,
            )
        except (
            CooldownActiveError,
            QuotaExceededError,
            ImageValidationError,
            GpuUnavailableError,
            FFmpegNotFoundError,
            FFmpegEncodingError,
            TaskExecutionError,
        ) as exc:
            return [event.plain_result(self._format_error_message(exc))]
        except Exception as exc:
            astrbot_logger.error("Unexpected error during /l2d task submission: %s", exc)
            return [event.plain_result(self._format_error_message(exc))]

        platform_name = _get_platform_name(event)
        components = self._build_media_components(result, platform_name)
        return [event.chain_result(components)]

    @filter.command("l2d")
    async def handle_l2d(self, event: AstrMessageEvent):
        """处理 `/l2d` 指令组。"""
        raw_args = _extract_command_args(event)
        for item in await self.process_l2d_command(event, raw_args):
            yield item

    @filter.llm_tool(name=LLM_TOOL_NAME)
    async def generate_live2d(
        self,
        event: AstrMessageEvent,
        motion: str = "idle",
        output_format: str = "",
        force_local: bool = False,
    ) -> str:
        """将当前消息或引用消息中的图片生成为 Live2D 风格循环动效（MP4 或 GIF）。

        Args:
            motion(string): 动作预设，可选 idle、blink、smile、nod、wink，默认 idle。
            output_format(string): 输出格式，可选 mp4 或 gif，留空使用插件默认配置。
            force_local(boolean): 是否强制使用本地 2.5D 引擎，默认 false。
        """
        if not self.plugin_config.enable_llm_tool:
            return "Live2D 工具调用当前已禁用（enable_llm_tool=false）。"

        norm_motion = str(motion or "idle").strip().lower()
        if norm_motion not in _VALID_MOTIONS:
            return f"不支持的动作预设：{norm_motion!r}，可选：{', '.join(sorted(_VALID_MOTIONS))}。"

        norm_format = (
            str(output_format).strip().lower()
            if output_format and str(output_format).strip()
            else self.plugin_config.default_output_format
        )
        if norm_format not in _VALID_FORMATS:
            return f"不支持的输出格式：{norm_format!r}，可选：mp4、gif。"

        try:
            image_bytes = await self.extract_event_image(event)
        except ImageValidationError as exc:
            return self._format_error_message(exc)
        except Exception as exc:
            astrbot_logger.warning("Failed to extract image for LLM tool: %s", exc)
            return "读取图片时发生异常，请稍后重试。"

        if image_bytes is None:
            return _NO_IMAGE_TEXT

        user_id = _get_sender_id(event)
        try:
            result = await self.queue_manager.submit_task(
                user_id=user_id,
                image_bytes=image_bytes,
                motion=MotionPreset(norm_motion),
                output_format=OutputFormat(norm_format),
                force_local=bool(force_local),
            )
        except (
            CooldownActiveError,
            QuotaExceededError,
            ImageValidationError,
            GpuUnavailableError,
            FFmpegNotFoundError,
            FFmpegEncodingError,
            TaskExecutionError,
        ) as exc:
            return self._format_error_message(exc)
        except Exception as exc:
            astrbot_logger.error("Unexpected error in generate_live2d LLM tool: %s", exc)
            return self._format_error_message(exc)

        platform_name = _get_platform_name(event)
        components = self._build_media_components(result, platform_name)
        send_fn = getattr(event, "send", None)
        if not callable(send_fn):
            astrbot_logger.error("Event object has no callable send() method for LLM tool.")
            return "Live2D 动效已生成，但当前会话不支持直接发送媒体消息。"

        used_url = any(_component_uses_remote_url(comp) for comp in components)
        try:
            await send_fn(MessageChain(chain=components))
        except Exception as exc:
            sanitized_err = self._sanitize_text(str(exc))
            can_fallback_file = (
                platform_name in _QQ_OFFICIAL_PLATFORMS
                and used_url
                and await asyncio.to_thread(Path(result.file_path).is_file)
            )
            if not can_fallback_file:
                astrbot_logger.error(
                    "Failed to send media via MessageChain in generate_live2d: %s",
                    sanitized_err,
                )
                return "Live2D 动效已生成，但发送媒体消息失败，请稍后重试。"

            astrbot_logger.warning(
                "Sending signed URL failed on platform '%s' (%s); retrying with local file.",
                platform_name,
                sanitized_err,
            )
            fallback_components: list[Any] = []
            if result.engine == EngineKind.LOCAL_25D and result.fallback_reason:
                fallback_components.append(Plain(_format_fallback_notice(result.fallback_reason)))
            is_mp4 = result.output_format == OutputFormat.MP4
            fallback_components.append(
                Video.fromFileSystem(result.file_path)
                if is_mp4
                else Image.fromFileSystem(result.file_path)
            )
            try:
                await send_fn(MessageChain(chain=fallback_components))
            except Exception as retry_exc:
                astrbot_logger.error(
                    "Fallback local file send failed in generate_live2d: %s",
                    self._sanitize_text(str(retry_exc)),
                )
                return "Live2D 动效已生成，但发送媒体消息失败，请稍后重试。"

        engine_label = (
            "Colab LivePortrait GPU"
            if result.engine == EngineKind.COLAB_LIVEPORTRAIT
            else "本地 2.5D CPU"
        )
        summary_parts = [
            f"已成功生成并直接发送 Live2D 动效（引擎：{engine_label}，动作：{norm_motion}，"
            f"格式：{result.output_format.value.upper()}）。"
        ]
        if result.engine == EngineKind.LOCAL_25D and result.fallback_reason:
            summary_parts.append(_format_fallback_notice(result.fallback_reason))
        summary_parts.append("请直接简短回应用户，无需复述链接。")
        return self._sanitize_text(" ".join(summary_parts))
