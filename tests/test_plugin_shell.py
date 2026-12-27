"""Wave 3 离线单测：AstrBot v4.30+ 插件薄壳 `main.py` 全链路 Mock 验证。"""

from __future__ import annotations

import ast
import asyncio
import base64
import importlib.util
import io
import keyword
import logging
import socket
import sys
import time
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import aiohttp
import pytest
import yaml
from PIL import Image as PILImage

import main as plugin_main
from core.local_engine import LocalRenderOptions
from core.media_utils import FFmpegEncodingError, FFmpegNotFoundError, MediaSigner
from core.models import EngineKind, MotionPreset, OutputFormat, WorkerErrorCode
from main import (
    LLM_TOOL_NAME,
    Image,
    Live2DPlugin,
    MessageChain,
    ParsedL2DCommand,
    Plain,
    Reply,
    Video,
    parse_l2d_args,
)

TEST_TOKEN = "test-worker-token-unit-only-wave3"
TEST_PUBLIC_BASE = "https://example.com/_l2d_api"


def _make_png_bytes(color: tuple[int, int, int] = (80, 140, 220), size: int = 32) -> bytes:
    buf = io.BytesIO()
    PILImage.new("RGB", (size, size), color=color).save(buf, format="PNG")
    return buf.getvalue()


def _find_free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@dataclass
class FakeResult:
    """模拟 AstrBot CommandResult。"""

    kind: str
    content: Any


class FakeContext:
    """模拟 AstrBot Context（支持 deactivate_llm_tool）。"""

    def __init__(self) -> None:
        self.deactivated_tools: list[str] = []

    def deactivate_llm_tool(self, name: str) -> None:
        self.deactivated_tools.append(name)


class FakeToolManager:
    """模拟 AstrBot LLMToolManager。"""

    def __init__(self) -> None:
        self.removed_tools: list[str] = []

    def remove_func(self, name: str) -> None:
        self.removed_tools.append(name)


class FakeContextWithManager:
    """模拟仅提供 get_llm_tool_manager().remove_func 的 AstrBot Context。"""

    def __init__(self) -> None:
        self.manager = FakeToolManager()

    def get_llm_tool_manager(self) -> FakeToolManager:
        return self.manager


class FakeAsyncContext:
    """模拟 AstrBot v4.30+ Context（支持 async activate/deactivate_llm_tool_async）。"""

    def __init__(self) -> None:
        self.deactivated_sync: list[str] = []
        self.deactivated_async: list[str] = []
        self.activated_async: list[str] = []

    def deactivate_llm_tool(self, name: str) -> None:
        self.deactivated_sync.append(name)

    async def deactivate_llm_tool_async(self, name: str) -> None:
        self.deactivated_async.append(name)

    async def activate_llm_tool_async(self, name: str) -> None:
        self.activated_async.append(name)


class FakeEvent:
    """模拟 AstrBot AstrMessageEvent。"""

    def __init__(
        self,
        message_str: str = "/l2d",
        messages: list[Any] | None = None,
        *,
        sender_id: str = "user_1001",
        platform: str = "aiocqhttp",
        send_errors: list[Exception] | None = None,
    ) -> None:
        self.message_str = message_str
        self._messages = list(messages or [])
        self._sender_id = sender_id
        self._platform = platform
        self.sent_messages: list[Any] = []
        self._send_errors = list(send_errors or [])

    def get_message_str(self) -> str:
        return self.message_str

    def get_messages(self) -> list[Any]:
        return list(self._messages)

    def get_sender_id(self) -> str:
        return self._sender_id

    def get_platform_name(self) -> str:
        return self._platform

    def plain_result(self, text: str) -> FakeResult:
        return FakeResult(kind="plain", content=text)

    def chain_result(self, components: list[Any]) -> FakeResult:
        return FakeResult(kind="chain", content=list(components))

    async def send(self, message: Any) -> None:
        if self._send_errors:
            raise self._send_errors.pop(0)
        self.sent_messages.append(message)


class RecordingLocalEngine:
    """可记录调用与模拟异常的本地 2.5D 引擎替身。"""

    def __init__(self, error_to_raise: Exception | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self.error_to_raise = error_to_raise

    async def render(
        self,
        input_path: Path,
        output_path: Path,
        *,
        motion: MotionPreset,
        output_format: OutputFormat,
        options: LocalRenderOptions | None = None,
    ) -> Path:
        raw_input = input_path.read_bytes()
        self.calls.append(
            {
                "input_path": input_path,
                "input_bytes": raw_input,
                "motion": motion,
                "output_format": output_format,
                "options": options,
            }
        )
        if self.error_to_raise is not None:
            raise self.error_to_raise
        payload = b"LOCAL_MP4_DATA" if output_format == OutputFormat.MP4 else b"GIF89aLOCAL"
        output_path.write_bytes(payload)
        return output_path


def _base_config(**overrides: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "worker_bind_host": "127.0.0.1",
        "worker_bind_port": _find_free_loopback_port(),
        "public_base_url": TEST_PUBLIC_BASE,
        "worker_token": TEST_TOKEN,
        "heartbeat_timeout_sec": 30,
        "gpu_task_timeout_sec": 90,
        "enable_local_fallback": True,
        "local_enable_matting": False,
        "local_motion_strength": 1.0,
        "local_enable_atmosphere": True,
        "default_output_format": "mp4",
        "max_image_side": 720,
        "ffmpeg_threads": 2,
        "user_cooldown_sec": 0,
        "daily_limit_per_user": 0,
        "temp_file_ttl_sec": 1800,
        "enable_llm_tool": False,
    }
    cfg.update(overrides)
    return cfg


def _build_plugin(
    tmp_path: Path,
    *,
    context: Any = None,
    local_engine: RecordingLocalEngine | None = None,
    image_fetcher: Any = None,
    **config_overrides: Any,
) -> tuple[Live2DPlugin, RecordingLocalEngine]:
    engine = local_engine or RecordingLocalEngine()
    ctx = FakeContext() if context is None else context
    plugin = Live2DPlugin(
        ctx,
        _base_config(**config_overrides),
        storage_dir=tmp_path / "storage",
        local_engine=engine,
        image_fetcher=image_fetcher,
    )
    return plugin, engine


# ------------------------------------------------------------------
# 1. 离线环境导入
# ------------------------------------------------------------------
def test_offline_import_without_astrbot() -> None:
    assert plugin_main.Live2DPlugin is Live2DPlugin
    assert callable(plugin_main.parse_l2d_args)
    assert Image.fromURL("https://example.com/a.gif").url == "https://example.com/a.gif"
    assert Image.fromFileSystem("/tmp/a.gif").path == "/tmp/a.gif"
    assert Video.fromURL("https://example.com/a.mp4").url == "https://example.com/a.mp4"
    assert Video.fromFileSystem("/tmp/a.mp4").path == "/tmp/a.mp4"
    assert Plain("ok").text == "ok"
    assert Reply(chain=[]).chain == []


# ------------------------------------------------------------------
# 2. parse_l2d_args 全量指令分支
# ------------------------------------------------------------------
@pytest.mark.parametrize(
    ("raw_args", "default_format", "expected"),
    [
        (
            "",
            "mp4",
            ParsedL2DCommand("render", MotionPreset.IDLE, OutputFormat.MP4, False),
        ),
        (
            "   ",
            "gif",
            ParsedL2DCommand("render", MotionPreset.IDLE, OutputFormat.GIF, False),
        ),
        (
            "blink",
            "mp4",
            ParsedL2DCommand("render", MotionPreset.BLINK, OutputFormat.MP4, False),
        ),
        (
            "gif",
            "mp4",
            ParsedL2DCommand("render", MotionPreset.IDLE, OutputFormat.GIF, False),
        ),
        (
            "smile gif",
            "mp4",
            ParsedL2DCommand("render", MotionPreset.SMILE, OutputFormat.GIF, False),
        ),
        (
            "gif wink",
            "mp4",
            ParsedL2DCommand("render", MotionPreset.WINK, OutputFormat.GIF, False),
        ),
        (
            "local",
            "mp4",
            ParsedL2DCommand("render", MotionPreset.IDLE, OutputFormat.MP4, True),
        ),
        (
            "local gif",
            "mp4",
            ParsedL2DCommand("render", MotionPreset.IDLE, OutputFormat.GIF, True),
        ),
        (
            "local nod gif",
            "mp4",
            ParsedL2DCommand("render", MotionPreset.NOD, OutputFormat.GIF, True),
        ),
        (
            "local gif smile",
            "mp4",
            ParsedL2DCommand("render", MotionPreset.SMILE, OutputFormat.GIF, True),
        ),
        (
            "status",
            "mp4",
            ParsedL2DCommand("status", MotionPreset.IDLE, OutputFormat.MP4, False),
        ),
        (
            "HELP",
            "gif",
            ParsedL2DCommand("help", MotionPreset.IDLE, OutputFormat.GIF, False),
        ),
    ],
)
def test_parse_l2d_args_valid(
    raw_args: str,
    default_format: str,
    expected: ParsedL2DCommand,
) -> None:
    assert parse_l2d_args(raw_args, default_format=default_format) == expected


@pytest.mark.parametrize(
    "bad_args",
    [
        "dance",
        "smile nod",
        "gif mp4",
        "local local",
        "status gif",
        "help local",
        "unknown gif",
    ],
)
def test_parse_l2d_args_invalid(bad_args: str) -> None:
    with pytest.raises(ValueError):
        parse_l2d_args(bad_args)


def test_parse_l2d_args_invalid_default_format() -> None:
    with pytest.raises(ValueError):
        parse_l2d_args("", default_format="webp")


async def test_handle_l2d_help_and_invalid_usage(tmp_path: Path) -> None:
    plugin, _ = _build_plugin(tmp_path)
    help_ev = FakeEvent(message_str="/l2d@mybot help")
    help_results = [item async for item in plugin.handle_l2d(help_ev)]
    assert len(help_results) == 1
    assert help_results[0].kind == "plain"
    assert "/l2d local" in help_results[0].content

    bad_ev = FakeEvent(message_str="/l2d invalid_arg")
    bad_results = [item async for item in plugin.handle_l2d(bad_ev)]
    assert len(bad_results) == 1
    assert bad_results[0].kind == "plain"
    assert "未知参数" in bad_results[0].content
    assert "用法" in bad_results[0].content


# ------------------------------------------------------------------
# 3. 图片提取优先级（当前附图 > 引用图）与多种来源
# ------------------------------------------------------------------
async def test_image_extraction_priority_and_sources(tmp_path: Path) -> None:
    direct_png = _make_png_bytes((220, 20, 20))
    reply_png = _make_png_bytes((20, 200, 20))
    remote_png = _make_png_bytes((20, 20, 240))

    direct_file = tmp_path / "direct.png"
    direct_file.write_bytes(direct_png)
    reply_file = tmp_path / "reply.png"
    reply_file.write_bytes(reply_png)

    fetched_urls: list[str] = []

    async def fake_fetcher(url: str) -> bytes:
        fetched_urls.append(url)
        return remote_png

    plugin, engine = _build_plugin(tmp_path, image_fetcher=fake_fetcher)

    # 1) 同时存在当前附图与引用图 -> 优先当前附图
    both_event = FakeEvent(
        messages=[
            Plain("/l2d"),
            Reply(chain=[Image.fromFileSystem(reply_file)]),
            Image.fromFileSystem(direct_file),
        ]
    )
    extracted_both = await plugin.extract_event_image(both_event)
    assert extracted_both == direct_png

    # 2) 无当前附图 -> 提取引用图
    reply_only_event = FakeEvent(
        messages=[
            Plain("/l2d"),
            Reply(chain=[Plain("quoted"), Image.fromFileSystem(reply_file)]),
        ]
    )
    extracted_reply = await plugin.extract_event_image(reply_only_event)
    assert extracted_reply == reply_png

    # 3) base64:// 与 data URI 支持
    b64_payload = base64.b64encode(direct_png).decode("ascii")
    b64_ev = FakeEvent(messages=[Image(file=f"base64://{b64_payload}")])
    assert await plugin.extract_event_image(b64_ev) == direct_png

    data_uri_ev = FakeEvent(messages=[Image(file=f"data:image/png;base64,{b64_payload}")])
    assert await plugin.extract_event_image(data_uri_ev) == direct_png

    # 4) file:// URI 支持
    file_uri_ev = FakeEvent(messages=[Image(file=reply_file.as_uri())])
    assert await plugin.extract_event_image(file_uri_ev) == reply_png

    # 5) 远程 URL 异步拉取（且忽略不透明 file 名回落至 url）
    url_ev = FakeEvent(
        messages=[Image(file="opaque-id.png", url="https://example.com/input.png")]
    )
    res = await plugin.process_l2d_command(url_ev, "local blink")
    assert fetched_urls == ["https://example.com/input.png"]
    assert res[0].kind == "chain"
    assert len(engine.calls) == 1
    assert engine.calls[0]["motion"] == MotionPreset.BLINK


async def test_no_image_returns_guidance_without_consuming_quota(tmp_path: Path) -> None:
    plugin, engine = _build_plugin(
        tmp_path,
        user_cooldown_sec=60,
        daily_limit_per_user=1,
    )
    event = FakeEvent(message_str="/l2d", messages=[Plain("/l2d")], sender_id="u_quota")
    results = await plugin.process_l2d_command(event, "")
    assert len(results) == 1
    assert results[0].kind == "plain"
    assert "未在当前消息或引用消息中找到图片" in results[0].content
    assert len(engine.calls) == 0

    snapshot = plugin.queue_manager.get_status_snapshot("u_quota")
    assert snapshot["user"]["daily_used"] == 0
    assert snapshot["user"]["cooldown_remaining_sec"] == 0.0


# ------------------------------------------------------------------
# 4. /l2d status 信息准确且绝不泄露 worker_token
# ------------------------------------------------------------------
async def test_status_output_accurate_and_no_token_leak(tmp_path: Path) -> None:
    plugin, _ = _build_plugin(
        tmp_path,
        user_cooldown_sec=30,
        daily_limit_per_user=5,
        default_output_format="gif",
    )
    plugin.queue_manager.record_heartbeat(
        worker_id="colab-worker-1",
        gpu_name="NVIDIA L4",
        vram_free_mb=18432,
        loaded_models=("liveportrait-anime",),
        idle_sec=12.0,
        status="ready",
    )

    event = FakeEvent(message_str="/l2d status", sender_id="u_stat")
    results = await plugin.process_l2d_command(event, "status")
    assert len(results) == 1
    text = results[0].content
    assert results[0].kind == "plain"
    assert "在线" in text
    assert "NVIDIA L4" in text
    assert "18432" in text
    assert "GIF" in text
    assert "0/5" in text
    assert "剩余 5 次" in text
    assert TEST_TOKEN not in text


# ------------------------------------------------------------------
# 5. 冷却、自然日限额与常见异常友好文案
# ------------------------------------------------------------------
async def test_cooldown_and_daily_quota_messages(tmp_path: Path) -> None:
    png_bytes = _make_png_bytes()
    img_path = tmp_path / "src.png"
    img_path.write_bytes(png_bytes)

    plugin, _ = _build_plugin(
        tmp_path,
        user_cooldown_sec=30,
        daily_limit_per_user=1,
    )
    ev = FakeEvent(messages=[Image.fromFileSystem(img_path)], sender_id="u_limit")

    first = await plugin.process_l2d_command(ev, "local")
    assert first[0].kind == "chain"

    second = await plugin.process_l2d_command(ev, "local")
    assert second[0].kind == "plain"
    assert "请等待" in second[0].content

    # 模拟冷却结束后触发自然日限额
    plugin.queue_manager._last_user_request["u_limit"] = time.time() - 60
    third = await plugin.process_l2d_command(ev, "local")
    assert third[0].kind == "plain"
    assert "已达上限（1/1）" in third[0].content


async def test_ffmpeg_and_gpu_unavailable_error_messages(tmp_path: Path) -> None:
    png_bytes = _make_png_bytes()
    img_path = tmp_path / "src.png"
    img_path.write_bytes(png_bytes)
    ev = FakeEvent(messages=[Image.fromFileSystem(img_path)], sender_id="u_err")

    # FFmpegNotFoundError wrapped inside TaskExecutionError
    plugin_missing_ff, _ = _build_plugin(
        tmp_path / "ff_missing",
        local_engine=RecordingLocalEngine(FFmpegNotFoundError("ffmpeg missing")),
    )
    res_missing = await plugin_missing_ff.process_l2d_command(ev, "local")
    assert res_missing[0].kind == "plain"
    assert "未检测到 ffmpeg" in res_missing[0].content

    # FFmpegEncodingError wrapped inside TaskExecutionError
    plugin_enc_err, _ = _build_plugin(
        tmp_path / "ff_enc",
        local_engine=RecordingLocalEngine(FFmpegEncodingError("boom", returncode=1)),
    )
    res_enc = await plugin_enc_err.process_l2d_command(ev, "local")
    assert res_enc[0].kind == "plain"
    assert "动图编码失败" in res_enc[0].content

    # GPU offline with local fallback disabled
    plugin_no_fb, _ = _build_plugin(
        tmp_path / "no_fb",
        enable_local_fallback=False,
    )
    res_gpu_off = await plugin_no_fb.process_l2d_command(ev, "")
    assert res_gpu_off[0].kind == "plain"
    assert "GPU 节点不可用" in res_gpu_off[0].content
    assert "/l2d local" in res_gpu_off[0].content


# ------------------------------------------------------------------
# 6. 自动降级提示（离线 / ERR_NO_FACE_DETECTED / 超时）与强制 local
# ------------------------------------------------------------------
async def test_fallback_notices_and_force_local_override(tmp_path: Path) -> None:
    png_bytes = _make_png_bytes()
    img_path = tmp_path / "src.png"
    img_path.write_bytes(png_bytes)
    ev = FakeEvent(messages=[Image.fromFileSystem(img_path)], sender_id="u_fb")

    # A) Worker offline fallback
    plugin, engine = _build_plugin(tmp_path / "offline")
    res_offline = await plugin.process_l2d_command(ev, "")
    assert res_offline[0].kind == "chain"
    chain = res_offline[0].content
    assert isinstance(chain[0], Plain)
    assert "离线" in chain[0].text
    assert "本地 2.5D" in chain[0].text
    assert len(engine.calls) == 1

    # B) Worker online -> reports ERR_NO_FACE_DETECTED -> auto fallback notice
    plugin_face, _ = _build_plugin(tmp_path / "no_face")
    plugin_face.queue_manager.record_heartbeat(worker_id="w1", gpu_name="T4", status="ready")

    async def _worker_fail_no_face() -> None:
        task = await plugin_face.queue_manager.poll_next_task("w1", timeout_sec=5.0)
        assert task is not None
        plugin_face.queue_manager.fail_gpu_task(
            task.task_id,
            error_code=WorkerErrorCode.NO_FACE_DETECTED,
            message="no frontal face",
            fallback_recommended=True,
        )

    worker_task = asyncio.create_task(_worker_fail_no_face())
    res_face = await plugin_face.process_l2d_command(ev, "smile")
    await worker_task
    assert res_face[0].kind == "chain"
    assert isinstance(res_face[0].content[0], Plain)
    assert "未检测到清晰正脸" in res_face[0].content[0].text

    # C) GPU task timeout -> auto fallback notice
    plugin_to, _ = _build_plugin(tmp_path / "timeout", gpu_task_timeout_sec=1)
    plugin_to.queue_manager.record_heartbeat(worker_id="w1", gpu_name="T4", status="ready")

    async def _worker_poll_only() -> None:
        task = await plugin_to.queue_manager.poll_next_task("w1", timeout_sec=5.0)
        assert task is not None

    poll_task = asyncio.create_task(_worker_poll_only())
    res_to = await plugin_to.process_l2d_command(ev, "")
    await poll_task
    assert res_to[0].kind == "chain"
    assert isinstance(res_to[0].content[0], Plain)
    assert "超时" in res_to[0].content[0].text

    # D) /l2d local works even when enable_local_fallback=False
    plugin_local_only, local_engine = _build_plugin(
        tmp_path / "local_only",
        enable_local_fallback=False,
    )
    res_local = await plugin_local_only.process_l2d_command(ev, "local gif")
    assert res_local[0].kind == "chain"
    assert len(local_engine.calls) == 1
    assert local_engine.calls[0]["output_format"] == OutputFormat.GIF
    assert isinstance(res_local[0].content[0], Image)


# ------------------------------------------------------------------
# 7. 多平台媒体下发（qq_official 签名直链 vs 缺 token 回退 vs OneBot 本地文件）
# ------------------------------------------------------------------
async def test_multi_platform_media_delivery(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    png_bytes = _make_png_bytes()
    img_path = tmp_path / "src.png"
    img_path.write_bytes(png_bytes)

    plugin, _ = _build_plugin(tmp_path / "delivery")
    signer = MediaSigner(TEST_TOKEN)

    # qq_official MP4 -> Video.fromURL with valid HMAC signature and no token leak
    ev_qq_mp4 = FakeEvent(
        messages=[Image.fromFileSystem(img_path)],
        platform="qq_official",
    )
    res_mp4 = await plugin.process_l2d_command(ev_qq_mp4, "local")
    media_mp4 = res_mp4[0].content[-1]
    assert isinstance(media_mp4, Video)
    assert media_mp4.url is not None
    assert media_mp4.url.startswith(f"{TEST_PUBLIC_BASE}/media/")
    assert TEST_TOKEN not in media_mp4.url
    parsed = urlsplit(media_mp4.url)
    qs = parse_qs(parsed.query)
    media_id = parsed.path.rsplit("/", 1)[-1]
    ok, status, err = signer.verify(media_id, qs["sig"][0], qs["exp"][0])
    assert (ok, status, err) == (True, 200, None)

    # qq_official_webhook GIF -> Image.fromURL with valid HMAC signature
    ev_qq_gif = FakeEvent(
        messages=[Image.fromFileSystem(img_path)],
        platform="qq_official_webhook",
    )
    res_gif = await plugin.process_l2d_command(ev_qq_gif, "local gif")
    media_gif = res_gif[0].content[-1]
    assert isinstance(media_gif, Image)
    assert media_gif.url is not None
    parsed_gif = urlsplit(media_gif.url)
    qs_gif = parse_qs(parsed_gif.query)
    gif_media_id = parsed_gif.path.rsplit("/", 1)[-1]
    assert signer.verify(gif_media_id, qs_gif["sig"][0], qs_gif["exp"][0]) == (True, 200, None)

    # qq_official with empty worker_token -> warning logged, falls back to local file safely
    plugin_no_token, _ = _build_plugin(tmp_path / "no_token", worker_token="")
    with caplog.at_level(logging.WARNING):
        res_fallback_local = await plugin_no_token.process_l2d_command(ev_qq_mp4, "local")
    fallback_comp = res_fallback_local[0].content[-1]
    assert isinstance(fallback_comp, Video)
    assert fallback_comp.url is None
    assert fallback_comp.path is not None
    assert Path(fallback_comp.path).is_file()
    assert any("falling back to local file path" in rec.message for rec in caplog.records)

    # aiocqhttp / OneBot -> local file path via fromFileSystem
    ev_onebot = FakeEvent(
        messages=[Image.fromFileSystem(img_path)],
        platform="aiocqhttp",
    )
    res_onebot_mp4 = await plugin.process_l2d_command(ev_onebot, "local")
    comp_mp4 = res_onebot_mp4[0].content[-1]
    assert isinstance(comp_mp4, Video)
    assert comp_mp4.url is None
    assert comp_mp4.path is not None
    assert Path(comp_mp4.path).is_file()

    res_onebot_gif = await plugin.process_l2d_command(ev_onebot, "local gif")
    comp_gif = res_onebot_gif[0].content[-1]
    assert isinstance(comp_gif, Image)
    assert comp_gif.url is None
    assert comp_gif.path is not None
    assert Path(comp_gif.path).is_file()


# ------------------------------------------------------------------
# 8. enable_llm_tool 开关控制
# ------------------------------------------------------------------
async def test_llm_tool_disabled_and_enabled(tmp_path: Path) -> None:
    png_bytes = _make_png_bytes()
    img_path = tmp_path / "src.png"
    img_path.write_bytes(png_bytes)
    ev = FakeEvent(messages=[Image.fromFileSystem(img_path)], platform="qq_official")

    # A) Disabled by default with context.deactivate_llm_tool
    ctx1 = FakeContext()
    plugin_off, engine_off = _build_plugin(tmp_path / "tool_off", context=ctx1)
    assert plugin_off.llm_tool_enabled is False
    assert ctx1.deactivated_tools == [LLM_TOOL_NAME]
    denied_msg = await plugin_off.generate_live2d(ev, motion="smile", output_format="gif")
    assert "禁用" in denied_msg
    assert len(engine_off.calls) == 0

    # B) Disabled with context.get_llm_tool_manager().remove_func
    ctx2 = FakeContextWithManager()
    plugin_off_mgr, _ = _build_plugin(tmp_path / "tool_off_mgr", context=ctx2)
    assert plugin_off_mgr.llm_tool_enabled is False
    assert ctx2.manager.removed_tools == [LLM_TOOL_NAME]

    # C) Enabled sends media via MessageChain and returns sanitized summary without URL/path/token
    ctx3 = FakeContext()
    plugin_on, engine_on = _build_plugin(
        tmp_path / "tool_on",
        context=ctx3,
        enable_llm_tool=True,
    )
    assert plugin_on.llm_tool_enabled is True
    assert ctx3.deactivated_tools == []
    ok_msg = await plugin_on.generate_live2d(
        ev,
        motion="wink",
        output_format="gif",
        force_local=True,
    )
    assert len(engine_on.calls) == 1
    assert engine_on.calls[0]["motion"] == MotionPreset.WINK
    assert engine_on.calls[0]["output_format"] == OutputFormat.GIF
    assert len(ev.sent_messages) == 1
    sent_chain = ev.sent_messages[0]
    assert isinstance(sent_chain, MessageChain)
    media_items = [c for c in sent_chain.chain if isinstance(c, Image | Video)]
    assert len(media_items) == 1
    assert isinstance(media_items[0], Image)
    assert media_items[0].url is not None
    assert f"{TEST_PUBLIC_BASE}/media/" in media_items[0].url
    assert TEST_TOKEN not in media_items[0].url

    assert "已成功生成并直接发送 Live2D 动效" in ok_msg
    assert "http://" not in ok_msg
    assert "https://" not in ok_msg
    assert TEST_TOKEN not in ok_msg
    assert str(tmp_path) not in ok_msg


async def test_llm_tool_qq_official_url_failure_falls_back_to_local_file(tmp_path: Path) -> None:
    png_bytes = _make_png_bytes()
    img_path = tmp_path / "src.png"
    img_path.write_bytes(png_bytes)
    ev = FakeEvent(
        messages=[Image.fromFileSystem(img_path)],
        platform="qq_official",
        send_errors=[RuntimeError(f"qq url fetch failed token={TEST_TOKEN}")],
    )

    plugin, _ = _build_plugin(tmp_path / "tool_fallback", enable_llm_tool=True)
    msg = await plugin.generate_live2d(ev, motion="nod", output_format="mp4", force_local=True)

    assert len(ev.sent_messages) == 1
    sent_chain = ev.sent_messages[0]
    assert isinstance(sent_chain, MessageChain)
    video_items = [c for c in sent_chain.chain if isinstance(c, Video)]
    assert len(video_items) == 1
    assert video_items[0].url is None
    assert video_items[0].file is not None
    assert Path(video_items[0].file).is_file()
    assert "已成功生成并直接发送 Live2D 动效" in msg
    assert "http://" not in msg
    assert "https://" not in msg
    assert TEST_TOKEN not in msg
    assert video_items[0].file not in msg


async def test_llm_tool_qq_official_file_only_url_retries_with_local_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """回归测试：模拟真实 AstrBot v4.30+ Video.fromURL 仅写 `.file` 而 `.url == ""`。"""
    png_bytes = _make_png_bytes()
    img_path = tmp_path / "src.png"
    img_path.write_bytes(png_bytes)

    def _astrbot_v4_from_url(url: str) -> Video:
        return Video(file=url, url="")

    monkeypatch.setattr(plugin_main.Video, "fromURL", staticmethod(_astrbot_v4_from_url))

    ev = FakeEvent(messages=[Image.fromFileSystem(img_path)], platform="qq_official")
    attempts: list[MessageChain] = []

    async def _recording_send(message: Any) -> None:
        attempts.append(message)
        if len(attempts) == 1:
            raise RuntimeError(f"qq remote video rejected token={TEST_TOKEN}")

    ev.send = _recording_send  # type: ignore[method-assign]

    plugin, _ = _build_plugin(tmp_path / "tool_v4_file_url_retry", enable_llm_tool=True)
    msg = await plugin.generate_live2d(ev, motion="idle", output_format="mp4", force_local=True)

    assert len(attempts) == 2
    first_videos = [c for c in attempts[0].chain if isinstance(c, Video)]
    assert len(first_videos) == 1
    assert first_videos[0].url == ""
    assert first_videos[0].file is not None
    assert first_videos[0].file.startswith(f"{TEST_PUBLIC_BASE}/media/")

    retry_videos = [c for c in attempts[1].chain if isinstance(c, Video)]
    assert len(retry_videos) == 1
    assert retry_videos[0].file is not None
    assert not retry_videos[0].file.startswith(("http://", "https://"))
    assert Path(retry_videos[0].file).is_file()

    assert "已成功生成并直接发送 Live2D 动效" in msg
    assert "http://" not in msg
    assert "https://" not in msg
    assert TEST_TOKEN not in msg
    assert retry_videos[0].file not in msg


async def test_initialize_and_on_loaded_sync_llm_tool_async(tmp_path: Path) -> None:
    # A) enable_llm_tool=False triggers deactivate_llm_tool_async in initialize & on_astrbot_loaded
    port_off = _find_free_loopback_port()
    ctx_off = FakeAsyncContext()
    plugin_off, _ = _build_plugin(
        tmp_path / "async_off",
        context=ctx_off,
        enable_llm_tool=False,
        worker_bind_port=port_off,
    )
    try:
        await plugin_off.initialize()
        assert ctx_off.deactivated_async == [LLM_TOOL_NAME]
        assert ctx_off.activated_async == []
        await plugin_off.on_astrbot_loaded()
        assert ctx_off.deactivated_async == [LLM_TOOL_NAME, LLM_TOOL_NAME]
    finally:
        await plugin_off.terminate()

    # B) enable_llm_tool=True triggers activate_llm_tool_async in initialize & on_astrbot_loaded
    port_on = _find_free_loopback_port()
    ctx_on = FakeAsyncContext()
    plugin_on, _ = _build_plugin(
        tmp_path / "async_on",
        context=ctx_on,
        enable_llm_tool=True,
        worker_bind_port=port_on,
    )
    try:
        await plugin_on.initialize()
        assert ctx_on.activated_async == [LLM_TOOL_NAME]
        assert ctx_on.deactivated_async == []
        await plugin_on.on_astrbot_loaded()
        assert ctx_on.activated_async == [LLM_TOOL_NAME, LLM_TOOL_NAME]
    finally:
        await plugin_on.terminate()


async def test_extract_image_convert_to_file_path_fallback(tmp_path: Path) -> None:
    png_bytes = _make_png_bytes((20, 180, 90), size=24)
    img_path = tmp_path / "converted.png"
    img_path.write_bytes(png_bytes)

    class AsyncConvertImage(Image):
        async def convert_to_file_path(self) -> str:
            return str(img_path)

    class SyncConvertImage(Image):
        def convert_to_file_path(self) -> Path:
            return img_path

    plugin, _ = _build_plugin(tmp_path / "convert_fallback")

    ev_async = FakeEvent(messages=[AsyncConvertImage(file="missing_ref_id")])
    extracted_async = await plugin.extract_event_image(ev_async)
    assert extracted_async == png_bytes

    ev_sync = FakeEvent(messages=[SyncConvertImage()])
    extracted_sync = await plugin.extract_event_image(ev_sync)
    assert extracted_sync == png_bytes


# ------------------------------------------------------------------
# 9. 真实回环 HTTP 服务生命周期闭环
# ------------------------------------------------------------------
async def test_lifecycle_start_health_and_idempotent_terminate(tmp_path: Path) -> None:
    port = _find_free_loopback_port()
    plugin, _ = _build_plugin(tmp_path, worker_bind_port=port)

    # __init__ 不得抢占监听端口
    assert plugin.worker_server._runner is None
    assert plugin.storage._task is None

    await plugin.initialize()
    # on_astrbot_loaded 与 initialize 共用幂等启动逻辑
    await plugin.on_astrbot_loaded()
    assert plugin.storage._task is not None
    assert not plugin.storage._task.done()

    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(f"http://127.0.0.1:{port}/health") as resp:
                assert resp.status == 200
                payload = await resp.json()
                assert payload["status"] == "ok"
                assert payload["service"] == "astrbot-live2d"
                assert payload["worker_online"] is False
    finally:
        await plugin.terminate()

    # 幂等二次停机
    await plugin.terminate()
    assert plugin.worker_server._runner is None
    assert plugin.storage._task is None

    # 确认端口已释放，可立即重新绑定
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", port))


# ------------------------------------------------------------------
# 补充：GPU 主路径成功时不附加降级提示
# ------------------------------------------------------------------
async def test_gpu_success_no_fallback_notice(tmp_path: Path) -> None:
    png_bytes = _make_png_bytes()
    img_path = tmp_path / "src.png"
    img_path.write_bytes(png_bytes)
    ev = FakeEvent(messages=[Image.fromFileSystem(img_path)], platform="qq_official")

    plugin, engine = _build_plugin(tmp_path / "gpu_ok")
    plugin.queue_manager.record_heartbeat(worker_id="w_ok", gpu_name="T4", status="ready")

    async def _worker_complete() -> None:
        task = await plugin.queue_manager.poll_next_task("w_ok", timeout_sec=5.0)
        assert task is not None
        temp_out = plugin.storage.allocate_temp_upload_path("up_test_gpu", OutputFormat.MP4)
        temp_out.write_bytes(b"GPU_MP4_DATA")
        result = await plugin.queue_manager.complete_gpu_task(
            task.task_id,
            temp_out,
            output_format=OutputFormat.MP4,
            content_type="video/mp4",
            bytes_size=len(b"GPU_MP4_DATA"),
            render_ms=1234,
        )
        assert result.engine == EngineKind.COLAB_LIVEPORTRAIT

    worker = asyncio.create_task(_worker_complete())
    res = await plugin.process_l2d_command(ev, "idle")
    await worker

    assert len(engine.calls) == 0
    assert res[0].kind == "chain"
    assert len(res[0].content) == 1
    assert isinstance(res[0].content[0], Video)
    assert res[0].content[0].url is not None
    assert TEST_TOKEN not in res[0].content[0].url


# ------------------------------------------------------------------
# 回归测试：AstrBot v4 StarManager 插件标识与包内相对导入兼容性
# ------------------------------------------------------------------
def test_metadata_name_is_valid_python_identifier() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    metadata = yaml.safe_load((repo_root / "metadata.yaml").read_text(encoding="utf-8"))
    plugin_name = metadata["name"]

    assert isinstance(plugin_name, str)
    assert plugin_name == "astrbot_plugin_live2d"
    assert plugin_name.isidentifier()
    assert not keyword.iskeyword(plugin_name)
    assert metadata["author"] == "yangzhihao276"
    assert metadata["repo"] == "https://github.com/yangzhihao276/astrbot-live2d"

    # 确认 main.py @register 的插件名与 metadata.yaml 严格一致
    tree = ast.parse((repo_root / "main.py").read_text(encoding="utf-8"))
    register_names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "Live2DPlugin":
            for dec in node.decorator_list:
                if (
                    isinstance(dec, ast.Call)
                    and isinstance(dec.func, ast.Name)
                    and dec.func.id == "register"
                    and dec.args
                    and isinstance(dec.args[0], ast.Constant)
                    and isinstance(dec.args[0].value, str)
                ):
                    register_names.append(dec.args[0].value)
    assert register_names == [plugin_name]


def test_package_import_isolates_core_from_top_level_sentinel(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    pkg_name = "data.plugins.astrbot_plugin_live2d"
    main_mod_name = f"{pkg_name}.main"
    core_pkg_name = f"{pkg_name}.core"

    # 保存并隔离现有 sys.modules 中的顶层 core* 与目标包命名空间
    saved_modules: dict[str, types.ModuleType | None] = {}
    keys_to_clear = [
        name
        for name in list(sys.modules)
        if name == "core"
        or name.startswith("core.")
        or name in {"data", "data.plugins", pkg_name}
        or name.startswith(f"{pkg_name}.")
    ]
    for key in keys_to_clear:
        saved_modules[key] = sys.modules.pop(key, None)

    sentinel_core = types.ModuleType("core")
    sentinel_core.__sentinel__ = True  # type: ignore[attr-defined]
    sys.modules["core"] = sentinel_core

    try:
        # 构造模拟 AstrBot 的多层包命名空间：data.plugins.astrbot_plugin_live2d
        data_pkg = types.ModuleType("data")
        data_pkg.__path__ = []
        plugins_pkg = types.ModuleType("data.plugins")
        plugins_pkg.__path__ = []
        plugin_pkg = types.ModuleType(pkg_name)
        plugin_pkg.__path__ = [str(repo_root)]
        sys.modules["data"] = data_pkg
        sys.modules["data.plugins"] = plugins_pkg
        sys.modules[pkg_name] = plugin_pkg

        spec = importlib.util.spec_from_file_location(main_mod_name, repo_root / "main.py")
        assert spec is not None and spec.loader is not None
        loaded_main = importlib.util.module_from_spec(spec)
        sys.modules[main_mod_name] = loaded_main
        spec.loader.exec_module(loaded_main)

        # 验证已加载包内独立的 .core 子模块，且未被顶层 core 哨兵污染
        assert core_pkg_name in sys.modules
        assert f"{core_pkg_name}.config" in sys.modules
        assert f"{core_pkg_name}.worker_server" in sys.modules
        assert sys.modules["core"] is sentinel_core
        assert loaded_main.PluginConfig.__module__ == f"{core_pkg_name}.config"
        assert loaded_main.WorkerHttpServer.__module__ == f"{core_pkg_name}.worker_server"

        # 确认在包路径加载模式下可正常实例化 Live2DPlugin
        plugin_instance = loaded_main.Live2DPlugin(
            context=FakeContext(),
            config={
                "worker_token": TEST_TOKEN,
                "public_base_url": TEST_PUBLIC_BASE,
                "enable_local_fallback": True,
                "enable_llm_tool": False,
            },
            storage_dir=tmp_path / "pkg_import_storage",
        )
        assert plugin_instance.plugin_config.worker_token == TEST_TOKEN
        assert plugin_instance.plugin_config.worker_bind_host == "127.0.0.1"
    finally:
        for name in list(sys.modules):
            if (
                name == "core"
                or name.startswith("core.")
                or name in {"data", "data.plugins", pkg_name}
                or name.startswith(f"{pkg_name}.")
            ):
                sys.modules.pop(name, None)
        for key, mod in saved_modules.items():
            if mod is not None:
                sys.modules[key] = mod


async def test_local_tuning_options_forwarded_to_engine(tmp_path: Path) -> None:
    png_bytes = _make_png_bytes()
    img_path = tmp_path / "src.png"
    img_path.write_bytes(png_bytes)
    ev = FakeEvent(messages=[Image.fromFileSystem(img_path)], sender_id="u_tune")

    plugin, engine = _build_plugin(
        tmp_path / "tune",
        local_motion_strength=1.4,
        local_enable_atmosphere=False,
    )
    res = await plugin.process_l2d_command(ev, "local")
    assert res[0].kind == "chain"
    assert len(engine.calls) == 1
    opts = engine.calls[0]["options"]
    assert isinstance(opts, LocalRenderOptions)
    assert opts.motion_strength == pytest.approx(1.4)
    assert opts.enable_atmosphere is False


async def test_models_dir_forwarded_to_local_engine_and_options(tmp_path: Path) -> None:
    # Default real Local25DEngine receives storage_dir / "models"
    storage_dir = tmp_path / "real_storage"
    plugin_real = Live2DPlugin(
        FakeContext(),
        _base_config(),
        storage_dir=storage_dir,
    )
    assert plugin_real.local_engine.models_dir == storage_dir / "models"

    # QueueManager forwards models_dir from local_engine into LocalRenderOptions
    engine = RecordingLocalEngine()
    custom_models = tmp_path / "custom_models"
    engine.models_dir = custom_models  # type: ignore[attr-defined]
    plugin, rec = _build_plugin(tmp_path / "fwd", local_engine=engine)
    img_path = tmp_path / "src_models.png"
    img_path.write_bytes(_make_png_bytes())
    ev = FakeEvent(messages=[Image.fromFileSystem(img_path)], sender_id="u_models")

    res = await plugin.process_l2d_command(ev, "local")
    assert res[0].kind == "chain"
    assert len(rec.calls) == 1
    assert rec.calls[0]["options"].models_dir == custom_models
