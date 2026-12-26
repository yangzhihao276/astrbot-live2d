"""Wave 1 单测：`PluginConfig` 校验与脱敏、单用户冷却与自然日配额。"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from core.config import PluginConfig
from core.local_engine import LocalRenderOptions
from core.media_utils import ImageValidationError, MediaProcessor, TempStorageCleaner
from core.models import EngineKind, MotionPreset, OutputFormat
from core.queue_manager import CooldownActiveError, QueueManager, QuotaExceededError

TEST_TOKEN = "test-worker-token-unit-only"
SCHEMA_PATH = Path(__file__).resolve().parent.parent / "_conf_schema.json"


class FakeClock:
    """可控测试时钟（支持同时推进时间戳与自然日）。"""

    def __init__(self, start_ts: float = 1_766_740_000.0, start_day: date | None = None) -> None:
        self.ts = start_ts
        self.day = start_day or date(2026, 12, 26)

    def now(self) -> float:
        return self.ts

    def today(self) -> date:
        return self.day

    def advance(self, seconds: float) -> None:
        self.ts += seconds

    def next_day(self) -> None:
        self.day = date.fromordinal(self.day.toordinal() + 1)
        self.ts += 86400.0


class DummyLocalEngine:
    """轻量本地渲染替身：快速写入合成占位字节用于配额与路由验证。"""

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
        payload = b"FAKE_MP4_DATA" if output_format == OutputFormat.MP4 else b"GIF89aFAKE"
        output_path.write_bytes(payload)
        return output_path


class PassThroughMediaProcessor(MediaProcessor):
    """不依赖外部像素编解码的校验器，仅校验固定魔术字节（用于纯配额逻辑隔离）。"""

    async def prepare_image_async(
        self,
        raw_bytes: bytes,
        *,
        max_image_side: int | None = None,
        max_pixels: int = 16_000_000,
    ) -> tuple[bytes, str]:
        del max_image_side, max_pixels
        if not raw_bytes.startswith(b"\x89PNG"):
            raise ImageValidationError("Invalid synthetic PNG payload.")
        return raw_bytes, "image/png"


def test_config_defaults_match_conf_schema() -> None:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    cfg = PluginConfig()

    assert len(schema) == 17
    for field_name, meta in schema.items():
        assert hasattr(cfg, field_name), f"Missing field in PluginConfig: {field_name}"
        assert getattr(cfg, field_name) == meta["default"]


def test_config_from_dict_normalization_and_unknown_fields() -> None:
    assert PluginConfig.from_dict(None) == PluginConfig()
    assert PluginConfig.from_dict({}) == PluginConfig()

    cfg = PluginConfig.from_dict(
        {
            "worker_bind_host": "LOCALHOST",
            "worker_bind_port": 6191,
            "public_base_url": "  https://example.com/_l2d_api///  ",
            "worker_token": TEST_TOKEN,
            "default_output_format": "GIF",
            "local_motion_strength": 1.45,
            "local_enable_atmosphere": False,
            "max_image_side": 512,
            "ffmpeg_threads": 1,
            "user_cooldown_sec": 0,
            "daily_limit_per_user": 0,
            "enable_llm_tool": True,
            "unknown_extra_field": "ignored",
        }
    )

    assert cfg.worker_bind_host == "localhost"
    assert cfg.worker_bind_port == 6191
    assert cfg.public_base_url == "https://example.com/_l2d_api"
    assert cfg.default_output_format == "gif"
    assert cfg.local_motion_strength == pytest.approx(1.45)
    assert cfg.local_enable_atmosphere is False
    assert cfg.max_image_side == 512
    assert cfg.ffmpeg_threads == 1
    assert cfg.user_cooldown_sec == 0
    assert cfg.daily_limit_per_user == 0
    assert cfg.enable_llm_tool is True


def test_config_masks_worker_token_in_safe_dict_and_repr() -> None:
    cfg = PluginConfig(worker_token=TEST_TOKEN)
    safe = cfg.to_safe_dict()

    assert safe["worker_token"] == "***"
    assert TEST_TOKEN not in repr(cfg)
    assert TEST_TOKEN not in str(cfg)
    assert "worker_token='***'" in repr(cfg)

    empty_cfg = PluginConfig(worker_token="")
    assert empty_cfg.to_safe_dict()["worker_token"] == ""


@pytest.mark.parametrize(
    "host",
    ["127.0.0.1", "::1", "localhost", "127.0.0.2"],
)
def test_config_accepts_loopback_hosts(host: str) -> None:
    cfg = PluginConfig(worker_bind_host=host)
    assert cfg.worker_bind_host == host.lower()


@pytest.mark.parametrize(
    "bad_raw",
    [
        {"worker_bind_host": "0.0.0.0"},
        {"worker_bind_host": "::"},
        {"worker_bind_host": "192.168.1.10"},
        {"worker_bind_host": "example.com"},
        {"worker_bind_host": ""},
        {"worker_bind_port": 0},
        {"worker_bind_port": 65536},
        {"worker_bind_port": True},
        {"worker_bind_port": "6190"},
        {"public_base_url": "ftp://example.com/_l2d_api"},
        {"public_base_url": "https://"},
        {"public_base_url": "https://example.com/_l2d_api?foo=1"},
        {"public_base_url": "not-a-url"},
        {"worker_token": 12345},
        {"heartbeat_timeout_sec": 0},
        {"heartbeat_timeout_sec": -1},
        {"heartbeat_timeout_sec": True},
        {"gpu_task_timeout_sec": 0},
        {"gpu_task_timeout_sec": False},
        {"temp_file_ttl_sec": 0},
        {"temp_file_ttl_sec": True},
        {"default_output_format": "avi"},
        {"default_output_format": 1},
        {"max_image_side": 63},
        {"max_image_side": 2049},
        {"max_image_side": True},
        {"ffmpeg_threads": 0},
        {"ffmpeg_threads": 3},
        {"ffmpeg_threads": True},
        {"user_cooldown_sec": -1},
        {"user_cooldown_sec": True},
        {"daily_limit_per_user": -1},
        {"daily_limit_per_user": False},
        {"enable_local_fallback": "true"},
        {"local_enable_matting": 0},
        {"local_motion_strength": 0.39},
        {"local_motion_strength": 2.01},
        {"local_motion_strength": float("nan")},
        {"local_motion_strength": float("inf")},
        {"local_motion_strength": float("-inf")},
        {"local_motion_strength": True},
        {"local_motion_strength": "1.0"},
        {"local_enable_atmosphere": 1},
        {"local_enable_atmosphere": "false"},
        {"enable_llm_tool": 1},
    ],
)
def test_config_rejects_invalid_values(bad_raw: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        PluginConfig.from_dict(bad_raw)


def test_config_from_dict_rejects_non_mapping() -> None:
    with pytest.raises(ValueError):
        PluginConfig.from_dict(["not", "a", "dict"])  # type: ignore[arg-type]


async def test_cooldown_daily_quota_rollover_and_invalid_image_no_penalty(
    tmp_path: Path,
) -> None:
    clock = FakeClock()
    cfg = PluginConfig(
        worker_token=TEST_TOKEN,
        user_cooldown_sec=30,
        daily_limit_per_user=2,
    )
    storage = TempStorageCleaner(tmp_path, ttl_sec=cfg.temp_file_ttl_sec, time_fn=clock.now)
    qm = QueueManager(
        cfg,
        storage,
        local_engine=DummyLocalEngine(),
        media_processor=PassThroughMediaProcessor(),
        time_fn=clock.now,
        date_fn=clock.today,
    )
    valid_png = b"\x89PNG\r\n\x1a\nfake-image-content"

    # 非法图片必须在扣减冷却和配额前被拦截
    with pytest.raises(ImageValidationError):
        await qm.submit_task("user_a", b"not-an-image", force_local=True)

    snap_before = qm.get_status_snapshot(user_id="user_a")
    assert snap_before["user"]["daily_used"] == 0
    assert snap_before["user"]["cooldown_remaining_sec"] == 0.0
    assert TEST_TOKEN not in json.dumps(snap_before)

    # 第 1 次合法请求成功
    res1 = await qm.submit_task("user_a", valid_png, force_local=True)
    assert res1.engine == EngineKind.LOCAL_25D

    # 冷却期内再次请求触发 CooldownActiveError
    clock.advance(10.0)
    with pytest.raises(CooldownActiveError) as exc_cd:
        await qm.submit_task("user_a", valid_png, force_local=True)
    assert exc_cd.value.remaining_sec == pytest.approx(20.0)

    # 不同用户互不影响冷却
    res_b = await qm.submit_task("user_b", valid_png, force_local=True)
    assert res_b.engine == EngineKind.LOCAL_25D

    # 冷却结束后第 2 次合法请求成功
    clock.advance(20.0)
    res2 = await qm.submit_task("user_a", valid_png, force_local=True)
    assert res2.engine == EngineKind.LOCAL_25D

    # 再过冷却期但超过当日配额（2/2）触发 QuotaExceededError
    clock.advance(35.0)
    with pytest.raises(QuotaExceededError) as exc_quota:
        await qm.submit_task("user_a", valid_png, force_local=True)
    assert exc_quota.value.limit == 2
    assert exc_quota.value.used == 2

    # 跨自然日自动清零配额
    clock.next_day()
    snap_new_day = qm.get_status_snapshot(user_id="user_a")
    assert snap_new_day["user"]["daily_used"] == 0
    assert snap_new_day["user"]["daily_remaining"] == 2

    res3 = await qm.submit_task("user_a", valid_png, force_local=True)
    assert res3.engine == EngineKind.LOCAL_25D
    await qm.close()


async def test_zero_cooldown_and_zero_daily_limit_means_unlimited(tmp_path: Path) -> None:
    clock = FakeClock()
    cfg = PluginConfig(
        worker_token=TEST_TOKEN,
        user_cooldown_sec=0,
        daily_limit_per_user=0,
    )
    storage = TempStorageCleaner(tmp_path, ttl_sec=cfg.temp_file_ttl_sec, time_fn=clock.now)
    qm = QueueManager(
        cfg,
        storage,
        local_engine=DummyLocalEngine(),
        media_processor=PassThroughMediaProcessor(),
        time_fn=clock.now,
        date_fn=clock.today,
    )
    valid_png = b"\x89PNG\r\n\x1a\nfake"

    for _ in range(5):
        res = await qm.submit_task("user_unlimited", valid_png, force_local=True)
        assert res.engine == EngineKind.LOCAL_25D

    snap = qm.get_status_snapshot(user_id="user_unlimited")
    assert snap["user"]["daily_limit"] == 0
    assert snap["user"]["daily_remaining"] is None
    assert snap["user"]["daily_used"] == 5
    await qm.close()
