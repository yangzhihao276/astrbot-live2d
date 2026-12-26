"""Wave 1 单测：`MediaSigner`、`MediaProcessor`（图像预处理）与 `TempStorageCleaner`。"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import io
import os
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

from core.media_utils import (
    MAX_UPLOAD_BYTES,
    MEDIA_ID_PATTERN,
    MEDIA_KEY_CONTEXT,
    ImageValidationError,
    MediaProcessor,
    MediaSigner,
    TempStorageCleaner,
)
from core.models import OutputFormat, WorkerErrorCode

TEST_TOKEN = "test-worker-token-unit-only"


def _make_image_bytes(
    width: int,
    height: int,
    *,
    fmt: str = "PNG",
    mode: str = "RGB",
    exif_orientation: int | None = None,
) -> bytes:
    from PIL import Image

    color: tuple[int, ...] = (120, 180, 240, 200) if mode == "RGBA" else (120, 180, 240)
    img = Image.new(mode, (width, height), color)
    buf = io.BytesIO()
    save_kwargs: dict[str, object] = {}
    if exif_orientation is not None:
        exif = img.getexif()
        exif[274] = exif_orientation
        save_kwargs["exif"] = exif.tobytes()
    img.save(buf, format=fmt, **save_kwargs)
    return buf.getvalue()


# ------------------------------------------------------------------
# MediaSigner 测试
# ------------------------------------------------------------------
def test_media_signer_domain_separation_and_roundtrip() -> None:
    signer = MediaSigner(TEST_TOKEN)
    assert signer.is_configured is True
    assert TEST_TOKEN not in repr(signer)

    media_id = signer.generate_media_id()
    assert MEDIA_ID_PATTERN.fullmatch(media_id)
    assert media_id != signer.generate_media_id()

    exp = 1_766_741_000
    sig = signer.sign(media_id, exp)

    # 验证使用了域分离派生密钥，而非直接使用 worker_token 签名
    direct_sig = hmac.new(
        TEST_TOKEN.encode(),
        f"{media_id}:{exp}".encode(),
        hashlib.sha256,
    ).hexdigest()
    assert sig != direct_sig

    expected_key = hmac.new(
        TEST_TOKEN.encode(),
        MEDIA_KEY_CONTEXT,
        hashlib.sha256,
    ).digest()
    expected_sig = hmac.new(
        expected_key,
        f"{media_id}:{exp}".encode(),
        hashlib.sha256,
    ).hexdigest()
    assert sig == expected_sig

    ok, status, err = signer.verify(media_id, sig, exp, now=float(exp))
    assert (ok, status, err) == (True, 200, None)


def test_media_signer_verify_order_and_failure_modes() -> None:
    signer = MediaSigner(TEST_TOKEN)
    media_id = "m_abc123_XYZ-01"
    exp = 1_766_741_000
    valid_sig = signer.sign(media_id, exp)

    # 1. 空 token 拒绝签名且验签一律 403
    empty_signer = MediaSigner("")
    assert empty_signer.is_configured is False
    with pytest.raises(ValueError):
        empty_signer.sign(media_id, exp)
    assert empty_signer.verify(media_id, valid_sig, exp, now=exp - 10) == (
        False,
        403,
        WorkerErrorCode.INVALID_SIGNATURE,
    )

    # 1. 缺 sig / 非整数 exp / bool exp -> 403
    assert signer.verify(media_id, None, exp, now=exp - 10) == (
        False,
        403,
        WorkerErrorCode.INVALID_SIGNATURE,
    )
    assert signer.verify(media_id, valid_sig, None, now=exp - 10) == (
        False,
        403,
        WorkerErrorCode.INVALID_SIGNATURE,
    )
    assert signer.verify(media_id, valid_sig, "not-an-int", now=exp - 10) == (
        False,
        403,
        WorkerErrorCode.INVALID_SIGNATURE,
    )
    assert signer.verify(media_id, valid_sig, True, now=exp - 10) == (
        False,
        403,
        WorkerErrorCode.INVALID_SIGNATURE,
    )

    # 2. 过期优先于签名错误返回 410 ERR_MEDIA_EXPIRED
    assert signer.verify(media_id, "tampered-sig", exp, now=exp + 0.1) == (
        False,
        410,
        WorkerErrorCode.MEDIA_EXPIRED,
    )

    # 3. 未过期但篡改签名或篡改 media_id -> 403 ERR_INVALID_SIGNATURE
    assert signer.verify(media_id, "0" * 64, exp, now=exp - 10) == (
        False,
        403,
        WorkerErrorCode.INVALID_SIGNATURE,
    )
    assert signer.verify("m_other_id", valid_sig, exp, now=exp - 10) == (
        False,
        403,
        WorkerErrorCode.INVALID_SIGNATURE,
    )

    # 4. 纵深防御：即使直接用派生密钥签了非法路径穿越 ID，也拦截并返回 404 ERR_MEDIA_EXPIRED
    bad_id = "../secret.txt"
    derived_key = hmac.new(
        TEST_TOKEN.encode(),
        MEDIA_KEY_CONTEXT,
        hashlib.sha256,
    ).digest()
    forged_valid_sig = hmac.new(
        derived_key,
        f"{bad_id}:{exp}".encode(),
        hashlib.sha256,
    ).hexdigest()
    assert signer.verify(bad_id, forged_valid_sig, exp, now=exp - 10) == (
        False,
        404,
        WorkerErrorCode.MEDIA_EXPIRED,
    )


def test_media_signer_build_signed_url() -> None:
    signer = MediaSigner(TEST_TOKEN)
    media_id = signer.generate_media_id()
    url = signer.build_signed_url(
        "https://example.com/_l2d_api/",
        media_id,
        ttl_sec=600,
        now=1_766_740_000.5,
    )
    parsed = urlsplit(url)
    query = parse_qs(parsed.query)

    assert parsed.scheme == "https"
    assert parsed.netloc == "example.com"
    assert parsed.path == f"/_l2d_api/media/{media_id}"
    assert query["exp"] == ["1766740600"]

    ok, status, err = signer.verify(
        media_id,
        query["sig"][0],
        query["exp"][0],
        now=1_766_740_300.0,
    )
    assert (ok, status, err) == (True, 200, None)


# ------------------------------------------------------------------
# MediaProcessor（图像预处理）测试
# ------------------------------------------------------------------
async def test_media_processor_resize_exif_and_format_normalization() -> None:
    from PIL import Image

    processor = MediaProcessor(max_image_side=720, ffmpeg_threads=2)

    # 超大图等比缩放：1440x720 -> 720x360
    big_png = _make_image_bytes(1440, 720, fmt="PNG", mode="RGBA")
    out_bytes, mime = await processor.prepare_image_async(big_png)
    assert mime == "image/png"
    with Image.open(io.BytesIO(out_bytes)) as result_img:
        assert result_img.size == (720, 360)
        assert result_img.mode == "RGBA"

    # EXIF Orientation=6 (90 度旋转)：原始 400x200 旋转后应变为 200x400 且输出 image/jpeg
    rotated_jpg = _make_image_bytes(400, 200, fmt="JPEG", mode="RGB", exif_orientation=6)
    jpg_bytes, jpg_mime = MediaProcessor.validate_and_resize_image(
        rotated_jpg, max_image_side=720
    )
    assert jpg_mime == "image/jpeg"
    with Image.open(io.BytesIO(jpg_bytes)) as result_jpg:
        assert result_jpg.size == (200, 400)


def test_media_processor_rejects_empty_oversize_bomb_and_invalid_formats() -> None:
    # 空载荷
    with pytest.raises(ImageValidationError):
        MediaProcessor.validate_and_resize_image(b"")

    # 超过 32MB 上限
    with pytest.raises(ImageValidationError):
        MediaProcessor.validate_and_resize_image(b"x" * (MAX_UPLOAD_BYTES + 1))

    # 损坏二进制
    with pytest.raises(ImageValidationError):
        MediaProcessor.validate_and_resize_image(b"definitely-not-an-image")

    # 不在白名单内的格式（如 GIF 作为静态原图输入）
    gif_bytes = _make_image_bytes(64, 64, fmt="GIF", mode="RGB")
    with pytest.raises(ImageValidationError):
        MediaProcessor.validate_and_resize_image(gif_bytes)

    # 像素上限防解压炸弹拦截：500x500=250,000 > max_pixels=100,000
    bomb_png = _make_image_bytes(500, 500, fmt="PNG", mode="RGB")
    with pytest.raises(ImageValidationError, match="pixel count"):
        MediaProcessor.validate_and_resize_image(bomb_png, max_pixels=100_000)


# ------------------------------------------------------------------
# TempStorageCleaner 测试
# ------------------------------------------------------------------
def test_temp_storage_cleaner_path_traversal_and_ttl_cleanup(tmp_path: Path) -> None:
    now_box = [1_766_740_000.0]
    cleaner = TempStorageCleaner(tmp_path, ttl_sec=60, time_fn=lambda: now_box[0])

    assert cleaner.inputs_dir.is_dir()
    assert cleaner.media_dir.is_dir()

    # 严禁路径穿越
    with pytest.raises(ValueError):
        cleaner.save_input_image("../escape", b"data")
    with pytest.raises(ValueError):
        cleaner.allocate_media_path("../../etc/passwd", OutputFormat.MP4)
    with pytest.raises(ValueError):
        cleaner.register_media("m_valid", tmp_path / "outside.mp4", "video/mp4")
    assert cleaner.get_media_record("../escape") is None

    # 登记两个媒体文件：一个短 TTL，一个长 TTL
    rec_short = cleaner.save_media_bytes(
        "m_short_01",
        b"short-video",
        OutputFormat.MP4,
        ttl_sec=30,
    )
    rec_long = cleaner.save_media_bytes(
        "m_long_02",
        b"long-gif",
        OutputFormat.GIF,
        ttl_sec=120,
    )
    # 额外放一个过期输入图孤儿文件
    orphan_input = cleaner.save_input_image("t_orphan_01", b"input-png")
    old_mtime = now_box[0] - 10
    os.utime(orphan_input, (old_mtime, old_mtime))

    assert cleaner.get_media_record("m_short_01") is not None
    assert cleaner.get_media_record("m_long_02") is not None

    # 推进 75 秒：清理 m_short_01 (ttl=30) 与 orphan_input (mtime超60s)，保留 m_long_02 (ttl=120)
    now_box[0] += 75.0
    removed = cleaner.cleanup_once()
    assert removed == 2
    assert not Path(rec_short.file_path).exists()
    assert not orphan_input.exists()
    assert Path(rec_long.file_path).exists()
    assert cleaner.get_media_record("m_short_01") is None
    assert cleaner.get_media_record("m_long_02") is not None


async def test_temp_storage_cleaner_background_loop_start_and_stop(tmp_path: Path) -> None:
    now_box = [1_766_740_000.0]
    cleaner = TempStorageCleaner(tmp_path, ttl_sec=10, time_fn=lambda: now_box[0])
    rec = cleaner.save_media_bytes("m_bg_01", b"bytes", OutputFormat.MP4, ttl_sec=5)

    cleaner.start(interval_sec=0.02)
    # 幂等重复 start 不报错
    cleaner.start(interval_sec=0.02)
    try:
        now_box[0] += 20.0
        for _ in range(40):
            if not Path(rec.file_path).exists():
                break
            await asyncio.sleep(0.01)
        assert not Path(rec.file_path).exists()
    finally:
        await cleaner.stop()
        # 幂等重复 stop
        await cleaner.stop()
