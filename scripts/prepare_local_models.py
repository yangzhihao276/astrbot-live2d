"""离线准备本地 CPU Live2D v3.5.1 二次元检测 ONNX 模型（零 `onnx`/`torch` 依赖）。

用法示例：
    python scripts/prepare_local_models.py --output-dir ./models
    python scripts/prepare_local_models.py --output-dir ./models --mirror https://hf-mirror.com

说明：
- 从 Hugging Face（或指定 `--mirror` 镜像）下载：
  - `deepghs/anime_face_detection` (`face_detect_v1.4_n/model.onnx`)
  - `deepghs/anime_eye_detection` (`eye_detect_v1.0_n/model.onnx`)
- 调用 `core.anime_detector.strip_yolov8_onnx_head`（纯 Python protobuf）剥离动态锚点解码尾端
  输入为 `[1, 3, 640, 640]`，产出 `anime_face_n_raw640.onnx` 与 `anime_eye_n_raw640.onnx`；
- 校验输出文件大小并自动清理原始未剥头下载文件。
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from core.anime_detector import (  # noqa: E402
    EYE_MODEL_FILENAME,
    FACE_MODEL_FILENAME,
    INPUT_SIZE,
    strip_yolov8_onnx_head,
)

DEFAULT_MIRROR = "https://huggingface.co"
_MIN_MODEL_BYTES = 1024 * 1024  # 1 MiB 最低合理大小护栏
_DOWNLOAD_TIMEOUT_SEC = 120.0

_MODEL_SPECS: tuple[tuple[str, str, str], ...] = (
    (
        "deepghs/anime_face_detection",
        "face_detect_v1.4_n/model.onnx",
        FACE_MODEL_FILENAME,
    ),
    (
        "deepghs/anime_eye_detection",
        "eye_detect_v1.0_n/model.onnx",
        EYE_MODEL_FILENAME,
    ),
)


def _download_file(url: str, dst_path: Path, timeout_sec: float = _DOWNLOAD_TIMEOUT_SEC) -> int:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "astrbot-live2d-model-prep/1.0"})
    total = 0
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp, dst_path.open("wb") as fp:
        while True:
            chunk = resp.read(65536)
            if not chunk:
                break
            fp.write(chunk)
            total += len(chunk)
    return total


def prepare_models(
    output_dir: Path | str,
    *,
    mirror: str = DEFAULT_MIRROR,
) -> list[dict[str, object]]:
    """下载并剥离双 YOLOv8 ONNX 模型，返回每个模型的处理摘要。"""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_url = mirror.strip().rstrip("/")
    if not base_url.startswith(("http://", "https://")):
        raise ValueError(f"Invalid mirror URL: {mirror!r}")

    summaries: list[dict[str, object]] = []
    for repo_id, remote_path, local_name in _MODEL_SPECS:
        url = f"{base_url}/{repo_id}/resolve/main/{remote_path}"
        raw_path = out_dir / f".raw_{local_name}.tmp"
        dst_path = out_dir / local_name
        try:
            print(f"[download] {repo_id}/{remote_path} -> {dst_path.name}")
            raw_bytes = _download_file(url, raw_path)
            if raw_bytes < _MIN_MODEL_BYTES:
                raise RuntimeError(
                    f"Downloaded file too small ({raw_bytes} bytes) from {repo_id}/{remote_path}"
                )
            stats = strip_yolov8_onnx_head(raw_path, dst_path, input_size=INPUT_SIZE)
            final_bytes = dst_path.stat().st_size
            if final_bytes < _MIN_MODEL_BYTES:
                raise RuntimeError(
                    f"Stripped ONNX model unexpectedly small ({final_bytes} bytes): {dst_path.name}"
                )
            summary: dict[str, object] = {
                "repo_id": repo_id,
                "output_file": local_name,
                "raw_bytes": raw_bytes,
                "final_bytes": final_bytes,
                **stats,
            }
            summaries.append(summary)
            print(
                f"[ready] {local_name}: {final_bytes / (1024 * 1024):.2f} MiB, "
                f"nodes {stats['nodes_before']} -> {stats['nodes_after']}, "
                f"outputs={stats['outputs']}"
            )
        finally:
            if raw_path.exists():
                raw_path.unlink(missing_ok=True)
    return summaries


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="下载并剥离本地 CPU Live2D v3.5.1 所需的 YOLOv8 ONNX 检测模型。"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("models"),
        help="模型输出目录（默认 ./models）",
    )
    parser.add_argument(
        "--mirror",
        type=str,
        default=DEFAULT_MIRROR,
        help="Hugging Face 基础域名或镜像（如 https://hf-mirror.com）",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        prepare_models(args.output_dir, mirror=args.mirror)
    except Exception as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
