"""astrbot-live2d 核心包（与 AstrBot 运行时完全解耦）。

子模块说明：
- `models`: 任务、Worker 心跳、媒体记录与标准错误码模型（Wave 1 已实现）。
- `config`: 插件配置解析、范围校验与脱敏表示（Wave 1 已实现）。
- `media_utils`: 图像校验/等比缩放、HMAC 链接签名、TTL 清理（Wave 1 已实现）
  与 FFmpeg 异步封装（Wave 2）。
- `queue_manager`: 任务调度、心跳超时判定、限流配额与双引擎降级编排（Wave 1 已实现）。
- `worker_server`: 仅绑定 `127.0.0.1:6190` 的 `aiohttp` 反向连接与签名媒体服务（Wave 1 已实现）。
- `local_engine`: 4C4G 纯 CPU 2.5D 渲染引擎（v3.5.1 双模生产版）。
- `anime_detector`: 纯 OpenCV DNN + NumPy 二次元人脸/眼睛检测与 YOLOv8 ONNX 动态头剥离。
"""

from __future__ import annotations

__all__ = [
    "anime_detector",
    "config",
    "local_engine",
    "media_utils",
    "models",
    "queue_manager",
    "worker_server",
]
