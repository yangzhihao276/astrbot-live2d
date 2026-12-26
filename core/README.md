# `core/` 核心引擎与协议模块

本目录承载 `astrbot-live2d` 的全部核心领域逻辑、反向连接 HTTP 服务、降级调度、本地 CPU 2.5D 渲染与媒体工具。

## 架构解耦原则

1. **零 AstrBot 运行时依赖**：`core/` 下任何模块严禁 `import astrbot`，保证在无 AstrBot 宿主的本地环境中可直接通过 `pytest` 完成全量离线单元测试。
2. **仅使用轻量化依赖**：仅允许依赖 Python 标准库、`aiohttp`、`Pillow`、`numpy`、`opencv-python-headless`、`PyYAML` 及外部 `ffmpeg` 可执行文件；严禁引入 `torch` 等重型框架。
3. **非阻塞与资源门控**：
   - 任何 CPU 密集型帧生成逻辑必须运行在 `asyncio.to_thread()` 中；
   - 任何外部 FFmpeg 调用必须使用 `asyncio.create_subprocess_exec()` 并限制 `-threads 2`；
   - 本地 2.5D 渲染与转码共享 `asyncio.Semaphore(1)`，防止 4C4G 宿主机发生 OOM 或 CPU 抢占。

## 模块职责清单

| 模块 | 目标阶段 | 核心职责 | 预计导出符号 |
| :--- | :--- | :--- | :--- |
| `models.py` | Wave 1 | 定义任务、引擎类型、动作预设、输出格式、Worker 心跳与媒体记录等纯数据模型 | `TaskStatus`, `EngineKind`, `OutputFormat`, `MotionPreset`, `RenderTask`, `WorkerHeartbeat`, `MediaRecord` |
| `config.py` | Wave 1 | 解析与校验 `_conf_schema.json` 配置项，提供类型安全默认值与脱敏日志序列化 | `PluginConfig` |
| `queue_manager.py` | Wave 1 | 管理待渲染任务队列、Colab 心跳活性检测、单用户冷却/日限额、GPU 超时与本地 2.5D 自动降级编排 | `QueueManager`, `QuotaExceededError`, `CooldownActiveError` |
| `worker_server.py` | Wave 1 | 基于 `aiohttp` 启动仅监听 `127.0.0.1:6190` 的 HTTP 服务，提供 Bearer 鉴权反向连接接口与 HMAC 签名媒体下载接口 | `WorkerHttpServer` |
| `local_engine.py` | Wave 2 | 4C4G 纯 CPU 2.5D 动效降级引擎：呼吸、发丝摇曳、2.5D 视差、正脸简易眨眼与可选轻量前景分离 | `Local25DEngine`, `LocalRenderOptions` |
| `media_utils.py` | Wave 1/2 | 图像校验/等比缩放、FFmpeg 异步编码（MP4/GIF 循环）、HMAC 媒体签名生成与验签、TTL 临时文件清理 | `MediaSigner`, `MediaProcessor`, `TempStorageCleaner` |

## 分层依赖方向

```text
main.py (AstrBot 薄壳)
  └── core/worker_server.py ──┐
  └── core/queue_manager.py ──┼──> core/local_engine.py ──> core/media_utils.py
                              └──> core/config.py, core/models.py
```

反向依赖（如 `models.py` 引用 `worker_server.py`）均视为架构违规。
