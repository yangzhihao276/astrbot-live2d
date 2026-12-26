# `tests/` 离线测试策略与样图规范

本目录承载 `astrbot-live2d` 的全量离线测试套件，确保所有核心逻辑在**不依赖 AstrBot 运行时、不连接线上服务器、不消耗 Colab Pro GPU** 的前提下完成自动化回归验证。

---

## 1. 离线测试分层规划

| 测试类别 | 目标阶段 | 覆盖重点 |
| :--- | :--- | :--- |
| 领域与配置单测 | Wave 1 | `PluginConfig` 默认值与边界校验、脱敏输出、冷却与单用户日限额计数 |
| 协议与安全单测 | Wave 1 | 基于 `aiohttp` 测试客户端验证 Bearer 鉴权、心跳超时、长轮询（200/204）、上传结果/报错回调、HMAC 媒体签名与过期校验 |
| 降级路由单测 | Wave 1/2 | Colab 在线 -> 走 GPU；心跳超时 / 任务超时 / `ERR_NO_FACE_DETECTED` 失败回调 / `/l2d local` -> 自动无缝切换本地 2.5D |
| 本地 2.5D 引擎与资源测试 | Wave 2 | 合成测试图渲染循环 MP4/GIF、`Semaphore(1)` 并发互斥、FFmpeg `-threads 2` 参数校验、单任务内存峰值 < 350MB、不阻塞事件循环 |
| 插件薄壳 Mock 回归 | Wave 3 | Mock AstrBot 事件上下文，验证 `/l2d`、`/l2d local`、`/l2d status` 解析与 `qq_official` 签名 URL 回复拼接 |

---

## 2. 样图与边界测试规范

为同时验证主路径与降级路径，测试样图按两类准备：

1. **主路径样图（用于 LivePortrait GPU 端验证）**：
   - 正脸或微侧脸（偏航角 < 30°）二次元立绘或人像，五官清晰完整；
   - 用于验证 LivePortrait 动漫模式人脸检测、表情驱动与循环输出质量。
2. **边界与降级样图（用于验证异常回退与本地 2.5D 引擎）**：
   - 过肩侧颜、大幅低头/背影、纯风景/静物、超宽/超长纵横比、高分辨率大图（验证缩放至 `max_image_side=720`）；
   - 用于验证 Colab 无法检出人脸时返回 `ERR_NO_FACE_DETECTED` (`fallback_recommended: true`) 并无缝降级至本地 2.5D，以及本地引擎在无正脸时安全退化为呼吸+摇曳动效而不报错崩溃。
3. **版权与隐私要求**：
   - 仓库内自动单测优先使用程序动态生成的合成测试图（Pillow/NumPy 绘制），不提交含个人隐私或受版权限制的图片；
   - 本地手工联调用的真实二次元/人像样图请置于 `tmp/` 或 `data/`（已加入 `.gitignore`）。

---

## 3. 常用运行命令

```powershell
# 运行全量离线测试
pytest

# 指定单个测试文件并打印详细输出
pytest -vv tests/test_worker_server.py

# 使用 uv 运行测试与静态检查
uv run ruff check .
uv run pytest
```
