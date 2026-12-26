# 01. 系统架构与 4C4G 资源/降级设计

## 1. 总体拓扑与职责边界

`astrbot-live2d` 采用「**轻量插件主机（4C4G） + 弹性算力节点（Colab Pro GPU） + 纯 CPU 本地降级**」混合架构，在不改动现有 DNS 与防火墙规则的前提下实现高画质动效与 7×24 高可用：

1. **AstrBot 插件薄壳（`main.py`）**：仅处理指令解析（`/l2d`、`/l2d local`、`/l2d status`）、可选 LLM Tool 注册、从聊天事件拉取原图与按平台回发媒体。
2. **核心领域层（`core/`）**：与 AstrBot 运行时完全解耦，负责任务队列、单用户冷却/日限额、心跳判定、本地 `127.0.0.1:6190` 反向连接服务、HMAC 媒体下发与本地 2.5D CPU 降级渲染。
3. **Caddy 方式 A 反代层**：在现有 `<ASTRBOT_DOMAIN>` 的 443 自动 HTTPS 站点下增加 `handle_path /_l2d_api/* { reverse_proxy 127.0.0.1:6190 }`，零新增域名、零新增公网端口。
4. **Colab Pro GPU Worker（`colab/`）**：运行 LivePortrait（动漫模式），通过 HTTPS 主动轮询服务端任务，不占 Colab 本地端口（可与已有 `8000` 端口服务共存），模型与驱动模板缓存于 Google Drive，空闲自动调用 `google.colab.runtime.unassign()` 省 Compute Units。

---

## 2. 端到端数据流时序图

### 2.1 主路径：Colab Pro 在线（LivePortrait GPU 渲染）

```mermaid
sequenceDiagram
    participant U as QQ / 聊天平台用户
    participant A as AstrBot + main.py
    participant Q as core/queue_manager
    participant S as core/worker_server (127.0.0.1:6190)
    participant C as Caddy (443 /_l2d_api/*)
    participant G as Colab Pro (LivePortrait GPU)

    G->>C: POST /_l2d_api/worker/heartbeat (Bearer Token)
    C->>S: POST /worker/heartbeat
    S->>Q: 更新 Worker 在线与心跳时间戳
    S-->>G: 200 OK

    U->>A: /l2d smile [附图/引用图]
    A->>Q: 校验冷却/日限额 -> 缩放 <=720px -> 入队 task_id
    G->>C: POST /_l2d_api/worker/poll (长轮询)
    C->>S: POST /worker/poll
    S-->>G: 200 OK {task_id, motion="smile", format="mp4", ...}

    G->>C: GET /_l2d_api/worker/tasks/{task_id}/input
    C->>S: GET /worker/tasks/{task_id}/input
    S-->>G: 200 OK (原始预处理图片二进制)

    Note over G: GPU LivePortrait 动漫模式推理 + 封装循环 MP4/GIF
    G->>C: POST /_l2d_api/worker/tasks/{task_id}/result
    C->>S: POST /worker/tasks/{task_id}/result
    S->>Q: 落盘媒体并唤醒等待任务 (media_id)
    Q-->>A: RenderResult(engine=colab_liveportrait, media_id)
    A-->>U: 发送短期签名 HTTPS 媒体链接或本地文件
```

### 2.2 降级路径：Colab 离线 / 超时 / 无正脸回退（4C4G 本地 CPU 2.5D）

```mermaid
sequenceDiagram
    participant U as QQ / 聊天平台用户
    participant A as AstrBot + main.py
    participant Q as core/queue_manager
    participant L as core/local_engine (Semaphore=1)
    participant M as core/media_utils (FFmpeg -threads 2)

    U->>A: /l2d [附图] 或 /l2d local
    A->>Q: 提交任务（校验冷却与日限额）
    alt Colab 离线 / 心跳超 30s / 强制 local
        Q->>Q: 直接路由至 local_25d
    else Colab 在线但 90s 超时或回调 ERR_NO_FACE_DETECTED
        Q->>Q: 标记 fallback_reason 并切换至 local_25d
    end

    Q->>L: acquire Semaphore(1) -> asyncio.to_thread(render_frames)
    Note over L: numpy + cv2.remap 呼吸/发丝摇曳/2.5D视差/正脸简易眨眼 (RAM < 350MB)
    L->>M: 异步子进程 ffmpeg -threads 2 编码循环 MP4 或 GIF
    M-->>Q: 落盘媒体文件 + 生成 HMAC 短期签名链接
    Q-->>A: RenderResult(engine=local_25d, fallback_reason)
    A-->>U: 返回动图（并简短提示已使用本地 2.5D 引擎）
```

---

## 3. 4C4G 服务器内存与 CPU 资源预算

4C4G 云主机需稳定承载操作系统、Caddy、AstrBot 及已有插件，本插件严格遵守以下资源预算红线：

| 组件 / 环节 | 常驻内存预算 | 单任务峰值内存 | CPU 与并发约束 |
| :--- | :--- | :--- | :--- |
| 插件常驻（`main.py` + `aiohttp` + 队列） | <= 35 MB | <= 50 MB | 纯异步 I/O，不阻塞事件循环 |
| 图像预处理（Pillow 校验 + 等比缩放 <=720px） | 0 MB | <= 30 MB | 单图读取并即时释放缓冲 |
| 本地 2.5D 引擎（`numpy` + `cv2.remap`） | 0 MB | <= 220 MB | `Semaphore(1)` 严格串行；运行于 `asyncio.to_thread`；逐帧流式写入 FFmpeg 管道，禁止全帧数组常驻内存 |
| FFmpeg 转码子进程（MP4 H.264 / GIF 调色板） | 0 MB | <= 100 MB | 强制 `-threads 2`；与本地引擎共享串行门控 |
| **本地降级任务总计峰值** | **<= 35 MB** | **<= 350 MB** | **不安装 PyTorch，CPU 占用可控，保障 AstrBot 响应** |

关键省内存实现约束（Wave 2 必须落实）：
- 严禁将所有输出帧（如 72 帧 `720x720x3`）全部缓存在 Python `list` 中再编码，必须采用 `stdin` rawvideo 管道流式喂给 `ffmpeg` 子进程；
- 默认 `local_enable_matting = false`，避免在低配 CPU 上引入高耗时/高内存抠图开销；
- 临时输入与输出文件按 `temp_file_ttl_sec`（默认 `1800s`）定时清扫，防止磁盘膨胀。

---

## 4. 双引擎路由与自动降级策略矩阵

| 触发场景 | `enable_local_fallback = true`（默认） | `enable_local_fallback = false` |
| :--- | :--- | :--- |
| `/l2d local [gif]` 显式指定 | 直接走 `local_25d` 引擎 | 仍允许走 `local_25d`（用户主动请求） |
| Colab 在线（最近心跳 <= `30s`）且正常回传 | 走 `colab_liveportrait` 主引擎 | 走 `colab_liveportrait` 主引擎 |
| Colab 离线或心跳超过 `heartbeat_timeout_sec`（默认 `30s`） | 无缝降级至 `local_25d` 并提示当前为本地 2.5D 模式 | 直接友好提示 GPU 引擎未启动 |
| GPU 派发后超过 `gpu_task_timeout_sec`（默认 `90s`）未完成 | 取消等待任务并无缝降级至 `local_25d` | 返回超时错误提示 |
| Colab 回调 `/fail` 且 `fallback_recommended: true`（如过肩侧颜导致 `ERR_NO_FACE_DETECTED` 或 `ERR_GPU_OOM`） | 自动降级至 `local_25d`（使用安全退化动效） | 返回具体可读失败原因 |
| Colab 回调 `/fail` 且 `fallback_recommended: false`（如损坏图片） | 不降级，直接向用户返回明确错误 | 直接返回明确错误 |

---

## 5. QQ 官方机器人（`qq_official`）与多平台媒体下发策略

QQ 官方机器人（`qq_official`）发送富媒体（视频/动图）时，要求媒体可通过**公网 HTTPS 直链**被腾讯侧拉取；而部分自建协议端（如 OneBot）支持直接发送本地文件路径。本插件采用双轨兼容策略：

1. **带 HMAC 短期签名的 HTTPS 直链（默认面向 `qq_official` 及远程拉取平台）**：
   - 借助方式 A 反代路径，拼接出：
     `https://<ASTRBOT_DOMAIN>/_l2d_api/media/{media_id}?sig=<hmac_hex>&exp=<unix_ts>`
   - **安全设计**：
     - 签名密钥由 `worker_token` 经 HMAC-SHA256 域分离派生（如 `HMAC(worker_token, "astrbot-live2d-media-v1")`），对外链接永不泄露原始 `worker_token`；
     - 链接具备短期有效期（默认与 `temp_file_ttl_sec` 对齐或更短，如 `600s ~ 1800s`），超时自动失效并返回 `410 Gone` / `404 Not Found`；
     - `media_id` 使用不可预测的加密随机 UUID/Hex，防止遍历枚举。
2. **本地文件路径直传（当 `public_base_url` 未配置或平台适配器支持本地文件时）**：
   - 直接将临时落盘的 MP4/GIF 绝对路径交给 AstrBot 消息组件发送。
3. **媒体格式与循环兼容**：
   - 默认输出 **MP4**（`libx264` + `-pix_fmt yuv420p` + `-movflags +faststart`），保证手机 QQ / PC QQ / 浏览器直接流畅解码；
   - 可选输出 **GIF**（两阶段 `palettegen` + `paletteuse` + `-loop 0` 无限循环），兼顾色彩质量与体积上限。
