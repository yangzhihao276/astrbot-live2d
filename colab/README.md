# `colab/` Google Colab Pro GPU Worker 规范与说明

本目录用于存放运行在 **Google Colab Pro（T4 / L4 GPU）** 上的 LivePortrait（动漫模式）反向连接 Worker 脚本与 Notebook（计划于 **Wave 4** 交付，当前为目录与规范定型阶段）。

---

## 1. 主动反向连接模式与 8000 端口共存

- **不监听任何 Colab 本地端口**：Colab Worker 仅作为出站 HTTPS 客户端，向 4C4G 服务器的 Caddy 方式 A 路径 `https://<ASTRBOT_DOMAIN>/_l2d_api/worker/*` 发送心跳与长轮询请求，无需配置 ngrok / cloudflared / frp 穿透。
- **与已有 `8000` 端口服务共存**：因 Worker 不绑定本地监听端口，可直接与同一 Colab 运行时中已占用的 `8000` 端口服务和平共存；仅需留意显存（VRAM）分配，并在推理完毕后适时调用 `torch.cuda.empty_cache()`。
- **统一鉴权**：所有请求携带 `Authorization: Bearer <WORKER_TOKEN>` 请求头（建议存入 Colab Secrets，切勿明文写入 Notebook 单元格）。

---

## 2. Google Drive 自动挂载（红线要求）

Colab Notebook 的**首个代码单元格**必须自动检查并挂载 Google Drive，避免每次重启运行时重复下载模型权重与驱动模板：

```python
import os
from google.colab import drive

if not os.path.exists("/content/drive/MyDrive"):
    drive.mount("/content/drive")
```

如浏览器弹出 OAuth 授权提示，请在完成授权并确认 `/content/drive/MyDrive` 可访问后再运行后续单元格。

---

## 3. Google Drive 缓存目录结构

所有持久化资产统一存放在 `/content/drive/MyDrive/astrbot_live2d/` 下：

```text
/content/drive/MyDrive/astrbot_live2d/
├── models/
│   ├── liveportrait/          # LivePortrait 动漫模式权重（首次拉取后永久复用）
│   └── insightface/           # 人脸检测/关键点权重缓存
├── driving_templates/         # 标准化动作驱动模板视频（对应 /l2d [动作] 参数）
│   ├── idle.mp4               # 默认待机：轻呼吸 + 自然眨眼 + 轻微头部摆动
│   ├── blink.mp4              # 眨眼特写
│   ├── smile.mp4              # 微笑 + 轻点头
│   ├── nod.mp4                # 轻点头回应
│   └── wink.mp4               # 单眼眨眼（Wink）
├── cache/                     # 运行时临时处理缓存（单任务结束后即时清理）
└── logs/                      # 可选 Worker 运行日志（不包含敏感 Token）
```

### 驱动模板存放规范
- **推荐规格**：分辨率 `512x512`（1:1 正脸居中）、帧率 `24fps` 或 `25fps`、时长 `2.5s ~ 4.0s`、首尾姿态尽量接近以利于循环播放。
- **命名约定**：文件名与 `core/models.py` 中 `MotionPreset` 枚举值严格一致（如 `idle.mp4`、`blink.mp4`、`smile.mp4`、`nod.mp4`、`wink.mp4`）。若请求动作缺少对应模板，自动回退至 `idle.mp4`。

---

## 4. 空闲超时自动释放 GPU（省 Compute Units 红线）

为避免长时间无任务空转浪费 Colab Pro Compute Units（CU），Worker 必须内置空闲计时器与自动释放机制：

1. 记录最近一次任务完成时间戳 `last_active_ts`（刚启动初始化完成时重置为当前时间）。
2. 当连续空闲时长超过 `IDLE_UNASSIGN_MINUTES`（建议默认 `20` 分钟，可按需配置为 `15 ~ 30` 分钟）且当前无正在执行的推理任务时：
   - 停止长轮询循环，打印释放日志；
   - 可选发送一次下线状态通知（或在超时 30s 后由服务器端心跳超时自动切换降级）；
   - 自动执行：
     ```python
     from google.colab import runtime
     runtime.unassign()
     ```
3. 运行时释放后，4C4G 侧插件在 `heartbeat_timeout_sec`（默认 30 秒）内感知离线，后续用户的 `/l2d` 请求将无缝降级至本地 CPU 2.5D 引擎，实现 7×24 可用与按需高画质 GPU 加速的平衡。

---

## 5. 所需配置项（Colab Secrets / 环境变量）

完整模板见 [../deploy/env.example](../deploy/env.example)，核心变量包括：
- `L2D_API_BASE`：`https://<ASTRBOT_DOMAIN>/_l2d_api`（无尾斜杠）
- `WORKER_TOKEN`：与 AstrBot 插件配置 `worker_token` 一致的随机高强度令牌
- `DRIVE_ROOT`：默认 `/content/drive/MyDrive/astrbot_live2d`
- `POLL_TIMEOUT_SEC`：长轮询超时，默认 `20` 秒
- `HEARTBEAT_INTERVAL_SEC`：心跳间隔，默认 `10` 秒
- `IDLE_UNASSIGN_MINUTES`：空闲自动释放 GPU 分钟数，默认 `20`
