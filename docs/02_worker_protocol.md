# 02. Colab Worker 反向连接与媒体下发 HTTP 协议契约（v0.1）

本文档定义 `core/worker_server.py`（4C4G 服务端）与 `colab/`（Colab Pro GPU 端）之间的反向连接 HTTP 协议，以及面向 QQ 官方机器人的签名媒体下载接口。

---

## 1. 路由基地址与反代映射（方式 A）

- **插件本机监听**：`http://127.0.0.1:6190`
- **公网对外基地址**：`https://<ASTRBOT_DOMAIN>/_l2d_api`
- **Caddy 方式 A 剥离规则**：Caddy 使用 `handle_path /_l2d_api/* { reverse_proxy 127.0.0.1:6190 }`，会将公网路径中的 `/_l2d_api` 前缀剥离后转发至插件服务。例如：
  - 公网请求 `POST https://<ASTRBOT_DOMAIN>/_l2d_api/worker/poll`
  - 插件收到 `POST /worker/poll`

---

## 2. 鉴权与签名规范

### 2.1 Worker 接口鉴权（`/worker/*`）
所有 `/worker/*` 端点必须在 HTTP Header 中携带静态 Bearer Token：

```http
Authorization: Bearer <WORKER_TOKEN>
```

- 服务端必须使用 `hmac.compare_digest()` 进行常量时间比对，防止计时侧信道攻击；
- 若 `worker_token` 为空或未配置，服务端拒绝全部 `/worker/*` 请求并返回 `503` 或 `401`，严禁放行无密码访问；
- 鉴权失败统一返回 `401 Unauthorized` 与错误码 `ERR_UNAUTHORIZED`。

### 2.2 媒体下载接口签名（`GET /media/{media_id}`）
为兼容 QQ 官方机器人（无法自定义 `Authorization` 请求头），媒体下载采用 URL Query 短期 HMAC-SHA256 签名：

```text
GET /media/{media_id}?sig=<hex_digest>&exp=<unix_timestamp>
```

- 派生签名密钥：`media_key = HMAC-SHA256(key=worker_token, msg="astrbot-live2d-media-v1")`
- 待签名消息：`payload = f"{media_id}:{exp}"`（UTF-8）
- 签名值：`sig = HMAC-SHA256(key=media_key, msg=payload).hexdigest()`
- 校验顺序：
  1. 校验 `exp` 为整数且 `now <= exp`（否则返回 `410 Gone` / `ERR_MEDIA_EXPIRED`）；
  2. 以常量时间比对 `sig`（不匹配返回 `403 Forbidden` / `ERR_INVALID_SIGNATURE`）；
  3. 校验 `media_id` 合法格式（仅 `[a-zA-Z0-9_-]`，严禁路径穿越）且对应文件存在（不存在返回 `404 Not Found`）。

---

## 3. 端点详细契约

### 3.1 `GET /health`
轻量存活探针（不泄露敏感配置、Token 或内部路径）。

- **鉴权**：无
- **响应 `200 OK`**：
```json
{
  "status": "ok",
  "service": "astrbot-live2d",
  "worker_online": true
}
```

---

### 3.2 `POST /worker/heartbeat`
Colab Worker 周期性（建议每 `10s`）上报在线状态与 GPU 负载。服务端超过 `heartbeat_timeout_sec`（默认 `30s`）未收到心跳即判定 Worker 离线。

- **鉴权**：`Authorization: Bearer <WORKER_TOKEN>`
- **请求体（`application/json`）**：
```json
{
  "worker_id": "colab-pro-worker-01",
  "gpu_name": "Tesla T4",
  "vram_free_mb": 12800,
  "loaded_models": ["liveportrait_anime"],
  "idle_sec": 45.2,
  "status": "ready"
}
```
  > 注：`status` 可为 `"ready"`、`"busy"` 或 `"draining"`（当 Colab 即将触发空闲 `runtime.unassign()` 前主动告知服务端立即切回降级，避免新任务下发到即将释放的运行时）。
- **响应 `200 OK`**：
```json
{
  "ok": true,
  "server_time": 1766740000.12,
  "recommended_heartbeat_sec": 10,
  "recommended_poll_sec": 20
}
```

---

### 3.3 `POST /worker/poll`
Colab Worker 主动长轮询获取下一个待渲染任务。长轮询单次超时建议 `<= 25s`（默认 `20s`），远低于 Caddy `read_timeout 120s`。

- **鉴权**：`Authorization: Bearer <WORKER_TOKEN>`
- **请求体（`application/json`）**：
```json
{
  "worker_id": "colab-pro-worker-01",
  "timeout_sec": 20,
  "supported_motions": ["idle", "blink", "smile", "nod", "wink"]
}
```
- **响应（有任务）`200 OK`**：
```json
{
  "task_id": "t_20261226_8f3a1c90",
  "motion": "smile",
  "output_format": "mp4",
  "max_image_side": 720,
  "input_path": "/worker/tasks/t_20261226_8f3a1c90/input",
  "deadline_ts": 1766740090.0
}
```
  > 注：服务端在返回 `200 OK` 时自动将任务状态标记为 `dispatched` 并启动单任务超时倒计时（`gpu_task_timeout_sec`，默认 `90s`）。
- **响应（轮询超时无任务）`204 No Content`**：空响应体。Worker 收到 `204` 后检查自身空闲时长，未达 `IDLE_UNASSIGN_MINUTES` 则继续下一轮 `poll`。

---

### 3.4 `GET /worker/tasks/{task_id}/input`
Worker 拉取指定任务经服务端预校验与缩放（最长边 `<= max_image_side`）后的原始输入图片。

- **鉴权**：`Authorization: Bearer <WORKER_TOKEN>`
- **响应 `200 OK`**：
  - `Content-Type`: `image/png` 或 `image/jpeg`
  - `X-Task-Id`: `<task_id>`
  - Body：图片二进制流
- **异常响应**：
  - `404 Not Found` (`ERR_TASK_NOT_FOUND`)：任务不存在
  - `410 Gone` (`ERR_TASK_EXPIRED`)：任务已超时并已触发降级，Worker 应直接丢弃无需继续推理

---

### 3.5 `POST /worker/tasks/{task_id}/result`
Worker 完成 LivePortrait 推理与 MP4/GIF 封装后回传渲染成品。

- **鉴权**：`Authorization: Bearer <WORKER_TOKEN>`
- **请求头**：
  - `Content-Type`: `video/mp4` 或 `image/gif`
  - `X-Output-Format`: `mp4` 或 `gif`
  - `X-Render-Ms`: 推理耗时毫秒数（可选，用于监控日志）
  - Body：成品视频/动图二进制流（受 Caddy `request_body max_size 32MB` 限制）
- **响应 `200 OK`**：
```json
{
  "ok": true,
  "task_id": "t_20261226_8f3a1c90",
  "media_id": "m_9e7c2b10a4d1",
  "bytes_received": 482910
}
```
- **异常响应**：
  - `404 Not Found` (`ERR_TASK_NOT_FOUND`)
  - `410 Gone` (`ERR_TASK_EXPIRED`)：任务已超时降级，结果被安全丢弃
  - `413 Payload Too Large` (`ERR_PAYLOAD_TOO_LARGE`)：文件超过大小上限

---

### 3.6 `POST /worker/tasks/{task_id}/fail`
当 Colab 侧发生推理异常（例如过肩侧颜无法检测人脸、显存不足等）时，立即上报失败，避免服务端傻等 90 秒超时。

- **鉴权**：`Authorization: Bearer <WORKER_TOKEN>`
- **请求体（`application/json`）**：
```json
{
  "error_code": "ERR_NO_FACE_DETECTED",
  "message": "No frontal face landmarks detected for LivePortrait driving.",
  "fallback_recommended": true
}
```
- **响应 `200 OK`**：
```json
{
  "ok": true,
  "task_id": "t_20261226_8f3a1c90",
  "fallback_triggered": true
}
```
- **服务端动作**：若 `fallback_recommended == true` 且 `enable_local_fallback == true`，立即无缝触发 4C4G 本地 CPU 2.5D 引擎接管同一 `task_id`。

---

### 3.7 `GET /media/{media_id}?sig=<hex>&exp=<unix_ts>`
面向 QQ 官方机器人与外部拉取客户端的短期签名媒体下载接口。

- **鉴权**：Query HMAC-SHA256 签名（见第 2.2 节）
- **响应 `200 OK`**：
  - `Content-Type`: `video/mp4` 或 `image/gif`
  - `Content-Length`: `<bytes>`
  - `Cache-Control`: `private, max-age=300`
  - `X-Content-Type-Options`: `nosniff`
  - Body：媒体文件流
- **异常响应**：
  - `403 Forbidden` (`ERR_INVALID_SIGNATURE`)
  - `410 Gone` (`ERR_MEDIA_EXPIRED`)
  - `404 Not Found` (`ERR_MEDIA_EXPIRED` 或文件已清理)

---

## 4. 标准化错误响应体与错误码表

所有非 2xx JSON 响应统一采用以下结构：

```json
{
  "ok": false,
  "error_code": "ERR_UNAUTHORIZED",
  "message": "Invalid or missing bearer token."
}
```

| 错误码 | 典型 HTTP 状态码 | 含义 | 是否触发本地 2.5D 降级 |
| :--- | :--- | :--- | :--- |
| `ERR_UNAUTHORIZED` | `401` | 缺少或无效的 `Authorization: Bearer` 令牌 | 否（鉴权拒绝） |
| `ERR_INVALID_SIGNATURE` | `403` | `/media/{media_id}` 签名校验失败 | 否 |
| `ERR_TASK_NOT_FOUND` | `404` | 指定 `task_id` 不存在 | 否 |
| `ERR_TASK_EXPIRED` | `410` | 任务已超过 `gpu_task_timeout_sec` 或已完成 | 已在服务端触发 |
| `ERR_MEDIA_EXPIRED` | `410` / `404` | 签名过期或临时媒体已被 TTL 清理 | 否 |
| `ERR_PAYLOAD_TOO_LARGE` | `413` | 上传结果体积超出上限（32MB） | 视服务端策略 |
| `ERR_NO_FACE_DETECTED` | `200`（`/fail` 上报） | 图像未检出适合 LivePortrait 的正脸（如过肩侧颜/背影） | **是**（默认触发） |
| `ERR_GPU_OOM` | `200`（`/fail` 上报） | Colab 显存不足（可能与同机 8000 服务竞争显存） | **是**（默认触发） |
| `ERR_INFERENCE_FAILED` | `200`（`/fail` 上报） | LivePortrait 或 Worker 编码期发生未预期异常 | **是**（默认触发） |

---

## 5. 超时与状态机约定

1. **Worker 活性判定**：
   - `now - last_heartbeat_ts <= heartbeat_timeout_sec`（默认 `30s`）且最后上报 `status != "draining"` -> 视为 **在线**；
   - 否则视为 **离线**，新到达的 `/l2d` 任务不再进入 GPU 队列，直接评估降级。
2. **单任务端到端超时**：
   - GPU 任务自入队或派发开始计时，超过 `gpu_task_timeout_sec`（默认 `90s`）仍未收到 `/result` 或 `/fail` 时，服务端立即将任务标记为过期并转入 `fallback_running`（若 `enable_local_fallback=true`）；
   - 迟到的 `/result` 收到 `410 Gone`，不会覆盖已完成响应或污染队列状态。
3. **幂等性**：
   - 对已结束任务重复提交 `/result` 或 `/fail`，服务端安全返回 `410 Gone`，不产生二次回调或异常崩溃。
