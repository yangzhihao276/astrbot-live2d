# astrbot-live2d

基于 **AstrBot v4.30+** 的图片转 Live2D 风格动图插件：支持 **Colab Pro（T4 / L4）+ LivePortrait（动漫模式）** 主动反向连接主引擎，并在 GPU 离线、超时或推理异常时无缝降级为 **4C4G 服务器纯本地 CPU 2.5D 引擎**。

---

## 当前进度与阶段状态

| 阶段 | 名称 | 状态 | 核心交付物 |
| :--- | :--- | :--- | :--- |
| **Wave 0** | 目录初始化、脱敏配置与协议契约定型 | **已完成** | 目录骨架、`AGENTS.md`、`_conf_schema.json`、`deploy/` 模板、`docs/` 架构与协议草案 |
| **Wave 1** | `core/` 领域模型、任务队列与反向连接 HTTP 服务 | **已完成** | `models.py`、`config.py`、`queue_manager.py`、`worker_server.py`、`media_utils.py` 及离线单测 |
| **Wave 2** | 4C4G 纯本地 CPU 2.5D 降级引擎与 FFmpeg 封装 | **已完成** | `local_engine.py`（呼吸/发丝摇曳/视差/简易眨眼、内存 < 350MB）及基准测试 |
| **Wave 3** | AstrBot 插件壳（`main.py`）与指令/媒体下发集成 | **已完成** | `/l2d` 指令组、可选 LLM Tool、`qq_official` 签名链接下发与端到端离线验证 |
| **Wave 4** | Colab Pro Worker Notebook 与线上联调部署 | **本地已完成（待线上授权）** | `colab/liveportrait_worker.py`、`colab/live2d_worker.ipynb`、`tests/test_colab_worker_client.py` 离线全通；线上 Caddy 方式 A 部署与实机联调待用户授权执行 |

---

## 项目定位与双引擎架构

本项目专为 **4C4G 轻量化云主机 + 已有 AstrBot / Caddy 环境 + 按需启停 Colab Pro GPU** 场景设计：
- **零重依赖入侵服务器**：服务器端严禁安装 PyTorch 等框架，常驻内存占用低；
- **零公网新端口 / 零新 DNS**：复用现有 Caddy 443 自动 HTTPS 域名，仅在同域名下增加 `/_l2d_api/*` 路径反代；
- **Colab 反向连接共存**：Colab 主动拉取任务，不占用 Colab 本地端口（可与 Colab 上已有 `8000` 端口服务共存），支持空闲自动调用 `google.colab.runtime.unassign()` 节省 Compute Units。

```text
+-----------------------+
| QQ / 聊天平台用户     |
| /l2d [动作] [gif]     |
+-----------+-----------+
            | 消息 / 图片 / 签名媒体链接
            v
+-------------------------------------------------------------------+
| 4C4G 云服务器                                                     |
|                                                                   |
|  +---------------------------+      +--------------------------+  |
|  | AstrBot v4.30+ 主进程     |      | Caddy (443 自动 HTTPS)   |  |
|  |  └─ astrbot-live2d 插件   |      |  https://<ASTRBOT_DOMAIN>|  |
|  |     ├─ main.py (指令薄壳) |      |   ├─ /_l2d_api/* --------+--+--+
|  |     ├─ core/queue_manager |      |   └─ /* -> AstrBot 6185  |  |  |
|  |     ├─ core/worker_server |<-----+--------------------------+  |  |
|  |     |  (127.0.0.1:6190)   |  本地反代（零新端口 / 零新 DNS）   |  |
|  |     └─ core/local_engine  |                                    |  |
|  |        (CPU 2.5D 降级引擎 |  <-- Colab 离线/超时/无正脸时降级  |  |
|  |         Semaphore(1),     |                                    |  |
|  |         FFmpeg -threads 2,|                                    |  |
|  |         Peak RAM < 350MB) |                                    |  |
|  +---------------------------+                                    |  |
+-------------------------------------------------------------------+  |
                                                                       |
      HTTPS 主动反向连接（Bearer Token 鉴权，不占 Colab 本地端口）     |
      POST /worker/heartbeat | /worker/poll | GET input | POST result  |
                                                                       v
                          +--------------------------------------------+
                          | Google Colab Pro (T4 / L4 GPU)             |
                          |  ├─ 启动自动挂载 /content/drive/MyDrive     |
                          |  ├─ LivePortrait（动漫模式）+ Drive 缓存   |
                          |  ├─ 与已有 8000 端口服务和平共存           |
                          |  └─ 空闲超时自动 runtime.unassign() 省 CU  |
                          +--------------------------------------------+
```

---

## 指令与使用方式规划

| 指令 / 能力 | 说明 | 默认输出 |
| :--- | :--- | :--- |
| `/l2d [动作] [gif]` | 附图或回复图片消息触发渲染；Colab 在线时走 LivePortrait GPU 主引擎，离线/异常时自动降级本地 2.5D。可选动作预设如 `idle`、`blink`、`smile`、`nod`、`wink` | 循环 MP4（追加 `gif` 参数输出循环 GIF） |
| `/l2d local [gif]` | 强制跳过 Colab，直接使用 4C4G 本地 CPU 2.5D 引擎渲染 | 循环 MP4（追加 `gif` 输出循环 GIF） |
| `/l2d status` | 查询当前引擎状态（Colab 在线状态、GPU 型号、最近心跳时间、队列深度、降级开关与个人当日剩余配额） | 文本状态卡片 |
| 可选 LLM Tool | 默认关闭（`_conf_schema.json` 中 `enable_llm_tool: false`）；开启后允许对话模型按需调用 Live2D 生成 | 同上 |

内置防护与资源治理：
- 单用户冷却（默认 `30s`）与单用户每日生成限额（默认 `10` 次）；
- 图像最长边自动缩放至 `max_image_side`（默认 `720px`）；
- 临时输入与生成产物按 `temp_file_ttl_sec`（默认 `1800s`）定时清理。

---

## 方式 A 端口与 Caddy 反代说明

本插件采用 **方式 A（同域名路径反代）**，无需新增 DNS 记录、无需在云防火墙开放新公网端口：
1. 插件内置 `aiohttp` 服务仅监听 `127.0.0.1:6190`；
2. 复用现有 AstrBot 域名的 Caddy 443 HTTPS 站点块，新增 `handle_path /_l2d_api/*`：

```caddyfile
<ASTRBOT_DOMAIN> {
    # astrbot-live2d 反向连接与短期签名媒体下发接口（方式 A）
    handle_path /_l2d_api/* {
        reverse_proxy 127.0.0.1:6190
    }

    # 既有 AstrBot 主服务路由保持不变
    handle {
        reverse_proxy 127.0.0.1:6185
    }
}
```

- `handle_path` 会自动剥离 `/_l2d_api` 前缀再转发至 `127.0.0.1:6190`（例如 `https://<ASTRBOT_DOMAIN>/_l2d_api/worker/poll` -> `http://127.0.0.1:6190/worker/poll`）。
- 同一路径同时承载带 HMAC 短期签名的媒体下发接口 `GET /_l2d_api/media/{media_id}?sig=...&exp=...`，满足 QQ 官方机器人（`qq_official`）公网 HTTPS 媒体拉取要求。
- 详细部署与回滚步骤见 [deploy/README.md](deploy/README.md) 与 [deploy/Caddyfile.example](deploy/Caddyfile.example)。

---

## 仓库目录结构清单表

| 路径 | 类型 | 状态 | 说明 |
| :--- | :--- | :--- | :--- |
| `AGENTS.md` | 文档 | 已完成 | 主会话与执行子代理协作规范 + 本项目工程与安全红线 |
| `README.md` | 文档 | 已完成 | 项目总览、架构图、方式 A 反代说明、目录清单与路线图 |
| `.gitignore` | 配置 | 已完成 | 忽略虚拟环境、本地密钥、临时媒体与模型权重 |
| `metadata.yaml` | 配置 | 已完成 | AstrBot 插件元信息骨架 |
| `_conf_schema.json` | 配置 | 已完成 | AstrBot 插件 WebUI 可视化配置 Schema（15 项参数） |
| `requirements.txt` | 配置 | 已完成 | 4C4G 轻量化服务器端依赖（禁装 PyTorch） |
| `pyproject.toml` | 配置 | 已完成 | Python 3.11+ 项目配置与 `pytest` / `ruff` 工具配置 |
| `main.py` | 代码 | 已完成 | AstrBot 插件入口薄壳（Wave 3 业务接入与离线 Mock 回归通过） |
| `core/` | 目录 | 已完成 | 与 AstrBot 解耦的核心业务、协议、队列与本地 2.5D 引擎 |
| `colab/` | 目录 | 本地已完成 | Colab Pro LivePortrait 反向连接 Worker 脚本与 Notebook（待线上联调） |
| `deploy/` | 目录 | 已完成 | 方式 A Caddyfile 脱敏示例、环境变量模板与部署/回滚指引 |
| `docs/` | 目录 | 已完成 | 系统架构、4C4G 预算、反向连接 HTTP 协议契约与新会话交接执行书 |
| `tests/` | 目录 | 已完成 | 离线单测与端到端集成测试套件（Wave 1–4 覆盖） |

---

## 分阶段实施路线与质量门禁

1. **Wave 0（已完成）**：目录结构初始化、安全红线落地、脱敏配置模板、系统架构与协议契约定型。
   - *门禁*：JSON/YAML/TOML/Python 语法全过，正则脱敏扫描零命中。
2. **Wave 1（核心契约与队列服务）**：实现 `core/models.py`、`core/config.py`、`core/queue_manager.py`、`core/worker_server.py`、`core/media_utils.py`（签名与清理部分）。
   - *门禁*：`pytest` 覆盖鉴权、心跳超时、长轮询、失败回退与签名链接校验。
3. **Wave 2（4C4G 本地 2.5D 降级引擎）**：实现 `core/local_engine.py` 与 FFmpeg 异步封装（`-threads 2`、MP4/GIF 循环）。
   - *门禁*：合成样图离线渲染通过，`Semaphore(1)` 串行生效，单任务内存峰值 < 350MB，不阻塞事件循环。
4. **Wave 3（AstrBot 插件壳接入）**：完善 `main.py` 指令组、引用图解析、限流提示、可选 LLM Tool 与多平台媒体回复。
   - *门禁*：离线 Mock AstrBot 事件回归测试通过，代码通过 `ruff` 检查。
5. **Wave 4（Colab Pro 端与线上部署）**：实现 Colab Worker Notebook（首格自动挂载 Drive、模型缓存、空闲 `unassign()`），按 `deploy/README.md` 完成 Caddy 方式 A 验证与上线。
   - *门禁*：正脸走 GPU 主路径、过肩侧颜/离线场景平滑降级本地 2.5D、`qq_official` 实测正常下发。

---

## 本地开发、测试与部署指引

### 1. 本地初始化虚拟环境（推荐 `uv` 或标准 `venv`）

```powershell
# 使用 uv（推荐）
uv venv --python 3.11
uv pip install -e ".[dev]"

# 或使用标准 venv
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

### 2. 运行离线检查与测试

```powershell
# 代码风格检查
ruff check .

# 离线单元测试（Wave 1 起持续补充）
pytest
```

### 3. 详细子文档导航

- 核心模块分层边界：[core/README.md](core/README.md)
- 系统架构与 4C4G 预算：[docs/01_architecture.md](docs/01_architecture.md)
- Worker 反向连接协议契约：[docs/02_worker_protocol.md](docs/02_worker_protocol.md)
- 新会话接手执行交接书（Wave 1~4）：[docs/03_handoff_execution.md](docs/03_handoff_execution.md)
- Colab Pro 运行与省 CU 规范：[colab/README.md](colab/README.md)
- 服务器插件部署与 Caddy 方式 A：[deploy/README.md](deploy/README.md)
- 离线测试与样图规范：[tests/README.md](tests/README.md)
