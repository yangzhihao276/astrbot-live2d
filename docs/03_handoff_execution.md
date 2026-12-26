# 03. 新会话接手执行交接书（Wave 1 ~ Wave 4）

> **文档定位**：本文档是 `astrbot-live2d` 完成 Wave 0（目录、契约与脱敏模板定型）后的**唯一交接执行手册**，供全新会话直接接手并按波次推进编码、离线验证、Colab Worker 构建与上线联调。本文档保持严格脱敏，可直接推送至公开或私有 GitHub 仓库。

---

## 1. 给新会话的开场规则与必读文件顺序

### 1.1 强制协作与流程规则
1. **严格遵守根目录 [../AGENTS.md](../AGENTS.md)**：
   - **顶层主会话职责**：仅负责理解需求、任务编排、派发子代理与最终只读验收（`read_file` / 审阅 diff）；严禁跳过委派直接在顶层主会话中大范围查文件、改代码或跑终端命令。
   - **执行子代理职责**：所有代码检索、文件读写、依赖安装、单测与 lint 执行均通过原生 `invoke_subagent` 委派子代理实施；子代理禁止再次嵌套委派。
   - **Bug 修复流程（第 5 节）**：一旦仓库关联 GitHub 且在实施/测试中定位到代码或测试 Bug，先在 GitHub Issues 创建 Issue（写明现象、复现步骤、根因与验收标准），修复提交信息必须包含 `Fixes #<编号>`。
   - **工程与安全红线（第 6 节）**：全程守住配置脱敏红线、4C4G 资源安全红线、Colab 自动挂载与省 CU 红线、离线测试门禁。
2. **波次推进纪律**：严格按 **Wave 1 → Wave 2 → Wave 3 → Wave 4** 串行推进；每个波次必须先通过本波次全部硬验收门禁，再进入下一波次。

### 1.2 必读文件顺序（新会话启动后先由只读调研子代理或主会话按序确认）
1. [../AGENTS.md](../AGENTS.md) — 协作委派边界与 4 条项目安全红线
2. [../README.md](../README.md) — 项目定位、架构图、方式 A 反代与整体进度
3. [01_architecture.md](01_architecture.md) — 数据流时序、4C4G 内存/CPU 预算、降级矩阵与 `qq_official` 下发策略
4. [02_worker_protocol.md](02_worker_protocol.md) — 反向连接 HTTP 协议全量端点、鉴权/签名算法与错误码表
5. [../_conf_schema.json](../_conf_schema.json) — 15 项插件配置键名、类型、枚举与默认值
6. [../colab/README.md](../colab/README.md) — Colab Pro 反向连接、Drive 缓存目录与空闲 `unassign()` 规范
7. [../deploy/README.md](../deploy/README.md) — 方式 A Caddy 变更、验证与回滚步骤
8. [../tests/README.md](../tests/README.md) — 离线测试分层与正脸/过肩侧颜样图策略

---

## 2. 已冻结的架构与技术决策（无需重复讨论）

以下决策已在 Wave 0 冻结，后续实施直接照此落地，除非用户主动要求变更，否则不再反复发散讨论：

1. **宿主运行环境与平台兼容**：
   - 运行在 **AstrBot v4.30+ 原生部署环境**（非 Docker，宿主机采用 `uv` 虚拟环境 + `systemd` 托管，Python 3.11+）。
   - 同时兼容 **QQ 官方机器人（`qq_official`）**（依赖公网 HTTPS 签名直链拉取媒体）及支持本地文件直传的平台适配器。
2. **端口与 Caddy 方式 A 反代**：
   - 插件内置 `aiohttp` 服务**仅绑定 `127.0.0.1:6190`**（禁止绑定公网网卡）。
   - 零新增 DNS 记录、零新开公网端口：直接复用现有 AstrBot 域名的 Caddy 443 自动 HTTPS 站点块，在默认 `handle` 之前新增 `handle_path /_l2d_api/* { reverse_proxy 127.0.0.1:6190 }`（`handle_path` 自动剥离 `/_l2d_api` 前缀）。
   - 同一路径统一承载两类接口：
     - `/worker/*`：`Authorization: Bearer <WORKER_TOKEN>` 鉴权（必须用 `hmac.compare_digest` 常量时间校验）；
     - `/media/{media_id}?sig=<hex>&exp=<unix_ts>`：基于 `worker_token` 域分离派生子密钥的 HMAC-SHA256 短期签名链接（对外永不泄露原始 `worker_token`）。
3. **主引擎：Colab Pro（T4 / L4）+ LivePortrait（动漫模式）**：
   - 采用**主动反向连接模式**，不占用 Colab 本地监听端口，可与同一 Colab 运行时中已有的 `8000` 端口服务和平共存。
   - Notebook 首个代码单元格必须先检测 `os.path.exists('/content/drive/MyDrive')`，未挂载时自动执行 `google.colab.drive.mount('/content/drive')`。
   - 模型权重与动作驱动视频模板统一缓存到 `/content/drive/MyDrive/astrbot_live2d/`，禁止重启后重复全量下载。
   - 省 Compute Units 机制：连续空闲达到 `IDLE_UNASSIGN_MINUTES`（默认 20 分钟）且无在途任务时，先向服务端上报 `status="draining"` 心跳（通知服务端立即切回降级），再调用 `google.colab.runtime.unassign()` 自动释放 GPU。
   - *运行提示*：Colab Pro 虽支持较长运行时，但在挂机运行期间仍需用户保持浏览器标签页开启。
4. **降级引擎：4C4G 纯本地 CPU 2.5D 引擎**：
   - **严禁在服务器端引入 PyTorch 等重型框架**，仅使用 `numpy` + `opencv-python-headless` + `Pillow` + 宿主机异步 `ffmpeg`（强制 `-threads 2`）。
   - `asyncio.Semaphore(1)` 全局串行门控、`max_image_side <= 720`、单任务内存峰值严格 `< 350MB`（逐帧流式写入 FFmpeg `stdin` 管道，严禁全帧列表驻留内存）；同步像素计算必须通过 `asyncio.to_thread` 执行，禁止阻塞 AstrBot `asyncio` 主事件循环。
   - 动效构成：无缝周期呼吸起伏 + 发丝/下摆摇曳 + 可选轻量前景视差（`local_enable_matting` 默认 `false`）+ 正脸检测保护下的简易眨眼（检测不到正脸时安全退化为呼吸+摇曳）。
5. **触发自动降级的全部场景（`enable_local_fallback = true` 时）**：
   - Colab 离线、心跳超过 `heartbeat_timeout_sec`（默认 `30s`），或最近心跳为 `status="draining"`；
   - GPU 任务派发后超过 `gpu_task_timeout_sec`（默认 `90s`）未回传；
   - Colab 主动上报 `POST /worker/tasks/{task_id}/fail` 且 `fallback_recommended = true`（如 `ERR_NO_FACE_DETECTED`、`ERR_GPU_OOM`、`ERR_INFERENCE_FAILED`）；
   - 用户显式触发 `/l2d local [gif]`（即便 `enable_local_fallback = false` 亦允许走本地 2.5D）。

---

## 3. 当前交付现状（Wave 0）与本地开发环境实况

### 3.1 Wave 0 交付现状
仓库根目录已完成全部骨架与规范落盘，均已通过 JSON / TOML / `py_compile` 语法检查、`AGENTS.md` 前 44 行逐字一致性比对与全仓脱敏正则扫描：
- 根配置与说明：`AGENTS.md`、`README.md`、`.gitignore`、`metadata.yaml`、`_conf_schema.json`（15 项参数）、`requirements.txt`、`pyproject.toml`；
- 入口与核心骨架：`main.py`、`core/README.md`、`core/__init__.py`、`core/models.py`、`core/config.py`、`core/queue_manager.py`、`core/worker_server.py`、`core/local_engine.py`、`core/media_utils.py`（当前均为可安全离线导入的占位骨架，待 Wave 1~3 填充实现）；
- 配套目录与文档：`colab/`（规范 + `.gitkeep`）、`deploy/`（脱敏 `Caddyfile.example`、`env.example`、`README.md`）、`docs/`（`01_architecture.md`、`02_worker_protocol.md`、`03_handoff_execution.md`、`README.md`）、`tests/`（`README.md`、`__init__.py`）。

### 3.2 本地开发机已知环境实况
- **操作系统与 Shell**：Windows + **Windows PowerShell 5.1**（命令串联请用 `;` 并检查 `$LASTEXITCODE`，不可使用 bash 的 `&&` / `||`）。
- **已安装基础工具**：`python 3.11.7`（无 `py` 启动器，统一直接调用 `python`）、`uv 0.13.13`、`git 2.56.1`。
- **系统全局未安装**：`ruff`、`Pillow`、`opencv-python-headless`、`PyYAML`、`ffmpeg`、`astrbot`。
- **隔离开发虚拟环境建置（Wave 1 第一步必做）**：
  ```powershell
  uv venv --python 3.11
  uv pip install -e ".[dev]"
  ```
  建好 `.venv` 后，统一使用 `uv run pytest`、`uv run ruff check .`（或 `.\.venv\Scripts\pytest.exe`、`.\.venv\Scripts\ruff.exe`）执行验证，并顺带使用 `.venv` 内的 `PyYAML` 复验 `metadata.yaml`。
- **本地缺失 `ffmpeg` 时的双层测试策略**：
  1. **必跑离线单测（无 `ffmpeg` 可通过）**：对 `MediaProcessor` 编写命令行参数、`-threads 2` 强制约束、`stdin` 流式写入与非零退出码/超时异常处理的 Mock 测试；
  2. **真实转码补检（有 `ffmpeg` 时自动启用）**：使用 `@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed locally")` 标记真实 MP4（`libx264` + `yuv420p` + `faststart`）与 GIF（两遍调色板 + 无限循环）编码集成测试，在本机补装 `ffmpeg` 或线上 4C4G 宿主机联调时必须实际跑通。

### 3.3 测试样图规范
- **正脸 / 微侧脸样图（偏航角 < 30°）**：用于 LivePortrait GPU 主路径及本地 2.5D 简易眨眼验证；
- **过肩大侧颜 / 背影 / 静物 / 超大图样图**：用于验证 Colab 返回 `ERR_NO_FACE_DETECTED` 触发自动降级，以及本地 2.5D 引擎无正脸时的安全退化与 `max_image_side=720` 缩放；
- **仓库清洁红线**：自动化单测通过 Pillow/NumPy 动态生成合成测试图，**严禁将大体积二进制样图、个人隐私照片或版权图提交入库**（手工测试样图放于已忽略的 `tmp/` 或 `data/`）。

---

## 4. Wave 1 ~ Wave 4 分波次执行任务书

### Wave 1：核心契约、限流队列与反向连接服务

- **前置步骤**：在项目根目录执行 `uv venv --python 3.11` 与 `uv pip install -e ".[dev]"`，校验 `metadata.yaml`（`yaml.safe_load`）。
- **交付代码文件**：
  1. `core/models.py`：完善 `TaskStatus`、`EngineKind`、`OutputFormat`、`MotionPreset`、`WorkerErrorCode`、`WorkerHeartbeat`、`RenderTask`、`RenderResult`、`MediaRecord` 及任务状态/序列化辅助方法。
  2. `core/config.py`：实现 `PluginConfig.from_dict()` 完整解析 `_conf_schema.json` 全部 15 个配置项，包含边界安全校验（`worker_bind_port` 合法范围、`public_base_url` 去除尾斜杠、`ffmpeg_threads >= 1`、`max_image_side` 合理上下限、`default_output_format in {"mp4", "gif"}`）以及脱敏 `to_safe_dict()` / `__repr__()`（绝不打印 `worker_token`）。
  3. `core/media_utils.py`（第一阶段）：
     - 图像安全校验（格式白名单、像素上限防解压炸弹）与等比缩放至 `<= max_image_side`（默认 `720px`）；
     - `MediaSigner`：按 [02_worker_protocol.md](02_worker_protocol.md) 第 2.2 节实现域分离派生密钥、HMAC-SHA256 签名与常量时间验签、`exp` 过期检查及 `media_id` 字符白名单防路径穿越；
     - `TempStorageCleaner`：按 `temp_file_ttl_sec`（默认 `1800s`）周期清扫过期临时输入/输出文件与索引。
  4. `core/queue_manager.py`：
     - Worker 心跳状态机（`now - received_at <= heartbeat_timeout_sec` 且 `status != "draining"` 才视为在线）；
     - 单用户冷却（`user_cooldown_sec`）与自然日配额（`daily_limit_per_user`）追踪及状态快照查询（供 `/l2d status`）；
     - 任务调度主入口：支持 GPU 队列入队、长轮询事件通知、90s 单任务超时监控、`/fail` 回调即时降级、`/l2d local` 强制直走本地引擎、`asyncio.Semaphore(1)` 本地串行门控（本地引擎接口先通过依赖注入支持可替换实现，便于 Wave 1 独立测试）。
  5. `core/worker_server.py`：
     - 仅绑定 `config.worker_bind_host`（默认 `127.0.0.1`）与 `config.worker_bind_port`（默认 `6190`）的 `aiohttp.web` 服务；
     - 完整实现 `GET /health`、`POST /worker/heartbeat`、`POST /worker/poll`（长轮询 200 / 204）、`GET /worker/tasks/{task_id}/input`、`POST /worker/tasks/{task_id}/result`（含 32MB 请求体限制）、`POST /worker/tasks/{task_id}/fail`、`GET /media/{media_id}?sig=...&exp=...`；
     - `/worker/*` 全量强制常量时间 Bearer 鉴权（`worker_token` 为空时拒绝放行）；迟到或重复提交安全返回 `410 Gone`；统一 JSON 错误响应体。
- **交付单测文件**：
  - `tests/test_config_and_quota.py`
  - `tests/test_media_signer_and_cleaner.py`
  - `tests/test_worker_server.py`（使用 `aiohttp.test_utils.TestClient`）
  - `tests/test_queue_fallback.py`
- **硬验收门禁**：
  - `uv run ruff check .` 零错误零警告；
  - `uv run pytest` 全量通过；
  - `core/` 全目录零 `import astrbot`；
  - 覆盖全部 9 个标准错误码、心跳超时、90s 任务超时、`/fail` 即时降级、`draining` 切降级与 HMAC 防篡改/防过期校验。

---

### Wave 2：4C4G 纯本地 CPU 2.5D 降级引擎与 FFmpeg 异步封装

- **交付代码文件**：
  1. `core/local_engine.py`：
     - 实现 `Local25DEngine`，仅依赖 `numpy` + `opencv-python-headless` + `Pillow`（严禁引入 PyTorch）；
     - 基于 `cv2.remap` 构造严格周期闭环（`sin(2*pi*t/T)`）的连续位移场：胸腹轻呼吸起伏、发丝/衣摆柔顺摇曳、微幅 2.5D 视差偏移；
     - 支持 `local_enable_matting`（默认 `false`）轻量前景/背景分层视差开关；
     - 正脸检测保护简易眨眼：使用轻量级 OpenCV Haar/级联或几何置信度护栏，仅在高置信度正脸区域才合成自然眨眼；遇到过肩大侧颜/背影/静物时自动跳过眨眼、安全保留呼吸与摇曳不报错；
     - 所有同步像素/网格计算通过 `asyncio.to_thread` 运行，采用逐帧生成器流式喂给 FFmpeg `stdin`，禁止将全帧数组缓存在内存列表中。
  2. `core/media_utils.py`（第二阶段）：
     - 补全 `MediaProcessor` 异步子进程封装（`asyncio.create_subprocess_exec`），强制注入 `-threads <ffmpeg_threads>`（默认 `2`）；
     - MP4 编码：`libx264` + `-pix_fmt yuv420p` + `-movflags +faststart`，保证循环流畅与 QQ 全端兼容；
     - GIF 编码：两阶段 `palettegen` + `paletteuse` + `-loop 0` 无限循环，控制文件体积；
     - 做好 `ffmpeg` 不存在、超时与非零退出码的清晰异常封装与临时文件回收。
- **交付单测与基准文件**：
  - `tests/test_local_engine.py`：合成正脸与非正脸（模拟过肩侧颜/纯背景）测试图渲染、`Semaphore(1)` 并发互斥验证、主事件循环心跳延迟检测（证明未阻塞 `asyncio`）、`tracemalloc` / 内存峰值 `< 350MB` 验证；
  - `tests/test_media_processor.py`：FFmpeg 参数与管道 Mock 单测（必跑）+ 有 `ffmpeg` 时的真实 MP4/GIF 封装集成测试（条件跳过）。
- **硬验收门禁**：
  - `uv run ruff check .` 与 `uv run pytest` 全量通过；
  - 单任务峰值内存实测 `< 350MB`（输入 720px）；
  - 确认 `pyproject.toml` 与 `requirements.txt` 无重型依赖入侵。

---

### Wave 3：AstrBot 插件壳（`main.py`）集成

- **交付代码文件**：
  1. `main.py`：
     - 接入 AstrBot v4.30+ 插件生命周期：初始化时加载 `PluginConfig`、构建 `TempStorageCleaner` / `MediaSigner` / `MediaProcessor` / `Local25DEngine` / `QueueManager` / `WorkerHttpServer`，启动本机 `127.0.0.1:6190` 服务与后台清理协程；`terminate()` 中优雅停机、关闭 HTTP 服务并取消后台任务；
     - 注册 `/l2d` 指令组：
       - `/l2d [动作] [gif]`（默认动作 `idle`，默认输出 `default_output_format`）；
       - `/l2d local [gif]`（强制本地 2.5D）；
       - `/l2d status`（展示 Colab 在线状态、GPU 型号、最近心跳、队列深度、降级开关、个人冷却与当日剩余配额，严禁泄露 `worker_token`）；
     - 支持提取当前消息附图与引用/回复消息中的图片；
     - 按 `enable_llm_tool`（默认 `false`）开关决定是否向对话模型注册 Live2D 生成工具；
     - 平台回复适配：配置 `public_base_url` 时生成短期签名 HTTPS 链接（兼容 `qq_official`），未配置或本地直传平台支持发送本地临时文件；触发降级时附简短友好提示说明（如「GPU 离线/未检测到正脸，已自动切换本地 2.5D 引擎」）。
- **交付单测文件**：
  - `tests/test_plugin_shell.py`：离线 Mock AstrBot `Context` 与消息事件，覆盖全指令解析、引用图提取、冷却与日限额提示、降级提示文案、`qq_official` 签名 URL 拼接、`enable_llm_tool` 开关及 `terminate()` 优雅停机。
- **硬验收门禁**：
  - `uv run ruff check .` 与全量 `uv run pytest` 全绿；
  - 未安装 `astrbot` 的本地离线环境可无报错导入 `main.py` 并通过全部 Mock 回归测试。

---

### Wave 4：Colab Pro LivePortrait Worker + 线上方式 A 部署联调

- **交付代码文件（离线先行完成并单测）**：
  1. `colab/liveportrait_worker.py`：
     - 纯出站 HTTPS 反向连接 Worker（禁止监听任何 Colab 本地端口，保障与已有 `8000` 端口服务和平共存）；
     - 实现心跳保活（默认 10s）、`/worker/poll` 长轮询（默认 20s）、`/input` 拉取、调用 LivePortrait（动漫模式）按 `motion` 匹配 Drive 中的 `driving_templates/<motion>.mp4`（缺失回退 `idle.mp4`）推理并封装循环 MP4/GIF、回传 `/result`；
     - 人脸检测失败立即上报 `/fail`（`ERR_NO_FACE_DETECTED`, `fallback_recommended=true`）；显存不足捕获上报 `ERR_GPU_OOM` 并执行 `torch.cuda.empty_cache()`；
     - 空闲计时达到 `IDLE_UNASSIGN_MINUTES`（默认 20 分钟）且无在途任务时，先发送一次 `status="draining"` 心跳，再调用 `google.colab.runtime.unassign()` 释放 GPU 省 CU。
  2. `colab/live2d_worker.ipynb`：
     - **Cell 1（红线）**：检查 `os.path.exists('/content/drive/MyDrive')`，未挂载自动执行 `google.colab.drive.mount('/content/drive')`；
     - **Cell 2**：初始化 `/content/drive/MyDrive/astrbot_live2d/{models,driving_templates,cache,logs}` 目录并检查/缓存 LivePortrait 动漫权重与依赖；
     - **Cell 3**：从 Colab Secrets（`google.colab.userdata`）读取 `L2D_API_BASE` 与 `WORKER_TOKEN`（绝不明文硬编码）并启动 `liveportrait_worker.py`。
  3. `tests/test_colab_worker_client.py`：注入 Mock LivePortrait 推理器，针对真实 `WorkerHttpServer` 跑通「心跳 → 拉任务 → 下载原图 → 回传成品 / 无正脸上报 `/fail` 自动降级 / 空闲发 `draining` 触发释放钩子」全链路离线集成测试。
- **线上部署与端到端联调清单（必须先获用户明确许可后执行）**：
  1. 宿主机检查：`ffmpeg -version`、`ss -tlnp | grep 6190`、AstrBot 原生 `uv` 环境安装 `requirements.txt`（严禁装 PyTorch）；
  2. Caddy 方式 A 变更：按 [../deploy/README.md](../deploy/README.md) 先备份 `/etc/caddy/Caddyfile`，合入 `handle_path /_l2d_api/* { reverse_proxy 127.0.0.1:6190 }`，`caddy validate` 通过后平滑 `reload`；
  3. 用户在 AstrBot WebUI 填入真实 `public_base_url` 与高强度 `worker_token` 并重载插件；
  4. 端到端实测验收：
     - `curl -i https://<ASTRBOT_DOMAIN>/_l2d_api/health` 返回 `200`，未带 Token 访问 `/worker/heartbeat` 返回 `401`；
     - `/l2d status` 正常回显且无敏感信息泄漏；
     - Colab 未启动时 `/l2d` 自动降级本地 2.5D，实测 MP4/GIF 在 `qq_official` 正常加载播放；
     - 启动 Colab Worker 后：正脸图走 LivePortrait GPU 主路径，过肩侧颜图触发 `ERR_NO_FACE_DETECTED` 自动降级本地 2.5D，验证与 `8000` 端口服务共存；
     - 验证空闲超时自动先发 `draining` 再 `unassign()`，释放后 30 秒内服务端恢复本地 2.5D 降级可用。

---

## 5. 必须暂停向用户确认的边界与红线

1. **严禁未经授权触碰生产环境**：
   - 未获用户明确许可前，**不得 SSH 登录线上服务器**、**不得修改线上 `/etc/caddy/Caddyfile`**、**不得重启线上 AstrBot 或 Caddy `systemd` 服务**。
2. **需要人工交互时主动暂停**：
   - Colab 浏览器弹出 Google Drive OAuth 授权提示时，暂停请用户在浏览器完成授权并确认挂载后再继续；
   - 向 Google Drive 准备/上传真实驱动视频模板（`idle.mp4`、`blink.mp4`、`smile.mp4`、`nod.mp4`、`wink.mp4`）或实测样图时，暂停请用户提供/确认；
   - 配置线上真实 `<ASTRBOT_DOMAIN>` 与生成/填写两端 `<WORKER_TOKEN>`（AstrBot WebUI 与 Colab Secrets）时交由用户完成，绝不落盘到仓库跟踪文件。
3. **全程守住脱敏与资源安全红线**：
   - 严禁读取或拷贝工作区外敏感密钥目录中的凭据到本仓库；
   - 每次波次收尾必须运行全仓正则脱敏扫描，确保零真实公网 IP、零真实域名、零真实 Token/私钥/OpenID 混入；
   - 严禁在服务器端引入 PyTorch 等重型依赖，严禁移除 `Semaphore(1)` 或 FFmpeg `-threads 2` 限制。

---

## 6. 可直接复制给新会话的启动提示词

将下方代码块内容直接复制粘贴到全新会话中即可无缝接手推进：

```text
请接手推进 `e:\腾讯云\astrbot-live2d` 项目的开发实施。当前项目已完成 Wave 0 初始化，准备从 Wave 1 开始按波次推进至 Wave 4。

请你作为顶层主会话严格遵守以下要求：
1. 先委派只读调研子代理按顺序阅读 `e:\腾讯云\astrbot-live2d\AGENTS.md` 和 `e:\腾讯云\astrbot-live2d\docs\03_handoff_execution.md`（并核对其中列出的必读契约文档），全面掌握已冻结架构、本地环境实况与波次门禁。
2. 严格遵守 `AGENTS.md` 强制委派边界：所有文件检索、编码修改、环境初始化、命令与测试执行均通过原生子代理完成；顶层主会话仅负责规划编排、只读复核与汇报。
3. 严格按 `docs/03_handoff_execution.md` 第 4 节的 Wave 1 → Wave 2 → Wave 3 → Wave 4 顺序推进：
   - 先从 **Wave 1** 开始（用 `uv venv --python 3.11` + `uv pip install -e ".[dev]"` 建好本地隔离环境，完成 `core/` 领域模型、配置、签名/清理工具、队列降级调度与 `127.0.0.1:6190` 反向连接 HTTP 服务，并补齐离线 `pytest` 单测）；
   - 每完成一个 Wave，先跑通该波次的全部验收门禁（`uv run ruff check .`、`uv run pytest` 与全仓脱敏正则扫描），向我汇报交付清单与验收结论，待我确认后再进入下一波次。
4. 严守安全红线：绝不把任何真实 IP、域名、Token、密钥或 OpenID 写入仓库；未经我明确许可，严禁 SSH 操作线上服务器、修改线上 Caddyfile 或重启线上服务。
```
