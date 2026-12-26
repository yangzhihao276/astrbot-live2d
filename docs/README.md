# `docs/` 架构设计与协议文档索引

本目录沉淀 `astrbot-live2d` 的系统设计、资源预算与跨端通信契约，作为 Wave 1~4 编码实施与验收的唯一权威参考。

| 文档 | 内容摘要 | 适用阶段 |
| :--- | :--- | :--- |
| [01_architecture.md](01_architecture.md) | 系统拓扑、主路径/降级路径数据流时序图、4C4G 内存与 CPU 预算、双引擎降级矩阵、QQ 官方机器人媒体下发策略 | 全周期（Wave 1~4） |
| [02_worker_protocol.md](02_worker_protocol.md) | Colab Pro 主动反向连接 HTTP 协议契约、Bearer 鉴权、全部 `/worker/*` 与 `/media/*` 端点定义、错误码与超时降级规则 | Wave 1 & Wave 4 |
| [03_handoff_execution.md](03_handoff_execution.md) | 新会话接手执行交接书：开场规则、已冻结决策、本地环境实况、Wave 1~4 分波次任务书、停顿红线与可直接复制的启动提示词 | Wave 1 ~ Wave 4 |

## 关联操作文档

- 仓库总览与路线图：[../README.md](../README.md)
- 核心模块分层规范：[../core/README.md](../core/README.md)
- Colab Pro 运行与省 CU 规范：[../colab/README.md](../colab/README.md)
- 方式 A Caddy 反代与部署：[../deploy/README.md](../deploy/README.md)
- 离线测试与样图规范：[../tests/README.md](../tests/README.md)
