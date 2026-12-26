# `deploy/` 服务器部署、Caddy 方式 A 配置与回滚指引

本目录提供 **脱敏后的部署模板** 与标准化上线/回滚流程。所有真实域名、公网 IP 与密钥均以占位符表示，严禁将线上真实配置文件提交回本仓库。

- 脱敏 Caddy 反代片段：[Caddyfile.example](Caddyfile.example)
- 脱敏环境变量模板：[env.example](env.example)

---

## 1. 服务器宿主机前置检查（4C4G）

1. 确认宿主机已安装 `ffmpeg` 且可正常执行：
   ```bash
   ffmpeg -version
   ```
2. 确认本机端口 `127.0.0.1:6190` 未被其他服务占用：
   ```bash
   ss -tlnp | grep 6190 || true
   ```
3. 确认无需修改 DNS、无需在云安全组或宿主机防火墙开放任何新的公网端口（仅复用现有 Caddy `443` 端口）。

---

## 2. AstrBot 插件目录部署

1. 将本仓库内容放置于 AstrBot 插件目录（通常为 `<ASTRBOT_ROOT>/data/plugins/astrbot-live2d`）。
2. 在 AstrBot 对应的 Python 环境中安装轻量化依赖（严禁安装 PyTorch）：
   ```bash
   pip install -r <ASTRBOT_ROOT>/data/plugins/astrbot-live2d/requirements.txt
   ```
3. 重载插件并在 AstrBot WebUI 中配置关键字段（对应 `_conf_schema.json`）：
   - `worker_bind_host`: 保持 `127.0.0.1`
   - `worker_bind_port`: 保持 `6190`
   - `public_base_url`: 填写 `https://<ASTRBOT_DOMAIN>/_l2d_api`（无尾斜杠）
   - `worker_token`: 填入强随机密钥（如 `openssl rand -hex 32` 生成）
   - `ffmpeg_threads`: 保持 `2`

---

## 3. Caddy 方式 A 变更与验证

### 3.1 备份现有 Caddyfile（变更前必做）

```bash
sudo cp /etc/caddy/Caddyfile /etc/caddy/Caddyfile.bak.$(date +%Y%m%d_%H%M%S)
```

### 3.2 合入方式 A 路径反代片段

参照 [Caddyfile.example](Caddyfile.example)，在既有 `<ASTRBOT_DOMAIN>` 站点块中、默认 `handle`（反代 AstrBot 主服务）**之前**加入：

```caddyfile
    handle_path /_l2d_api/* {
        reverse_proxy 127.0.0.1:6190
    }
```

> 关键点：必须使用 `handle_path`（而非 `handle`），以便 Caddy 自动去除 `/_l2d_api` 前缀后再转发给插件的 `127.0.0.1:6190` 服务。

### 3.3 语法验证与平滑重载

```bash
# 1. 语法检查（必须零错误）
sudo caddy validate --config /etc/caddy/Caddyfile

# 2. 平滑重载（零中断，不影响既有 AstrBot 与其他站点）
sudo systemctl reload caddy
# 若 Caddy 运行在 Docker 容器中，请改为：
# docker exec <CADDY_CONTAINER_NAME> caddy validate --config /etc/caddy/Caddyfile
# docker exec <CADDY_CONTAINER_NAME> caddy reload --config /etc/caddy/Caddyfile
```

### 3.4 连通性与安全验证

```bash
# 1. 验证健康检查经 HTTPS 反代可达（预期 200）
curl -i https://<ASTRBOT_DOMAIN>/_l2d_api/health

# 2. 验证未携带 Token 访问 Worker 接口被拒绝（预期 401）
curl -i -X POST https://<ASTRBOT_DOMAIN>/_l2d_api/worker/heartbeat

# 3. 验证 6190 仅监听 127.0.0.1，未暴露到 0.0.0.0
ss -tlnp | grep 6190
```

---

## 4. 快速回滚方案

如上线后发现任何异常，可在一分钟内无损回滚：

1. **回滚 Caddy 配置**：
   ```bash
   sudo cp /etc/caddy/Caddyfile.bak.<TIMESTAMP> /etc/caddy/Caddyfile
   sudo caddy validate --config /etc/caddy/Caddyfile
   sudo systemctl reload caddy
   ```
2. **停用或卸载插件**：
   - 在 AstrBot WebUI 插件管理中禁用 `astrbot-live2d`，或移出 `data/plugins/astrbot-live2d` 后重载插件。
   - 因未变更 DNS、未修改防火墙规则、未向宿主机引入重型深度学习库，回滚后系统可完整恢复至变更前状态。
