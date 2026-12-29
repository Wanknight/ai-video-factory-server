# 方案 B + New API 双模接入说明（A + B 并存）

适用场景：真武 810E 服务器仅开放 **`8866`** 端口给 LAN A / New API 节点，需要同时满足：
- **A（New API 渠道模式）**：内部其他工具/聊天应用用统一的 **New API Key** 调生图（`qwen-image`）、配音（`qwen3-tts`）、异步视频（`wan22`）。
- **B（Nginx 旁路反代模式）**：LAN B 同事电脑用 **`vf_cli`** + **`/dashboard`** 完整享受 SHA256 去重、Fair Round-Robin、跨模型 `sweep` 与 6 帧抽帧条。

> **合规前提**：确认公司信息安全策略允许跨网段内部转发；**严禁转发 Redis `6379` 端口**，务必开启 `VF_API_TOKEN` 或 `VF_API_TOKENS`。

---

## 一、方案 A：在 New API 后台添加渠道（零额外机器）

网关现已内置 OpenAI 兼容层 `gateway/compat_openai.py`（与 `/v1/batches/*` 共用同一池 16 卡与鉴权）：

| New API 渠道字段 | 填写值 |
| :--- | :--- |
| 渠道类型 | `OpenAI`（自定义 OpenAI 兼容渠道） |
| 代理地址 / Base URL | `http://<真武810E服务器IP>:8866`（不要多加 `/v1`） |
| 密钥 / API Key | 你的 `VF_API_TOKEN`（或 `VF_API_TOKENS` 中某个用户 Token） |
| 模型列表 | `qwen-image,qwen-image-edit,qwen3-tts,tts-1,wan22` |

### 暴露的兼容端点
- `GET /v1/models` — 自动返回当前 `active_profile` 有卡可用的模型（含 `qwen3-tts`、`tts-1` 别名）
- `POST /v1/images/generations` — 标准 OpenAI 生图（`b64_json` / `url`，直连 Card 14 `Qwen-Image`）
- `POST /v1/images/edits` — Multipart 抠图重绘（直连 Card 12–13 `BiRefNet + Qwen-Image-Edit`）
- `POST /v1/audio/speech` — 标准 OpenAI TTS（直连 Card 15 `Qwen3-TTS`，返回 `audio/wav`）
- `POST /v1/videos` / `GET /v1/videos/{id}` / `GET /v1/videos/{id}/content` — 异步视频生成、轮询与 MP4 流式下载（直连 Card 0–11 `Wan2.2`）

---

## 二、方案 B：在 New API 所在双网段机器上挂 Nginx 旁路反代

1. 复制 `nginx.relay.conf.example` 到 `/etc/nginx/conf.d/vf-relay.conf`（默认监听独立端口 `8443`，**不干扰 New API 原有端口**）。
2. 将 `<ZHENWU_810E_SERVER_IP>` 替换为真武 810E 服务器 IP，配置内部 TLS 证书路径。
3. 校验并重载：`nginx -t && nginx -s reload`。
4. 服务端配置：
   ```bash
   export VF_TRUSTED_PROXIES="<NewAPI机器内网IP>"
   export VF_PUBLIC_BASE_URL=""   # 留空返回相对路径 /v1/assets/{id}，双网段都不会断链
   export VF_API_TOKENS='{
     "<管理员Token>": {"user": "admin", "role": "admin", "allowed_projects": "*"},
     "<NewAPI专用Token>": {"user": "newapi", "role": "user", "allowed_projects": ["proj_newapi"]},
     "<同事A Token>": {"user": "alice", "role": "user", "allowed_projects": ["proj_alice"]}
   }'
   ```
5. 同事端 `vf_cli` 配置：
   ```bash
   export VF_SERVER_URL="https://vf-relay.internal.company:8443"
   export VF_API_TOKEN="<同事A Token>"
   export VF_OWNER="alice"
   ```
