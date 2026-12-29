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
- `GET /v1/models` / `GET /v1/models/{model_id}` — 自动返回当前 `active_profile` 有卡可用的模型（含 `qwen3-tts`、`tts-1`、`tts-1-hd` 别名）
- `POST /v1/images/generations` — 标准 OpenAI 生图（`b64_json` / **免 Token 短时签名 `url`**，直连 Card 14 `Qwen-Image`）
- `POST /v1/images/edits` — 同时支持 `multipart/form-data`（`image` / `image[]` / `mask`）与 `application/json`（`image_base64` / `image_asset_id`），直连 Card 12–13 `BiRefNet + Qwen-Image-Edit`
- `POST /v1/audio/speech` — 标准 OpenAI TTS（`wav` 原生，`mp3` 在安装 ffmpeg 时自动转码；若 ASR 产出时间戳则在 `X-VF-ASR-Timestamps` 响应头返回 base64 JSON）
- `POST /v1/videos`（支持 JSON 与 `multipart/form-data` 上传 `input_reference`）/ `GET /v1/videos`（列表）/ `GET /v1/videos/{id}` / `DELETE /v1/videos/{id}`（取消排队任务）/ `GET /v1/videos/{id}/content`（HTTP Range 流式播 MP4，支持 Bearer 或签名 URL）
- `GET /openapi-external.json` — 精简版对外 OpenAPI 契约（仅含 `/healthz` 与 OpenAI 兼容路由，不暴露运维接口）

### 新增环境变量（双网段反代与多租户）
- `VF_TRUSTED_PROXIES="<NewAPI机器内网IP>"` — 仅对信任反代透传的 `X-Forwarded-Proto` / `X-Forwarded-Host` 生成带端口的绝对签名 URL，确保 `10.x` 与 `192.x` 网段都能直接下载
- `VF_ASSET_SIGNING_SECRET="<随机长密钥>"` — 可选；HMAC-SHA256 签名密钥（不填时若启用 Token 会按 Token 确定性派生）
- `VF_ASSET_URL_TTL_SEC=1800` — 签名链接有效期（秒，默认 30 分钟）
- `VF_CORS_ORIGINS="http://localhost:3000,https://app.internal"` — 可选；为 Web / 桌面客户端开启 CORS
- 多用户共用一把 New API Token 时，可传请求头 `X-VF-Tenant: <user_id>` 或请求体字段 `user`，网关自动拆分为独立公平调度桶（如 `proj_newapi__alice`）

---

## 三、动态 API Key 管理（免重启签发 / 限流 / 热吊销）

除引导管理员 Token（`VF_API_TOKEN`）外，现支持在 Redis 中动态签发哈希存储的客户端 Key（格式 `vf_<prefix>_<secret>`）：

```bash
export VF_ADMIN_URL="http://127.0.0.1:8866"
export VF_ADMIN_TOKEN="<你的 VF_API_TOKEN>"

# 生成一把受限 Key（支持绑定项目、模型白名单、RPM 限流与过期天数）
python3 scripts/manage_keys.py create \
  --user alice \
  --name "alice-192-agent" \
  --projects proj_alice \
  --models qwen-image,qwen-image-edit,qwen3-tts,wan22 \
  --rpm 60 \
  --ttl-days 30

# 查看全部 Key（仅显示前缀，不显示明文与哈希）
python3 scripts/manage_keys.py list

# 立即吊销（无需重启 810E 网关）
python3 scripts/manage_keys.py revoke key_xxxxxxxx
```

> Nginx 模板默认已限制 `/v1/admin/` 仅允许 `10.0.0.0/8` 与 `127.0.0.1` 访问，**`192.x` 客户端无法调用管理接口**。

---

## 四、MCP 接入（10 与 192 网段通用，均走 New API 反代）

### 方式 1：远程 Streamable HTTP MCP（`/mcp`，零本地安装）
- 地址：`https://<NewAPI机器域名或IP>:8443/mcp`
- 鉴权请求头：`Authorization: Bearer vf_xxx_yyy`
- 暴露工具：`list_models`、`generate_image`、`edit_image`、`generate_speech`、`create_video`、`get_video_status`、`list_videos`、`cancel_video`（按 Key 的 `scopes` 动态过滤）。

### 方式 2：本地 `stdio` MCP（支持读写调用者本机图片/音频/视频文件）
```json
{
  "mcpServers": {
    "videoflow": {
      "command": "python",
      "args": ["-m", "vf_cli.mcp_server"],
      "env": {
        "VF_SERVER_URL": "https://<NewAPI机器域名或IP>:8443",
        "VF_API_KEY": "vf_xxx_yyy",
        "VF_TENANT": "alice"
      }
    }
  }
}
```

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
