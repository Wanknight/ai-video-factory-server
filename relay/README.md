# 方案 B：LAN A 内网反向代理中转配置说明

适用场景：真武 810E 测试服务器（`:8000`）仅允许 LAN A 白名单 IP 访问，需要向同公司 LAN B 同事安全提供服务。

> **合规前提**：架设中转前，请先确认公司信息安全 / IT 策略允许从 LAN A 向 LAN B 提供内部 HTTPS 转发服务；**严禁转发 Redis `6379` 端口**，严禁无鉴权裸奔暴露商业原图与素材。

## 1. 服务端（真武 810E）环境变量配置

启动网关前配置以下环境变量（可选多用户 Token + 项目隔离）：

```bash
export VF_TRUSTED_PROXIES="<LAN_A_RELAY_INTERNAL_IP>"
# 留空则 /v1/assets/upload 返回相对路径 /v1/assets/{id}（推荐）；
# 如需返回完整外部链接可设为 https://vf-relay.internal.company:8443
export VF_PUBLIC_BASE_URL=""
export VF_API_TOKENS='{
  "tok_admin_xxx": {"user": "admin", "role": "admin", "allowed_projects": "*"},
  "tok_colleague_a": {"user": "alice", "role": "user", "allowed_projects": ["proj_alice_01", "proj_shared"]},
  "tok_colleague_b": {"user": "bob", "role": "user", "allowed_projects": ["proj_bob_01", "proj_shared"]}
}'
```

## 2. LAN A 中转机（推荐常开主机）部署 Nginx

1. 复制 `nginx.relay.conf.example` 到 `/etc/nginx/conf.d/vf-relay.conf`。
2. 替换 `<ZHENWU_810E_SERVER_IP>` 与内部 TLS 证书路径。
3. 执行校验与重载：
   ```bash
   nginx -t && nginx -s reload
   ```
4. 验证健康检查与代理透传：
   ```bash
   curl https://vf-relay.internal.company:8443/healthz
   curl -H "Authorization: Bearer tok_colleague_a" https://vf-relay.internal.company:8443/v1/system/status
   ```

## 3. LAN B 同事本地客户端配置

同事电脑只需安装本地 `vf_cli`（无需 GPU、无需白名单），设置环境变量即可并发共享 16 卡公平轮询算力：

```bash
export VF_SERVER_URL="https://vf-relay.internal.company:8443"
export VF_API_TOKEN="tok_colleague_a"
export VF_OWNER="alice"
```
