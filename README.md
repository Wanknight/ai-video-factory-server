# AI Video Factory — Server (`server/`, deployed to `/bmcp/app/`)

16-card Zhenwu 810E headless rendering factory: FastAPI gateway + Redis Lua Fair Round-Robin scheduler + SHA256 content-addressed storage & idempotent cache + 6 single-GPU inference workers + built-in offline monitoring dashboard.

## Environment Red Lines
- Base image: `docker.io/library/asllm:2.2.1-pytorch2.13.0-ubuntu24.04-sail2.2.0-cuda13.0-sglang0.5.22-vllm0.27.0-py312`.
- **NEVER** install or upgrade `torch`, `flash_attn`, `sglang`, `vllm`, `xformers`, `sageattention`, or `ltx-kernels`.
- Cutout model is locked to MIT-licensed `ZhengPeng7/BiRefNet` (non-commercial `briaai/RMBG-2.0` is blocked).

## Deployment (Zero-Build Bare Run — Option 2)
`buildkitd` is inactive by default on the target server, so run directly against the existing `asllm:2.2.1` image:
```bash
bash /bmcp/app/start_bare.sh   # Starts vf-redis, vf-runtime, gateway, and 16 CUDA_VISIBLE_DEVICES={i} workers
bash /bmcp/app/stop_bare.sh    # Graceful shutdown
```
`start_bare.sh` snapshots pre-installed CUDA/vendor package versions into `protected_packages.txt` as a pip constraint and verifies zero changes after installing missing pure-Python glue deps.

## Key Endpoints
- `GET /healthz` — unauthenticated health probe (for LAN A reverse proxy)
- `GET /dashboard` — zero-dependency offline 16-card monitoring dashboard
- `GET /v1/metrics/models` & `GET /v1/metrics/prometheus` — JSON & Prometheus plain-text metrics
- Standard 10 `/v1/*` APIs: assets upload/download (HTTP Range 206), batches submit/status/cancel, experiments sweep/status (auto 6-frame contact sheets & comparison grid), projects list/cancel, system status.

## LAN A -> LAN B Relay (Option B)
See `relay/nginx.relay.conf.example` and `relay/README.md`.

## Standalone Single-GPU Smoke Test
Every worker supports detached single-GPU verification without Redis:
```bash
CUDA_VISIBLE_DEVICES=0 python3 workers/worker_video_wan22.py --smoke-test --input front.png --out smoke.mp4
```

## Run Tests Locally
```bash
pip install -r requirements-dev.txt
pytest -v tests/
```
