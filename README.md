# AI Video Factory — Server (`server/`, deployed to `/bmcp/app/`)

16-card Zhenwu 810E headless rendering factory: FastAPI gateway + Redis Lua Fair Round-Robin scheduler + SHA256 content-addressed storage & idempotent cache + 6 single-GPU inference workers + built-in offline monitoring dashboard.

## Environment Red Lines
- Base image: `docker.io/library/asllm:2.2.1-pytorch2.13.0-ubuntu24.04-sail2.2.0-cuda13.0-sglang0.5.22-vllm0.27.0-py312`.
- **NEVER** install or upgrade `torch`, `flash_attn`, `sglang`, `vllm`, `xformers`, `sageattention`, or `ltx-kernels`.
- Cutout model is locked to MIT-licensed `ZhengPeng7/BiRefNet` (non-commercial `briaai/RMBG-2.0` is blocked).

## Deployment (Zero-Build Bare Run — Option 2)
`buildkitd` is inactive by default on the target server, so run directly against the existing `asllm:2.2.1` image:
```bash
VF_API_TOKEN='<choose-a-token>' bash /bmcp/app/start_bare.sh   # Starts vf-redis, vf-runtime, gateway, and 16 CUDA_VISIBLE_DEVICES={i} workers
bash /bmcp/app/stop_bare.sh                                      # Graceful shutdown
```
`start_bare.sh` snapshots pre-installed CUDA/vendor package versions into `protected_packages.txt` as a pip constraint and verifies zero changes after installing missing pure-Python glue deps.

### Authentication is required unless you bind to loopback
With no token configured every caller is an **administrator**. The gateway therefore **refuses to start** when it has no token and would bind to a non-loopback address (the shipped config binds `0.0.0.0`). The startup log then says so and names the fix. Pick one:

| What you want | How |
|---|---|
| A token (normal case) | `export VF_API_TOKEN='<secret>'`, or several with per-user projects via `VF_API_TOKENS` (JSON/YAML file path or inline JSON) |
| Local development only | `export VF_HOST=127.0.0.1` — no token needed on loopback |
| Deliberately unauthenticated on a trusted network | `export VF_ALLOW_INSECURE=1` — only `1`/`true`/`yes`/`on` count |

Tokens reach the gateway through the process environment, so they are visible to anyone who can inspect the container (`nerdctl inspect`) or read the host process environment.

### Default card layout
`config/pool_config.yaml` ships with `active_profile: prod` (12 Wan2.2 + 2 Edit + 1 T2I + 1 Audio). The three-model comparison layout is still there: `export VF_POOL_PROFILE=arena` (10 Wan2.2 + 1 LTX-2.5 + 1 H3 + 2 Edit + 1 T2I + 1 Audio). The arena profile depends on the LTX-2.5 and MiniMax-H3 workers, which have **not** been validated on real hardware yet. A profile change takes effect on the next start.

### Model-path settings
These are read by the workers inside the runtime container. `start_bare.sh` and `start_all.sh` forward them from the host:
| Variable | Used by | Notes |
|---|---|---|
| `VF_WAN22_LORA_PATH` | Wan2.2 worker | **Required for draft mode.** A 4-step draft without the LightX2V Lightning LoRA produces unusable output, so a draft task is rejected with an error when the path is empty or missing. `final` mode does not need it, and neither does `--dry-run`. |
| `VF_H3_EXEC_MODE` | MiniMax-H3 worker | `cpu_offload_encoder` (default) or `int8_convrot` |
| `VF_BIREFNET_DIR` | Edit worker | Defaults to `<models_dir>/BiRefNet` |

### Scheduling and caching behaviour
- Priorities P0 > P1 > P2 are **dequeue priority**, not preemption: a task already running is never interrupted when a higher-priority task arrives.
- The idempotent cache is **global**: it is keyed by task content (model, inputs, prompt, params, seed) with no owner or project dimension, so identical requests from different projects or users share one result. This is intended for a single team on a trusted network.
- `GET /healthz` only reports that the process is up; it does not check Redis or the workers. Use `GET /v1/system/status` (`online_gpus`) for readiness.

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
# final mode (24 steps, no LoRA needed)
CUDA_VISIBLE_DEVICES=0 python3 workers/worker_video_wan22.py --smoke-test --input front.png --out smoke.mp4

# draft mode needs the Lightning LoRA, exactly as it does inside the cluster
# (<your-lora-dir> = wherever the LightX2V 4-step LoRA weights actually live)
VF_WAN22_LORA_PATH=<your-lora-dir> \
  CUDA_VISIBLE_DEVICES=0 python3 workers/worker_video_wan22.py --smoke-test --input front.png --out smoke.mp4 \
  --params-json '{"mode":"draft","fps":16,"duration_sec":4,"num_frames":65}'
```
Add `--dry-run` to validate a worker's pipeline and parameter rules on a machine without a GPU (it writes a placeholder clip and skips model loading; in dry-run the LoRA check is waived because no model is loaded).

## Run Tests Locally
```bash
pip install -r requirements-dev.txt
pytest -v tests/
```
