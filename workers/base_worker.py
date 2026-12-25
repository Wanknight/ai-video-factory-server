"""Base class for single-GPU resident inference workers + standalone smoke-test CLI."""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sys
import tempfile
import threading
import time
import traceback
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Allow running worker scripts directly (`python3 workers/worker_xxx.py`).
SERVER_DIR = Path(__file__).resolve().parent.parent
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from gateway.config import Settings, load_settings
from gateway.scheduler import FairScheduler
from gateway.storage import AssetStorage
from postproc.contact_sheet import VIDEO_EXTS, generate_video_contact_sheet

logger = logging.getLogger("vf.worker")


@dataclass
class InferenceResult:
    output_path: Path
    output_ext: str
    extra_files: Dict[str, Tuple[Path, str]] = field(default_factory=dict)  # key -> (path, ext)
    extra_metadata: Dict[str, Any] = field(default_factory=dict)


def _try_import_torch() -> Any:
    try:
        import torch  # type: ignore

        return torch
    except ImportError:
        return None


def get_cuda_memory_info() -> Tuple[Optional[float], Optional[float]]:
    """Return (vram_used_gb, vram_total_gb) if CUDA is available, else (None, None)."""
    torch = _try_import_torch()
    if torch is None or not torch.cuda.is_available():
        return None, None
    free_b, total_b = torch.cuda.mem_get_info()
    gib = 1024 ** 3
    return round((total_b - free_b) / gib, 2), round(total_b / gib, 2)


def reset_cuda_peak_memory() -> None:
    torch = _try_import_torch()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()


def read_cuda_peak_memory_gb() -> float:
    torch = _try_import_torch()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.synchronize()
        return round(torch.cuda.max_memory_allocated() / (1024 ** 3), 4)
    return 0.0


def seed_everything(seed: Optional[int]) -> int:
    resolved = int(seed) if seed is not None else int(time.time() * 1000) % (2 ** 31 - 1)
    torch = _try_import_torch()
    if torch is not None:
        torch.manual_seed(resolved)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(resolved)
    return resolved


def resolve_model_dir(settings: Settings, pool_name: str, env_override: str = "") -> Path:
    if env_override:
        return Path(env_override)
    pool_cfg = settings.pools.get(pool_name)
    if pool_cfg and pool_cfg.model_path:
        # Respect VF_MODELS_DIR override if base path starts with /bmcp/models
        p = Path(pool_cfg.model_path)
        if str(p).startswith("/bmcp/models/") and str(settings.models_dir) != "/bmcp/models":
            return settings.models_dir / p.name
        return p
    return settings.models_dir


class BaseWorker(ABC):
    """Common lifecycle for every single-GPU worker: load once, heartbeat, dequeue, infer, report."""

    pool_name: str = ""
    default_model_id: str = ""
    worker_label: str = "base"

    def __init__(
        self,
        *,
        gpu_id: int = 0,
        pool: Optional[str] = None,
        settings: Optional[Settings] = None,
        model_dir: Optional[str] = None,
        dry_run: bool = False,
        poll_interval_sec: float = 0.5,
    ):
        self.settings = settings or load_settings()
        self.gpu_id = gpu_id
        self.pool = pool or self.pool_name
        self.model_id = self.default_model_id
        self.model_dir = resolve_model_dir(self.settings, self.pool, model_dir or "")
        self.dry_run = dry_run
        self.poll_interval_sec = poll_interval_sec

        self._stop_event = threading.Event()
        self._state_lock = threading.Lock()
        self._current_task_id: Optional[str] = None
        self._current_project_id: Optional[str] = None
        self._last_peak_vram_gb: Optional[float] = None
        self._model_loaded = False

        self.redis: Any = None
        self.storage: Optional[AssetStorage] = None
        self.scheduler: Optional[FairScheduler] = None

    # ------------------------------------------------------------------
    # Subclass hooks
    # ------------------------------------------------------------------

    @abstractmethod
    def load_model(self) -> None:
        """Load BF16/resident weights onto the bound GPU once at startup."""

    @abstractmethod
    def validate_params(
        self,
        *,
        prompt: str,
        params: Dict[str, Any],
        input_paths: List[Path],
    ) -> Dict[str, Any]:
        """Validate and normalize model-specific parameters; raise ValueError on violations."""

    @abstractmethod
    def run_inference(
        self,
        *,
        prompt: str,
        negative_prompt: str,
        params: Dict[str, Any],
        seed: int,
        input_paths: List[Path],
        work_dir: Path,
    ) -> InferenceResult:
        """Execute a single inference call and write output file(s) inside `work_dir`."""

    # ------------------------------------------------------------------
    # Lifecycle helpers
    # ------------------------------------------------------------------

    def ensure_loaded(self) -> None:
        if self._model_loaded:
            return
        if self.dry_run:
            logger.info("[dry-run] Skipping model weight load for %s (%s)", self.model_id, self.model_dir)
            self._model_loaded = True
            return
        t0 = time.perf_counter()
        logger.info("Loading model '%s' from %s (gpu_id=%d, pool=%s)...", self.model_id, self.model_dir, self.gpu_id, self.pool)
        self.load_model()
        self._model_loaded = True
        used_gb, total_gb = get_cuda_memory_info()
        logger.info(
            "Model '%s' loaded in %.2fs (VRAM %s / %s GB)",
            self.model_id,
            time.perf_counter() - t0,
            used_gb,
            total_gb,
        )

    def _emit_heartbeat(self) -> None:
        if self.scheduler is None:
            return
        used_gb, total_gb = get_cuda_memory_info()
        with self._state_lock:
            tid = self._current_task_id
            pid = self._current_project_id
            peak = self._last_peak_vram_gb
        self.scheduler.record_heartbeat(
            gpu_id=self.gpu_id,
            pool=self.pool,
            model_id=self.model_id,
            status="busy" if tid else "online",
            current_task_id=tid,
            current_project_id=pid,
            vram_used_gb=used_gb,
            vram_total_gb=total_gb,
            peak_vram_gb=peak,
        )

    def _heartbeat_loop(self) -> None:
        interval = max(self.settings.heartbeat_ttl_sec / 3.0, 2.0)
        while not self._stop_event.is_set():
            try:
                self._emit_heartbeat()
            except Exception as exc:
                logger.warning("Heartbeat failed: %s", exc)
            self._stop_event.wait(interval)

    def connect_cluster(self, redis_client: Optional[Any] = None) -> None:
        import redis

        self.redis = redis_client or redis.Redis.from_url(self.settings.redis_url, decode_responses=True)
        self.storage = AssetStorage(self.settings, self.redis)
        self.scheduler = FairScheduler(self.settings, self.redis, self.storage)

    def _resolve_input_paths(self, input_asset_ids: List[str]) -> List[Path]:
        if self.storage is None:
            return []
        paths: List[Path] = []
        for aid in input_asset_ids:
            resolved = self.storage.resolve_asset(aid)
            if resolved is None:
                raise FileNotFoundError(f"Input asset not found in storage: {aid}")
            paths.append(resolved[0])
        return paths

    def process_task(self, task: Dict[str, Any]) -> Dict[str, Any]:
        """Run a single already-dequeued task with VRAM & wall-clock timing."""
        assert self.scheduler is not None and self.storage is not None
        task_id = task["task_id"]
        with self._state_lock:
            self._current_task_id = task_id
            self._current_project_id = task["project_id"]
        self._emit_heartbeat()

        t0 = time.perf_counter()
        peak_vram_gb = 0.0
        try:
            self.ensure_loaded()
            input_paths = self._resolve_input_paths(task.get("input_asset_ids") or [])
            validated = self.validate_params(
                prompt=task.get("prompt") or "",
                params=dict(task.get("params") or {}),
                input_paths=input_paths,
            )
            seed = seed_everything(task.get("seed"))

            if not self.dry_run:
                reset_cuda_peak_memory()
            t_infer = time.perf_counter()
            with tempfile.TemporaryDirectory(prefix=f"vf_{self.worker_label}_") as td:
                result = self.run_inference(
                    prompt=task.get("prompt") or "",
                    negative_prompt=task.get("negative_prompt") or "",
                    params=validated,
                    seed=seed,
                    input_paths=input_paths,
                    work_dir=Path(td),
                )
                infer_sec = time.perf_counter() - t_infer
                peak_vram_gb = 0.0 if self.dry_run else read_cuda_peak_memory_gb()
                with self._state_lock:
                    self._last_peak_vram_gb = peak_vram_gb

                saved_main = self.storage.save_file(
                    result.output_path,
                    ext=result.output_ext,
                    original_name=f"{task_id}.{result.output_ext}",
                )

                extra_outputs: Dict[str, Any] = dict(result.extra_metadata)
                for key, (extra_path, extra_ext) in result.extra_files.items():
                    if extra_path.exists():
                        saved_extra = self.storage.save_file(
                            extra_path,
                            ext=extra_ext,
                            original_name=f"{task_id}_{key}.{extra_ext}",
                        )
                        extra_outputs[f"{key}_asset_id"] = saved_extra["asset_id"]

                # Auto-generate 6-frame contact sheet on video outputs when ffmpeg is available.
                contact_sheet_id: Optional[str] = None
                if f".{result.output_ext.lower()}" in VIDEO_EXTS:
                    try:
                        cs_path = Path(td) / f"{task_id}_cs.jpg"
                        generate_video_contact_sheet(
                            result.output_path,
                            cs_path,
                            num_frames=6,
                            label=f"{self.model_id} seed={seed}",
                        )
                        if cs_path.exists():
                            saved_cs = self.storage.save_file(cs_path, ext="jpg", original_name=cs_path.name)
                            contact_sheet_id = saved_cs["asset_id"]
                    except Exception as cs_exc:
                        logger.warning("Contact sheet skipped for %s: %s", task_id, cs_exc)

            updated = self.scheduler.complete_task(
                task_id,
                output_asset_id=saved_main["asset_id"],
                contact_sheet_id=contact_sheet_id,
                extra_outputs=extra_outputs,
                infer_sec=infer_sec,
                peak_vram_gb=peak_vram_gb,
                gpu_id=self.gpu_id,
            )
            logger.info(
                "Task %s succeeded in %.2fs (peak_vram=%.2f GB, out=%s)",
                task_id,
                infer_sec,
                peak_vram_gb,
                saved_main["asset_id"][:12],
            )
            return updated or {}
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            if not self.dry_run:
                peak_vram_gb = read_cuda_peak_memory_gb()
            err_msg = f"{type(exc).__name__}: {exc}"
            logger.error("Task %s failed after %.2fs: %s\n%s", task_id, elapsed, err_msg, traceback.format_exc())
            updated = self.scheduler.fail_task(
                task_id,
                error=err_msg,
                infer_sec=elapsed,
                peak_vram_gb=peak_vram_gb,
                gpu_id=self.gpu_id,
            )
            return updated or {}
        finally:
            with self._state_lock:
                self._current_task_id = None
                self._current_project_id = None
            self._emit_heartbeat()

    def run_once(self) -> Optional[Dict[str, Any]]:
        assert self.scheduler is not None
        task = self.scheduler.dequeue_task(self.pool, self.gpu_id)
        if task is None:
            return None
        return self.process_task(task)

    def run_forever(self) -> None:
        self.connect_cluster()
        self.ensure_loaded()

        def _handle_stop(_signum: int, _frame: Any) -> None:
            logger.info("Shutdown signal received, stopping worker...")
            self._stop_event.set()

        signal.signal(signal.SIGTERM, _handle_stop)
        signal.signal(signal.SIGINT, _handle_stop)

        hb_thread = threading.Thread(target=self._heartbeat_loop, daemon=True)
        hb_thread.start()
        self._emit_heartbeat()

        logger.info("Worker listening on pool='%s' (gpu_id=%d, model='%s')", self.pool, self.gpu_id, self.model_id)
        while not self._stop_event.is_set():
            try:
                res = self.run_once()
                if res is None:
                    self._stop_event.wait(self.poll_interval_sec)
            except Exception as exc:
                logger.error("Worker loop error: %s", exc)
                self._stop_event.wait(max(self.poll_interval_sec, 1.0))

    # ------------------------------------------------------------------
    # Standalone single-GPU smoke test (NO Redis / NO 16-card cluster needed)
    # ------------------------------------------------------------------

    def run_smoke_test(
        self,
        *,
        prompt: str,
        negative_prompt: str = "",
        params: Optional[Dict[str, Any]] = None,
        seed: int = 42,
        input_paths: Optional[List[Path]] = None,
        output_path: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """Run detached single-GPU smoke test and report exact infer_sec & peak_vram_gb."""
        inputs = [Path(p) for p in (input_paths or [])]
        validated = self.validate_params(prompt=prompt, params=dict(params or {}), input_paths=inputs)
        resolved_seed = seed_everything(seed)

        self.ensure_loaded()
        if not self.dry_run:
            reset_cuda_peak_memory()

        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix=f"vf_smoke_{self.worker_label}_") as td:
            result = self.run_inference(
                prompt=prompt,
                negative_prompt=negative_prompt,
                params=validated,
                seed=resolved_seed,
                input_paths=inputs,
                work_dir=Path(td),
            )
            infer_sec = round(time.perf_counter() - t0, 4)
            peak_vram_gb = 0.0 if self.dry_run else read_cuda_peak_memory_gb()

            final_out = result.output_path
            if output_path is not None:
                output_path = Path(output_path)
                output_path.parent.mkdir(parents=True, exist_ok=True)
                import shutil

                shutil.copy2(result.output_path, output_path)
                final_out = output_path
            else:
                out_dir = Path(tempfile.gettempdir()) / "vf_smoke"
                out_dir.mkdir(parents=True, exist_ok=True)
                target = out_dir / f"smoke_{self.worker_label}.{result.output_ext}"
                import shutil

                shutil.copy2(result.output_path, target)
                final_out = target

            extra_copied: Dict[str, str] = {}
            for key, (ep, eext) in result.extra_files.items():
                if ep.exists():
                    etarget = final_out.with_name(f"{final_out.stem}_{key}.{eext}")
                    import shutil

                    shutil.copy2(ep, etarget)
                    extra_copied[key] = str(etarget)

        return {
            "worker": self.worker_label,
            "model_id": self.model_id,
            "pool": self.pool,
            "gpu_id": self.gpu_id,
            "dry_run": self.dry_run,
            "seed": resolved_seed,
            "infer_sec": infer_sec,
            "peak_vram_gb": peak_vram_gb,
            "output_path": str(final_out),
            "output_ext": result.output_ext,
            "extra_files": extra_copied,
            "extra_metadata": result.extra_metadata,
            "validated_params": validated,
        }


def build_worker_arg_parser(description: str, default_pool: str, default_prompt: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--gpu-id", type=int, default=int(os.getenv("VF_GPU_ID", "0")))
    parser.add_argument("--pool", default=os.getenv("VF_POOL", default_pool))
    parser.add_argument("--model-dir", default="", help="Override model weight directory")
    parser.add_argument("--smoke-test", action="store_true", help="Run detached single-GPU smoke test (no Redis)")
    parser.add_argument("--dry-run", action="store_true", help="Validate pipeline & produce synthetic placeholder output")
    parser.add_argument("--prompt", default=default_prompt)
    parser.add_argument("--negative-prompt", default="")
    parser.add_argument("--input", action="append", default=[], help="Input asset file path (repeatable)")
    parser.add_argument("--params-json", default="{}", help="Extra inference params as JSON object")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="", help="Destination path for smoke-test output")
    parser.add_argument("--once", action="store_true", help="Process at most one queued task and exit")
    parser.add_argument("--log-level", default="INFO")
    return parser


def run_worker_cli(worker_cls: type[BaseWorker], *, description: str, default_prompt: str) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    parser = build_worker_arg_parser(description, worker_cls.pool_name, default_prompt)
    args = parser.parse_args()
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    worker = worker_cls(
        gpu_id=args.gpu_id,
        pool=args.pool,
        model_dir=args.model_dir or None,
        dry_run=args.dry_run,
    )

    if args.smoke_test:
        extra_params = json.loads(args.params_json or "{}")
        report = worker.run_smoke_test(
            prompt=args.prompt,
            negative_prompt=args.negative_prompt,
            params=extra_params,
            seed=args.seed,
            input_paths=[Path(p) for p in args.input],
            output_path=Path(args.out) if args.out else None,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    if args.once:
        worker.connect_cluster()
        worker.ensure_loaded()
        res = worker.run_once()
        print(json.dumps(res or {"status": "empty"}, ensure_ascii=False, indent=2))
        return 0

    worker.run_forever()
    return 0
