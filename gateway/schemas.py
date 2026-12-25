"""Pydantic request/response schemas for all Video Factory HTTP API endpoints."""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class Priority(str, Enum):
    P0 = "P0"  # Urgent HITL rework
    P1 = "P1"  # Normal production
    P2 = "P2"  # Low-priority eval / sweep


class TaskStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELED = "canceled"


class SweepMode(str, Enum):
    MULTI_SEED = "multi_seed"
    AB_SWEEP = "ab_sweep"


# ---------------------------------------------------------------------------
# Assets
# ---------------------------------------------------------------------------


class AssetUploadResponse(BaseModel):
    asset_id: str
    sha256: str
    ext: str
    size_bytes: int
    url: str
    deduplicated: bool = False


# ---------------------------------------------------------------------------
# Batches & Tasks
# ---------------------------------------------------------------------------


class BatchTaskInput(BaseModel):
    task_type: str = Field(..., description="e.g. i2v, video_i2v, edit_image, gen_image, gen_audio")
    model_id: Optional[str] = Field(None, description="e.g. wan22, ltx25, h3, qwen-image-edit, qwen-image, qwen3-tts-asr")
    input_asset_ids: List[str] = Field(default_factory=list)
    prompt: str = ""
    negative_prompt: str = ""
    params: Dict[str, Any] = Field(default_factory=dict)
    seed: Optional[int] = None
    model_rev: Optional[str] = None
    meta: Dict[str, Any] = Field(default_factory=dict, description="Optional trace metadata (shot_id, skill_version, etc.)")


class BatchSubmitRequest(BaseModel):
    project_id: str = Field(..., min_length=1, max_length=128)
    priority: Priority = Priority.P1
    use_cache: bool = True
    owner: Optional[str] = None
    tasks: List[BatchTaskInput] = Field(..., min_length=1)


class BatchSubmitResponse(BaseModel):
    batch_id: str
    project_id: str
    priority: Priority
    task_ids: List[str]
    cache_hit_count: int = 0
    queued_count: int = 0


class TaskDetail(BaseModel):
    task_id: str
    batch_id: str
    exp_id: Optional[str] = None
    project_id: str
    priority: Priority
    pool: str
    task_type: str
    model_id: str
    model_rev: str = "v1"
    status: TaskStatus
    prompt: str = ""
    negative_prompt: str = ""
    params: Dict[str, Any] = Field(default_factory=dict)
    seed: Optional[int] = None
    input_asset_ids: List[str] = Field(default_factory=list)
    input_asset_hashes: List[str] = Field(default_factory=list)
    output_asset_id: Optional[str] = None
    output_url: Optional[str] = None
    contact_sheet_id: Optional[str] = None
    contact_sheet_url: Optional[str] = None
    extra_outputs: Dict[str, Any] = Field(default_factory=dict)
    gpu_id: Optional[int] = None
    queue_wait_sec: Optional[float] = None
    infer_sec: Optional[float] = None
    peak_vram_gb: Optional[float] = None
    cache_hit: bool = False
    cache_key: str = ""
    error: Optional[str] = None
    owner: str = "anonymous"
    source_ip: str = ""
    meta: Dict[str, Any] = Field(default_factory=dict)
    created_at: float
    started_at: Optional[float] = None
    finished_at: Optional[float] = None


class BatchStatusSummary(BaseModel):
    total: int
    queued: int
    running: int
    succeeded: int
    failed: int
    canceled: int
    cache_hits: int


class BatchStatusResponse(BaseModel):
    batch_id: str
    project_id: str
    priority: Priority
    status: str  # queued | running | completed | partial_failed | canceled
    summary: BatchStatusSummary
    tasks: List[TaskDetail]


class BatchCancelResponse(BaseModel):
    batch_id: str
    canceled_task_count: int


# ---------------------------------------------------------------------------
# Experiments / Sweep
# ---------------------------------------------------------------------------


class ExperimentSweepRequest(BaseModel):
    project_id: str = Field(..., min_length=1, max_length=128)
    priority: Priority = Priority.P2
    use_cache: bool = True
    mode: SweepMode = SweepMode.AB_SWEEP
    task_type: str
    model_id: Optional[str] = None
    input_asset_ids: List[str] = Field(default_factory=list)
    prompt: str = ""
    negative_prompt: str = ""
    params: Dict[str, Any] = Field(default_factory=dict)
    seed: Optional[int] = None
    owner: Optional[str] = None
    meta: Dict[str, Any] = Field(default_factory=dict)
    # Variants dictionary expanded via Cartesian product.
    # Keys may be top-level ("model_id", "prompt", "negative_prompt", "seed", "input_asset_ids")
    # or parameter keys placed into each variant's `params` dict (e.g. "steps", "cfg", "lora_strength").
    variants: Dict[str, List[Any]] = Field(default_factory=dict)


class ExperimentSweepResponse(BaseModel):
    exp_id: str
    batch_id: str
    project_id: str
    mode: SweepMode
    variant_count: int
    task_ids: List[str]


class ExperimentVariantResult(BaseModel):
    index: int
    label: str
    task_id: str
    model_id: str
    pool: str
    status: TaskStatus
    variant_overrides: Dict[str, Any] = Field(default_factory=dict)
    output_asset_id: Optional[str] = None
    output_url: Optional[str] = None
    contact_sheet_id: Optional[str] = None
    contact_sheet_url: Optional[str] = None
    infer_sec: Optional[float] = None
    peak_vram_gb: Optional[float] = None
    cache_hit: bool = False
    error: Optional[str] = None


class ExperimentStatusResponse(BaseModel):
    exp_id: str
    batch_id: str
    project_id: str
    mode: SweepMode
    status: str  # queued | running | completed | partial_failed | canceled
    variant_count: int
    summary: BatchStatusSummary
    contact_sheet_ids: List[str] = Field(default_factory=list)
    comparison_grid_id: Optional[str] = None
    comparison_grid_url: Optional[str] = None
    variants: List[ExperimentVariantResult] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Projects & System Status
# ---------------------------------------------------------------------------


class ProjectStatusItem(BaseModel):
    project_id: str
    queued_tasks: int
    queued_by_priority: Dict[str, int] = Field(default_factory=dict)
    running_tasks: int
    occupied_gpus: int
    gpu_share_pct: float
    total_submitted: int = 0
    succeeded: int = 0
    failed: int = 0
    canceled: int = 0
    completion_rate: float = 0.0


class ProjectsResponse(BaseModel):
    active_gpu_count: int
    total_gpus: int
    projects: List[ProjectStatusItem]


class ProjectCancelResponse(BaseModel):
    project_id: str
    canceled_count: int


class GpuCardStatus(BaseModel):
    gpu_id: int
    pool: str
    expected_model_id: str
    model_id: Optional[str] = None
    status: str  # online | busy | offline
    current_task_id: Optional[str] = None
    current_project_id: Optional[str] = None
    vram_used_gb: Optional[float] = None
    vram_total_gb: Optional[float] = None
    peak_vram_gb: Optional[float] = None
    heartbeat_age_sec: Optional[float] = None
    completed_tasks: int = 0
    failed_tasks: int = 0


class PoolQueueDepth(BaseModel):
    pool: str
    total_queued: int
    by_priority: Dict[str, int] = Field(default_factory=dict)
    online_gpus: int = 0
    total_gpus: int = 0


class SystemStatusResponse(BaseModel):
    profile: str
    total_gpus: int
    online_gpus: int
    busy_gpus: int
    offline_gpus: int
    disk_total_gb: float
    disk_used_gb: float
    disk_free_gb: float
    auth_enabled: bool
    timestamp: float
    gpus: List[GpuCardStatus]
    pools: List[PoolQueueDepth]


# ---------------------------------------------------------------------------
# Monitoring / Model Metrics
# ---------------------------------------------------------------------------


class ModelMetricsItem(BaseModel):
    model_id: str
    pool: str
    task_count: int
    succeeded: int
    failed: int
    canceled: int
    success_rate: float
    cache_hit_count: int
    cache_hit_rate: float
    queue_wait_sec_avg: Optional[float] = None
    queue_wait_sec_p95: Optional[float] = None
    infer_sec_avg: Optional[float] = None
    infer_sec_p95: Optional[float] = None
    peak_vram_gb_avg: Optional[float] = None
    peak_vram_gb_max: Optional[float] = None
    recent_errors: List[str] = Field(default_factory=list)


class ModelMetricsResponse(BaseModel):
    window_hours: float
    total_records: int
    by_model: List[ModelMetricsItem]
    by_project: List[Dict[str, Any]] = Field(default_factory=list)
    recent_tasks: List[Dict[str, Any]] = Field(default_factory=list)
