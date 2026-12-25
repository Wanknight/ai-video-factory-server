"""audio_pool worker: Qwen3-TTS-12Hz-1.7B-CustomVoice + Qwen3-ASR-1.7B word timestamps."""

from __future__ import annotations

import json
import os
import sys
import wave
from pathlib import Path
from typing import Any, Dict, List

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "workers"

from .base_worker import BaseWorker, InferenceResult, _try_import_torch, run_worker_cli


def _synthesize_silent_wav(path: Path, text: str, sample_rate: int = 24000) -> float:
    # Approximate Chinese speech duration (~4 chars/sec per design spec).
    duration = max(len(text.strip()) / 4.0, 0.5)
    n_frames = int(duration * sample_rate)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * n_frames)
    return duration


def _build_mock_timestamps(text: str, duration_sec: float) -> Dict[str, Any]:
    clean = [ch for ch in text.strip() if not ch.isspace()]
    if not clean:
        return {"text": "", "duration_ms": int(duration_sec * 1000), "words": []}
    step_ms = (duration_sec * 1000.0) / len(clean)
    words = [
        {"word": ch, "start_ms": int(round(i * step_ms)), "end_ms": int(round((i + 1) * step_ms))}
        for i, ch in enumerate(clean)
    ]
    return {"text": text.strip(), "duration_ms": int(round(duration_sec * 1000)), "words": words}


def _unwrap_nested_model_dir(path: Path) -> Path:
    """Handle downloaded archives with an extra identical subdir (e.g. X/X/config.json)."""
    if (path / "config.json").exists():
        return path
    nested = path / path.name
    if (nested / "config.json").exists():
        return nested
    return path


class AudioWorker(BaseWorker):
    pool_name = "audio"
    default_model_id = "qwen3-tts-asr"
    worker_label = "audio"

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        self.model_dir = _unwrap_nested_model_dir(self.model_dir)
        self.tts_model: Any = None
        self.asr_model: Any = None
        raw_asr_dir = Path(os.getenv("VF_ASR_MODEL_DIR") or (self.settings.models_dir / "Qwen3-ASR-1.7B"))
        self.asr_dir = _unwrap_nested_model_dir(raw_asr_dir)

    def load_model(self) -> None:
        torch = _try_import_torch()
        if torch is None:
            raise RuntimeError("PyTorch is required in real GPU mode (use --dry-run on non-GPU hosts).")
        from transformers import AutoModel, pipeline  # type: ignore

        self.tts_model = AutoModel.from_pretrained(
            str(self.model_dir),
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
        ).to("cuda")
        self.asr_model = pipeline(
            "automatic-speech-recognition",
            model=str(self.asr_dir),
            torch_dtype=torch.bfloat16,
            device=0,
            return_timestamps="word",
        )

    def validate_params(
        self,
        *,
        prompt: str,
        params: Dict[str, Any],
        input_paths: List[Path],
    ) -> Dict[str, Any]:
        if not prompt.strip():
            raise ValueError("audio worker requires non-empty narration text in `prompt`.")
        voice = str(params.get("voice") or params.get("voice_style") or "professional_male_zh")
        sample_rate = int(params.get("sample_rate", 24000))
        speed = float(params.get("speed", 1.0))
        if not (0.5 <= speed <= 2.0):
            raise ValueError(f"speed must be in [0.5, 2.0], got {speed}")
        return {
            "voice": voice,
            "sample_rate": sample_rate,
            "speed": speed,
            "language": str(params.get("language", "zh")),
        }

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
        wav_path = work_dir / "narration.wav"
        ts_path = work_dir / "timestamps.json"

        if self.dry_run:
            dur = _synthesize_silent_wav(wav_path, prompt, sample_rate=params["sample_rate"])
            ts_payload = _build_mock_timestamps(prompt, dur)
            ts_path.write_text(json.dumps(ts_payload, ensure_ascii=False, indent=2), encoding="utf-8")
            return InferenceResult(
                output_path=wav_path,
                output_ext="wav",
                extra_files={"timestamps": (ts_path, "json")},
                extra_metadata={"duration_ms": ts_payload["duration_ms"], "voice": params["voice"]},
            )

        import soundfile as sf  # type: ignore

        # Stage 1: Qwen3-TTS narration synthesis
        wav_data, sr = self.tts_model.generate(
            text=prompt,
            voice=params["voice"],
            speed=params["speed"],
            language=params["language"],
        )
        sf.write(str(wav_path), wav_data, int(sr))
        duration_sec = len(wav_data) / float(sr)

        # Stage 2: Qwen3-ASR millisecond word-level timestamp alignment
        asr_out = self.asr_model(str(wav_path))
        chunks = asr_out.get("chunks") or []
        words = []
        for ch in chunks:
            ts = ch.get("timestamp") or (0.0, 0.0)
            start_ms = int(round((ts[0] or 0.0) * 1000))
            end_ms = int(round((ts[1] or (ts[0] or 0.0)) * 1000))
            words.append({"word": str(ch.get("text", "")).strip(), "start_ms": start_ms, "end_ms": end_ms})

        ts_payload = {
            "text": prompt.strip(),
            "duration_ms": int(round(duration_sec * 1000)),
            "words": words,
        }
        ts_path.write_text(json.dumps(ts_payload, ensure_ascii=False, indent=2), encoding="utf-8")

        return InferenceResult(
            output_path=wav_path,
            output_ext="wav",
            extra_files={"timestamps": (ts_path, "json")},
            extra_metadata={"duration_ms": ts_payload["duration_ms"], "voice": params["voice"]},
        )


def main() -> int:
    return run_worker_cli(
        AudioWorker,
        description="audio_pool worker: Qwen3-TTS narration + Qwen3-ASR word timestamps",
        default_prompt="三秒极速开锁，重新定义入户安全。",
    )


if __name__ == "__main__":
    raise SystemExit(main())
