"""audio_pool worker: Qwen3-TTS-12Hz-1.7B-CustomVoice + Qwen3-ASR-1.7B word timestamps."""

from __future__ import annotations

import json
import logging
import os
import sys
import wave
from pathlib import Path
from typing import Any, Dict, List

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "workers"

from .base_worker import BaseWorker, InferenceResult, _try_import_torch, run_worker_cli

logger = logging.getLogger("vf.worker.audio")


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


def _patch_transformers_check_model_inputs() -> None:
    """Bridge transformers 4.x `@check_model_inputs()` calls ONLY if running on transformers 5.x."""
    try:
        import transformers  # type: ignore
        import transformers.utils as _tu  # type: ignore
        import transformers.utils.generic as _tg  # type: ignore
    except Exception:
        return

    if not str(getattr(transformers, "__version__", "")).startswith("5."):
        return

    orig = getattr(_tg, "check_model_inputs", None)
    if orig is None or getattr(orig, "_vf_compat_patched", False):
        return

    def _compat_cmi(func=None, *args: Any, **kwargs: Any):
        if func is None:
            return lambda f: orig(f, *args, **kwargs)
        return orig(func, *args, **kwargs)

    _compat_cmi._vf_compat_patched = True  # type: ignore[attr-defined]
    _tg.check_model_inputs = _compat_cmi
    if hasattr(_tu, "check_model_inputs"):
        _tu.check_model_inputs = _compat_cmi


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

        # Stage 1: Qwen3-TTS-12Hz-1.7B-CustomVoice (uses official `qwen_tts` package per model README).
        _patch_transformers_check_model_inputs()
        try:
            from qwen_tts import Qwen3TTSModel  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                f"Failed to import 'qwen_tts' ({exc}). "
                "Install pure-Python deps into /bmcp/pydeps with --no-deps (do NOT overwrite torch)."
            ) from exc

        attn_impl = os.getenv("VF_TTS_ATTN_IMPL", "sdpa").strip() or "sdpa"
        self.tts_model = Qwen3TTSModel.from_pretrained(
            str(self.model_dir),
            device_map="cuda:0",
            dtype=torch.bfloat16,
            attn_implementation=attn_impl,
        )

        # Stage 2: Qwen3-ASR-1.7B (optional when running inside isolated transformers 4.57.3 TTS env).
        self.asr_model = None
        skip_asr = os.getenv("VF_SKIP_ASR", "0").strip().lower() in {"1", "true", "yes"}
        if not skip_asr:
            try:
                from transformers import pipeline  # type: ignore

                self.asr_model = pipeline(
                    "automatic-speech-recognition",
                    model=str(self.asr_dir),
                    dtype=torch.bfloat16,
                    device=0,
                    return_timestamps="word",
                )
            except Exception as exc:
                logger.warning(
                    "Qwen3-ASR could not load in the current transformers environment (%s). "
                    "Continuing in TTS-only mode; word timestamps will be approximated from duration.",
                    exc,
                )

    def _resolve_tts_speaker(self, requested: str) -> str:
        """Map friendly voice_style aliases to valid Qwen3-TTS CustomVoice speaker names."""
        alias_map = {
            "professional_male_zh": "ryan",
            "male_zh": "uncle_fu",
            "female_zh": "vivian",
            "warm_female_zh": "serena",
        }
        candidate = alias_map.get(requested.lower(), requested.lower())
        if hasattr(self.tts_model, "get_supported_speakers"):
            try:
                supported = [str(s) for s in (self.tts_model.get_supported_speakers() or [])]
                if supported:
                    lower_map = {s.lower(): s for s in supported}
                    if candidate in lower_map:
                        return lower_map[candidate]
                    for fallback in ("vivian", "ryan", "serena"):
                        if fallback in lower_map:
                            return lower_map[fallback]
                    return supported[0]
            except Exception:
                pass
        return candidate or "vivian"

    def validate_params(
        self,
        *,
        prompt: str,
        params: Dict[str, Any],
        input_paths: List[Path],
    ) -> Dict[str, Any]:
        if not prompt.strip():
            raise ValueError("audio worker requires non-empty narration text in `prompt`.")
        voice = str(params.get("voice") or params.get("voice_style") or "Vivian")
        instruct = str(params.get("instruct") or "")
        sample_rate = int(params.get("sample_rate", 24000))
        speed = float(params.get("speed", 1.0))
        if not (0.5 <= speed <= 2.0):
            raise ValueError(f"speed must be in [0.5, 2.0], got {speed}")
        lang_raw = str(params.get("language", "Chinese"))
        language = "Chinese" if lang_raw.lower() in {"zh", "zh-cn", "chinese"} else (
            "English" if lang_raw.lower() in {"en", "en-us", "english"} else lang_raw
        )
        return {
            "voice": voice,
            "instruct": instruct,
            "sample_rate": sample_rate,
            "speed": speed,
            "language": language,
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

        # Stage 1: Qwen3-TTS narration synthesis via generate_custom_voice()
        speaker = self._resolve_tts_speaker(params["voice"])
        wavs, sr = self.tts_model.generate_custom_voice(
            text=prompt,
            language=params["language"],
            speaker=speaker,
            instruct=params["instruct"] or "",
        )
        wav_data = wavs[0] if isinstance(wavs, (list, tuple)) else wavs
        sf.write(str(wav_path), wav_data, int(sr))
        duration_sec = len(wav_data) / float(sr)

        # Stage 2: Qwen3-ASR millisecond word-level timestamp alignment (or uniform fallback).
        if self.asr_model is not None:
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
                "speaker": speaker,
                "aligned": "asr",
                "words": words,
            }
        else:
            ts_payload = _build_mock_timestamps(prompt, duration_sec)
            ts_payload["speaker"] = speaker
            ts_payload["aligned"] = "estimated"
        ts_path.write_text(json.dumps(ts_payload, ensure_ascii=False, indent=2), encoding="utf-8")

        return InferenceResult(
            output_path=wav_path,
            output_ext="wav",
            extra_files={"timestamps": (ts_path, "json")},
            extra_metadata={"duration_ms": ts_payload["duration_ms"], "voice": speaker},
        )


def main() -> int:
    return run_worker_cli(
        AudioWorker,
        description="audio_pool worker: Qwen3-TTS narration + Qwen3-ASR word timestamps",
        default_prompt="三秒极速开锁，重新定义入户安全。",
    )


if __name__ == "__main__":
    raise SystemExit(main())
