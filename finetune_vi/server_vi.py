"""OpenAI-compatible Vietnamese TTS HTTP Server (`/v1/audio/speech`, `/v1/voices`, `/health`).

Supports both PyTorch checkpoints (e.g. `dinhthuan/neutts-air-vi`, merged LoRA)
and on-device CPU GGUF + ONNX int8 models.

Install dependencies:
    pip install fastapi uvicorn soundfile

Run server:
    python finetune_vi/server_vi.py \
        --backbone dinhthuan/neutts-air-vi \
        --voices-dir voices_vi \
        --host 0.0.0.0 --port 8000

Test with curl (OpenAI SDK compatible):
    curl -X POST http://localhost:8000/v1/audio/speech \
        -H "Content-Type: application/json" \
        -d '{"model":"neutts-air-vi","voice":"ha_noi_nu","input":"Xin chào Việt Nam!","response_format":"wav"}' \
        --output speech.wav
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _encode_audio_bytes(wav: np.ndarray, sample_rate: int, fmt: str) -> tuple[bytes, str]:
    """Encode float32 mono waveform into wav or pcm16 bytes."""
    import soundfile as sf

    fmt = fmt.lower()
    wav = np.clip(np.asarray(wav, dtype=np.float32), -1.0, 1.0)
    if fmt == "pcm":
        pcm16 = (wav * 32767.0).astype("<i2")
        return pcm16.tobytes(), "audio/pcm"

    buf = io.BytesIO()
    if fmt == "flac":
        sf.write(buf, wav, sample_rate, format="FLAC")
        return buf.getvalue(), "audio/flac"

    # Default: WAV (16-bit PCM)
    sf.write(buf, wav, sample_rate, format="WAV", subtype="PCM_16")
    return buf.getvalue(), "audio/wav"


def create_app(
    backbone_repo: str,
    codec_repo: str,
    voices_dir: Path,
    backbone_device: str = "auto",
    codec_device: str = "auto",
    lang: str = "vi",
):
    import torch
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import Response
    from pydantic import BaseModel, Field
    from neutts import NeuTTS

    def _auto(dev: str) -> str:
        if dev != "auto":
            return dev
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    is_gguf = backbone_repo.endswith(".gguf") or "gguf" in backbone_repo.lower()
    is_onnx = "onnx" in codec_repo.lower()
    bb_dev = "cpu" if is_gguf and backbone_device == "auto" else _auto(backbone_device)
    cc_dev = "cpu" if is_onnx else _auto(codec_device)

    tts = NeuTTS(
        backbone_repo=backbone_repo,
        backbone_device=bb_dev,
        codec_repo=codec_repo,
        codec_device=cc_dev,
        language=lang,
    )
    infer_lock = threading.Lock()

    registry_path = voices_dir / "voices_vi.json"
    voices_meta: Dict[str, Any] = {}
    voices_codes: Dict[str, Any] = {}

    if registry_path.is_file():
        data = json.loads(registry_path.read_text(encoding="utf-8"))
        for vname, vinfo in data.get("voices", {}).items():
            cpath = voices_dir / vinfo["codes_path"]
            if cpath.is_file():
                voices_meta[vname] = vinfo
                voices_codes[vname] = (
                    np.load(cpath) if cpath.suffix == ".npy" else torch.load(cpath, map_location="cpu")
                )

    app = FastAPI(title="NeuTTS Vietnamese OpenAI-Compatible API", version="1.0.0")

    class SpeechRequest(BaseModel):
        model: str = Field(default="neutts-air-vi")
        input: str = Field(..., min_length=1, description="Vietnamese text to synthesize")
        voice: Optional[str] = Field(default=None, description="Registered voice ID in voices_vi.json")
        response_format: str = Field(default="wav", description="wav | flac | pcm")
        temperature: float = Field(default=0.9, ge=0.1, le=2.0)
        top_k: int = Field(default=50, ge=1, le=200)
        max_chars: int = Field(default=220, ge=50, le=500)

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "backbone": backbone_repo,
            "codec": codec_repo,
            "devices": {"backbone": bb_dev, "codec": cc_dev},
            "voices_loaded": list(voices_meta.keys()),
        }

    @app.get("/v1/voices")
    def list_voices():
        return {"voices": voices_meta}

    @app.post("/v1/audio/speech")
    def synthesize_speech(req: SpeechRequest):
        if not voices_codes:
            raise HTTPException(
                status_code=400,
                detail="No voices registered. Create one first with `python finetune_vi/make_voice_vi.py`.",
            )

        voice_id = req.voice or next(iter(voices_codes.keys()))
        if voice_id not in voices_codes:
            raise HTTPException(
                status_code=404,
                detail=f"Unknown voice '{voice_id}'. Available: {list(voices_codes.keys())}",
            )

        ref_codes = voices_codes[voice_id]
        ref_text = voices_meta[voice_id]["transcript"]

        t0 = time.perf_counter()
        with infer_lock:
            wav = tts.infer_long(
                text=req.input,
                ref_codes=ref_codes,
                ref_text=ref_text,
                temperature=req.temperature,
                top_k=req.top_k,
                max_chars=req.max_chars,
            )
        elapsed = time.perf_counter() - t0
        audio_dur = len(wav) / float(tts.sample_rate)
        rtf = elapsed / max(audio_dur, 1e-6)

        payload, media_type = _encode_audio_bytes(wav, tts.sample_rate, req.response_format)
        return Response(
            content=payload,
            media_type=media_type,
            headers={
                "X-Audio-Duration-Sec": f"{audio_dur:.3f}",
                "X-Inference-Sec": f"{elapsed:.3f}",
                "X-RTF": f"{rtf:.3f}",
                "X-Voice": voice_id,
            },
        )

    return app


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run OpenAI-compatible Vietnamese NeuTTS server.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--backbone", type=str, default="dinhthuan/neutts-air-vi")
    parser.add_argument("--codec", type=str, default="neuphonic/neucodec")
    parser.add_argument("--voices-dir", type=str, default="voices_vi")
    parser.add_argument("--backbone-device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--codec-device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--lang", type=str, default="vi")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    import uvicorn

    app = create_app(
        backbone_repo=args.backbone,
        codec_repo=args.codec,
        voices_dir=Path(args.voices_dir),
        backbone_device=args.backbone_device,
        codec_device=args.codec_device,
        lang=args.lang,
    )
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
