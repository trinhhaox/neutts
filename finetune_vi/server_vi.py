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
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class SpeechRequest(BaseModel):
    model: str = Field(default="neutts-air-vi")
    input: str = Field(..., min_length=1, description="Vietnamese text to synthesize")
    voice: Optional[str] = Field(default=None, description="Registered voice ID in voices_vi.json")
    response_format: str = Field(default="wav", description="wav | flac | pcm")
    temperature: float = Field(default=0.75, ge=0.1, le=2.0)
    top_k: int = Field(default=40, ge=1, le=200)
    max_chars: int = Field(default=220, ge=50, le=500)


class CreateVoiceRequest(BaseModel):
    name: str = Field(..., min_length=1)
    transcript: str = Field(..., min_length=1)
    audio_base64: str = Field(..., min_length=10)
    filename: str = Field(default="voice.wav")


class SrtSpeechRequest(BaseModel):
    model: str = Field(default="neutts-air-vi")
    srt_content: str = Field(..., min_length=1, description="Raw UTF-8 .srt subtitle content")
    voice: Optional[str] = Field(default=None)
    response_format: str = Field(default="wav")
    temperature: float = Field(default=0.75, ge=0.1, le=2.0)
    top_k: int = Field(default=40, ge=1, le=200)
    sync_timestamps: bool = Field(default=True, description="Place each subtitle line at its SRT start timestamp")


_SRT_TIME_RE = re.compile(
    r"(\d{1,2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{1,2}):(\d{2}):(\d{2})[,.](\d{3})"
)


def parse_srt_entries(srt_text: str) -> List[Tuple[float, float, str]]:
    """Parse SRT content into list of (start_sec, end_sec, cleaned_text)."""
    blocks = re.split(r"\r?\n\s*\r?\n", srt_text.strip())
    entries: List[Tuple[float, float, str]] = []
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        time_idx = -1
        m = None
        for i, ln in enumerate(lines):
            m = _SRT_TIME_RE.search(ln)
            if m:
                time_idx = i
                break
        if m is None or time_idx < 0:
            continue
        start_s = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)) + int(m.group(4)) / 1000.0
        end_s = int(m.group(5)) * 3600 + int(m.group(6)) * 60 + int(m.group(7)) + int(m.group(8)) / 1000.0
        text_lines = lines[time_idx + 1 :]
        text = re.sub(r"<[^>]+>", "", " ".join(text_lines)).strip()
        if text:
            entries.append((start_s, end_s, text))
    return entries


def _polish_waveform(wav: np.ndarray, sample_rate: int) -> np.ndarray:
    """Remove DC offset, apply gentle 10ms edge fades, and prevent clipping."""
    wav = np.asarray(wav, dtype=np.float32)
    if len(wav) == 0:
        return wav
    wav = wav - float(np.mean(wav))
    peak = float(np.max(np.abs(wav)))
    if peak > 0.96:
        wav = wav * (0.95 / peak)
    fade = min(int(0.01 * sample_rate), len(wav) // 4)
    if fade > 0:
        wav[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        wav[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return np.clip(wav, -1.0, 1.0)


def _ensure_terminal_punct(text: str) -> str:
    """Ensure trailing punctuation so TTS ends with natural falling intonation."""
    t = text.strip()
    if t and t[-1] not in ".?!…":
        t += "."
    return t


def _encode_audio_bytes(wav: np.ndarray, sample_rate: int, fmt: str) -> tuple[bytes, str]:
    """Encode float32 mono waveform into wav or pcm16 bytes."""
    import soundfile as sf

    fmt = fmt.lower()
    wav = _polish_waveform(wav, sample_rate)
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
    import base64
    import subprocess
    import tempfile
    import torch
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import HTMLResponse, Response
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
    # Enable Metal (MPS) or CUDA GPU acceleration automatically for GGUF as well
    bb_dev = _auto(backbone_device)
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

    @app.get("/", response_class=HTMLResponse)
    def web_ui():
        ui_file = Path(__file__).resolve().parent / "web_ui.html"
        if not ui_file.is_file():
            raise HTTPException(status_code=404, detail="web_ui.html not found")
        return HTMLResponse(ui_file.read_text(encoding="utf-8"))

    @app.get("/favicon.ico")
    def favicon():
        return Response(status_code=204)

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

    @app.post("/v1/voices/create")
    def create_voice(req: CreateVoiceRequest):
        if is_onnx:
            raise HTTPException(
                status_code=400,
                detail="ONNX decoder-only mode cannot encode new voices. Use PyTorch codec or make_voice_vi.py.",
            )
        import soundfile as sf
        from neutts.vi_normalizer import normalize_vietnamese_text

        safe_name = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in req.name.strip())
        if not safe_name:
            raise HTTPException(status_code=400, detail="Tên giọng không hợp lệ.")

        raw_bytes = base64.b64decode(req.audio_base64)
        ext = Path(req.filename).suffix or ".wav"
        with tempfile.TemporaryDirectory() as td:
            src_p = Path(td) / f"in{ext}"
            wav_p = Path(td) / "out16k.wav"
            src_p.write_bytes(raw_bytes)
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(src_p), "-af", "highpass=f=80", "-ac", "1", "-ar", "16000", str(wav_p)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            wav, sr = sf.read(str(wav_p), dtype="float32", always_2d=False)
            if wav.ndim > 1:
                wav = wav.mean(axis=-1)
            peak = float(np.max(np.abs(wav))) if len(wav) > 0 else 0.0
            if peak > 1e-6:
                wav = wav * (0.90 / peak)
            dur = round(len(wav) / float(sr), 2)

            with infer_lock:
                wav_t = torch.from_numpy(wav).float().unsqueeze(0).unsqueeze(0).to(cc_dev)
                with torch.no_grad():
                    codes = tts.codec.encode_code(audio_or_path=wav_t).squeeze(0).squeeze(0).cpu()

        voices_dir.mkdir(parents=True, exist_ok=True)
        codes_file = voices_dir / f"{safe_name}.pt"
        torch.save(codes, codes_file)

        entry = {
            "codes_path": codes_file.name,
            "transcript": req.transcript.strip(),
            "normalized_transcript": normalize_vietnamese_text(req.transcript.strip()),
            "language": lang,
            "region": "north",
            "gender": "unknown",
            "description": f"Giọng tải lên ({dur}s)",
            "duration_s": dur,
            "n_tokens": int(codes.numel()),
        }
        voices_meta[safe_name] = entry
        voices_codes[safe_name] = codes
        reg = {"voices": voices_meta}
        registry_path.write_text(json.dumps(reg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return {"voice": safe_name, "duration_s": dur, "n_tokens": int(codes.numel())}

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
        clean_input = _ensure_terminal_punct(req.input)
        with infer_lock:
            wav = tts.infer_long(
                text=clean_input,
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

    @app.post("/v1/audio/srt")
    def synthesize_srt(req: SrtSpeechRequest):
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

        entries = parse_srt_entries(req.srt_content)
        if not entries:
            raise HTTPException(status_code=400, detail="Không tìm thấy dòng phụ đề hợp lệ trong file .srt.")

        ref_codes = voices_codes[voice_id]
        ref_text = voices_meta[voice_id]["transcript"]
        sr = tts.sample_rate

        t0 = time.perf_counter()
        if not req.sync_timestamps:
            full_text = " ".join(text for _, _, text in entries)
            with infer_lock:
                wav = tts.infer_long(
                    text=full_text,
                    ref_codes=ref_codes,
                    ref_text=ref_text,
                    temperature=req.temperature,
                    top_k=req.top_k,
                )
        else:
            # Synthesize each cue and place it on the timeline at its SRT start timestamp
            segments: List[Tuple[int, np.ndarray]] = []
            cursor = 0
            with infer_lock:
                for start_s, _end_s, text in entries:
                    seg = np.asarray(
                        tts.infer_long(
                            text=text,
                            ref_codes=ref_codes,
                            ref_text=ref_text,
                            temperature=req.temperature,
                            top_k=req.top_k,
                        ),
                        dtype=np.float32,
                    )
                    target_pos = max(cursor, int(round(start_s * sr)))
                    segments.append((target_pos, seg))
                    cursor = target_pos + len(seg) + int(0.05 * sr)

            total_samples = max((pos + len(seg) for pos, seg in segments), default=0)
            wav = np.zeros(total_samples, dtype=np.float32)
            for pos, seg in segments:
                wav[pos : pos + len(seg)] = seg

        elapsed = time.perf_counter() - t0
        audio_dur = len(wav) / float(sr)
        rtf = elapsed / max(audio_dur, 1e-6)
        payload, media_type = _encode_audio_bytes(wav, sr, req.response_format)
        return Response(
            content=payload,
            media_type=media_type,
            headers={
                "X-Audio-Duration-Sec": f"{audio_dur:.3f}",
                "X-Inference-Sec": f"{elapsed:.3f}",
                "X-RTF": f"{rtf:.3f}",
                "X-Voice": voice_id,
                "X-Subtitle-Count": str(len(entries)),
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
