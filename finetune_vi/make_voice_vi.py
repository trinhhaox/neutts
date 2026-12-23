"""Create, validate, and register reusable Vietnamese reference voices (.pt + voices_vi.json).

Performs quality diagnostics inspired by NeuTTS Mini's `neutts_voice_create_ex`:
- Warns if speech is too short (< 3s), too long (> 15s), too quiet (RMS < -35 dBFS),
  or clipped (peak >= 0.995).
- Trims leading/trailing silence, resamples to 16kHz mono, peak-normalizes, and
  encodes once with NeuCodec so inference (including ONNX CPU mode) needs zero
  re-encoding overhead.

Example:
    python finetune_vi/make_voice_vi.py \
        --audio samples/my_voice.wav \
        --name "ha_noi_nu" \
        --transcript "Xin chào, tôi là trợ lý giọng nói tiếng Việt." \
        --region north --gender female \
        --out-dir voices_vi
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neutts.vi_normalizer import normalize_vietnamese_text

REGION_TO_LANG = {
    "north": "vi",
    "central": "vi-vn-x-central",
    "south": "vi-vn-x-south",
}


def inspect_voice_quality(wav: np.ndarray, sr: int) -> Tuple[Dict[str, float], List[str]]:
    """Compute basic acoustic quality metrics and actionable warnings."""
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=-1 if wav.shape[-1] <= 8 else 0)

    duration_s = len(wav) / float(max(sr, 1))
    peak = float(np.max(np.abs(wav))) if len(wav) > 0 else 0.0
    rms = float(np.sqrt(np.mean(wav ** 2))) if len(wav) > 0 else 0.0
    rms_dbfs = 20.0 * np.log10(max(rms, 1e-9))

    # Check edge energy (first/last 50ms) for abrupt cut or edge noise
    edge_n = min(int(sr * 0.05), max(len(wav) // 4, 1))
    edge_rms = float(
        max(
            np.sqrt(np.mean(wav[:edge_n] ** 2)) if len(wav) >= edge_n else 0.0,
            np.sqrt(np.mean(wav[-edge_n:] ** 2)) if len(wav) >= edge_n else 0.0,
        )
    )

    warnings: List[str] = []
    if duration_s < 3.0:
        warnings.append(f"SHORT ({duration_s:.2f}s < 3.0s): giọng clone có thể kém giống giọng gốc.")
    if duration_s > 15.0:
        warnings.append(f"LONG ({duration_s:.2f}s > 15.0s): tăng độ trễ mỗi lần sinh (khuyên dùng 5–8s).")
    if rms_dbfs < -35.0:
        warnings.append(f"QUIET (RMS {rms_dbfs:.1f} dBFS): âm lượng ghi âm quá nhỏ, dễ lẫn nhiễu nền.")
    if peak >= 0.995:
        warnings.append("CLIPPED (peak >= 0.995): tín hiệu có dấu hiệu vỡ tiếng (clipping).")
    if rms > 1e-6 and edge_rms > rms * 0.8:
        warnings.append("EDGE_NOISE: có âm thanh lớn ngay sát mép đầu/cuối clip, nên chừa ~0.1s khoảng lặng.")

    metrics = {
        "duration_s": round(duration_s, 3),
        "peak": round(peak, 4),
        "rms_dbfs": round(rms_dbfs, 2),
    }
    return metrics, warnings


def load_voice_registry(registry_path: Path) -> Dict[str, Any]:
    if registry_path.is_file():
        return json.loads(registry_path.read_text(encoding="utf-8"))
    return {"voices": {}}


def save_voice_registry(registry_path: Path, data: Dict[str, Any]) -> None:
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate, encode, and register a Vietnamese reference voice for NeuTTS.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--audio", type=str, required=True, help="Input reference audio (.wav/.flac/.mp3)")
    parser.add_argument("--name", type=str, required=True, help="Voice ID (e.g. ha_noi_nu, sai_gon_nam)")
    parser.add_argument("--transcript", type=str, required=True, help="Exact Vietnamese transcript of the clip")
    parser.add_argument("--region", type=str, default="north", choices=["north", "central", "south"])
    parser.add_argument("--gender", type=str, default="unknown", choices=["female", "male", "unknown"])
    parser.add_argument("--description", type=str, default="", help="Optional human-readable voice description")
    parser.add_argument("--out-dir", type=str, default="voices_vi", help="Directory to store .pt and voices_vi.json")
    parser.add_argument("--codec-repo", type=str, default="neuphonic/neucodec")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--trim-db", type=float, default=30.0)
    args = parser.parse_args()

    import librosa
    import soundfile as sf
    import torch
    from neucodec import NeuCodec

    audio_path = Path(args.audio)
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    wav, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=-1 if wav.shape[-1] <= 8 else 0)
    if sr != 16000:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
        sr = 16000
    if args.trim_db > 0 and len(wav) > 0:
        wav, _ = librosa.effects.trim(wav, top_db=args.trim_db)

    metrics, warnings = inspect_voice_quality(wav, sr)
    print(f"[voice] Quality metrics: {metrics}")
    for w in warnings:
        print(f"[voice] WARNING: {w}")

    peak = float(np.max(np.abs(wav))) if len(wav) > 0 else 0.0
    if peak > 1e-6:
        wav = wav * (0.95 / peak)

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

    print(f"[voice] Encoding with {args.codec_repo} on {device} ...")
    codec = NeuCodec.from_pretrained(args.codec_repo).eval().to(device)
    wav_tensor = torch.from_numpy(wav).float().unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        codes = codec.encode_code(audio_or_path=wav_tensor).squeeze(0).squeeze(0).cpu()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_name = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in args.name.strip())
    codes_file = out_dir / f"{safe_name}.pt"
    torch.save(codes, codes_file)

    registry_path = out_dir / "voices_vi.json"
    reg = load_voice_registry(registry_path)
    reg["voices"][safe_name] = {
        "codes_path": codes_file.name,
        "transcript": args.transcript.strip(),
        "normalized_transcript": normalize_vietnamese_text(args.transcript.strip()),
        "language": REGION_TO_LANG[args.region],
        "region": args.region,
        "gender": args.gender,
        "description": args.description.strip(),
        "duration_s": metrics["duration_s"],
        "n_tokens": int(codes.numel()),
    }
    save_voice_registry(registry_path, reg)
    print(f"[voice] Registered '{safe_name}' -> {codes_file} ({codes.numel()} tokens) & {registry_path}")


if __name__ == "__main__":
    main()
