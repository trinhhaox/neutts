"""Prepare Vietnamese TTS datasets into compact Parquet files encoded with NeuCodec.

Supports:
1. Hugging Face datasets such as `pnnbao-ump/VieNeu-TTS-140h` (auto-detects audio/text/speaker/phones).
2. Local folders following VieNeu-TTS / LJSpeech layout:
       dataset_dir/
         metadata.csv    # file_name|text  OR  file_name|text|speaker_id
         raw_audio/      # .wav / .flac / .mp3 at any sample rate

Output Parquet columns:
    id, text, normalized_text, phones, codes (list[int]), speaker_id, duration_s

Example usage:
    # From Hugging Face dataset (requires HF login + accepted terms for gated datasets)
    python finetune_vi/prepare_dataset.py \
        --hf-dataset pnnbao-ump/VieNeu-TTS-140h \
        --split train \
        --out data/vieneu_140h.parquet

    # From local single-speaker or multi-speaker folder
    python finetune_vi/prepare_dataset.py \
        --local-dir data/my_voice \
        --out data/my_voice.parquet
"""

from __future__ import annotations

import argparse
import io
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neutts.vi_normalizer import normalize_vietnamese_text


def _select_device(requested: str) -> str:
    import torch

    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _preprocess_audio(
    wav: np.ndarray,
    sr: int,
    target_sr: int = 16000,
    trim_db: float = 30.0,
    target_peak: float = 0.95,
) -> Tuple[np.ndarray, float]:
    """Convert to mono 16kHz float32, trim leading/trailing silence, and peak-normalize."""
    import librosa

    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=-1 if wav.shape[-1] <= 8 else 0)
    if sr != target_sr:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=target_sr)
    if trim_db > 0 and len(wav) > 0:
        wav, _ = librosa.effects.trim(wav, top_db=trim_db)
    peak = float(np.max(np.abs(wav))) if len(wav) > 0 else 0.0
    if peak > 1e-6:
        wav = wav * (target_peak / peak)
    duration_s = len(wav) / float(target_sr)
    return wav, duration_s


def _iter_local_samples(
    local_dir: Path,
    metadata_path: Optional[Path],
    audio_dir: Optional[Path],
    default_speaker: str,
) -> Iterator[Dict[str, Any]]:
    import soundfile as sf

    meta = metadata_path or (local_dir / "metadata.csv")
    aud = audio_dir or (local_dir / "raw_audio")
    if not meta.is_file():
        raise FileNotFoundError(f"metadata.csv not found: {meta}")

    with open(meta, encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, 1):
            line = raw_line.strip()
            if not line:
                continue
            if line_no == 1 and line.lower().startswith(("file_name|", "audio|", "path|")):
                continue
            parts = line.split("|")
            if len(parts) < 2:
                continue
            fname = parts[0].strip()
            text = parts[1].strip()
            speaker_id = parts[2].strip() if len(parts) >= 3 and parts[2].strip() else default_speaker

            audio_path = Path(fname) if Path(fname).is_absolute() else (aud / fname)
            if not audio_path.is_file():
                # Also try directly inside local_dir
                alt = local_dir / fname
                if alt.is_file():
                    audio_path = alt
                else:
                    print(f"[skip] line {line_no}: missing audio file {audio_path}")
                    continue

            wav, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
            yield {
                "id": audio_path.stem,
                "wav": wav,
                "sr": sr,
                "text": text,
                "phones": None,
                "speaker_id": speaker_id,
            }


def _iter_hf_samples(
    dataset_name: str,
    split: str,
    subset: Optional[str],
    max_samples: Optional[int],
    streaming: bool,
    reuse_phones: bool,
) -> Iterator[Dict[str, Any]]:
    from datasets import load_dataset
    import soundfile as sf

    ds = load_dataset(dataset_name, subset, split=split, streaming=streaming)
    count = 0
    for idx, row in enumerate(ds):
        if max_samples is not None and count >= max_samples:
            break

        text = row.get("text") or row.get("transcript") or row.get("sentence") or ""
        if not text:
            continue

        audio = row.get("audio")
        if audio is None:
            continue

        wav = None
        sr = None
        if isinstance(audio, dict):
            if "array" in audio and audio["array"] is not None:
                wav = np.asarray(audio["array"], dtype=np.float32)
                sr = int(audio["sampling_rate"])
            elif audio.get("bytes"):
                wav, sr = sf.read(io.BytesIO(audio["bytes"]), dtype="float32", always_2d=False)
            elif audio.get("path") and Path(audio["path"]).is_file():
                wav, sr = sf.read(audio["path"], dtype="float32", always_2d=False)
        if wav is None or sr is None:
            continue

        speaker = (
            row.get("speaker_id")
            or row.get("speaker")
            or row.get("voice")
            or row.get("client_id")
            or "default"
        )
        existing_phones = None
        if reuse_phones:
            existing_phones = row.get("phonemized_text") or row.get("phones") or row.get("phonemes")

        yield {
            "id": str(row.get("_id") or row.get("id") or row.get("file_name") or f"hf_{idx:07d}"),
            "wav": wav,
            "sr": int(sr),
            "text": str(text),
            "phones": str(existing_phones) if existing_phones else None,
            "speaker_id": str(speaker),
        }
        count += 1


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Encode Vietnamese TTS audio/text datasets with NeuCodec into Parquet.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--hf-dataset", type=str, help="HF dataset repo, e.g. pnnbao-ump/VieNeu-TTS-140h")
    src.add_argument("--local-dir", type=str, help="Local dataset dir containing metadata.csv & raw_audio/")

    parser.add_argument("--subset", type=str, default=None, help="Optional HF dataset config/subset")
    parser.add_argument("--split", type=str, default="train", help="HF dataset split")
    parser.add_argument("--streaming", action="store_true", help="Stream HF dataset without downloading all shards")
    parser.add_argument("--max-samples", type=int, default=None, help="Cap number of samples (useful for quick tests)")
    parser.add_argument("--metadata", type=str, default=None, help="Override path to metadata.csv")
    parser.add_argument("--audio-dir", type=str, default=None, help="Override path to raw_audio/")
    parser.add_argument("--default-speaker", type=str, default="speaker_0", help="Fallback speaker_id")

    parser.add_argument("--out", type=str, required=True, help="Output .parquet file path")
    parser.add_argument("--codec-repo", type=str, default="neuphonic/neucodec", help="NeuCodec model repo")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--lang", type=str, default="vi", help="espeak-ng language (vi, vi-vn-x-central, vi-vn-x-south)")
    parser.add_argument("--prefer-vinorm", action="store_true", help="Use vinorm.TTSnorm if installed")
    parser.add_argument("--reuse-phones", action="store_true", help="Reuse precomputed phones column if present")
    parser.add_argument("--min-sec", type=float, default=1.5, help="Skip clips shorter than this")
    parser.add_argument("--max-sec", type=float, default=15.0, help="Skip clips longer than this")
    parser.add_argument("--trim-db", type=float, default=30.0, help="Silence trim threshold in dB (0 to disable)")
    args = parser.parse_args()

    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch
    from neucodec import NeuCodec
    from neutts.phonemizers import VietnamesePhonemizer

    device = _select_device(args.device)
    print(f"[prepare] Loading NeuCodec ({args.codec_repo}) on {device} ...", flush=True)
    codec = NeuCodec.from_pretrained(args.codec_repo).eval().to(device)
    phonemizer = VietnamesePhonemizer(language_code=args.lang, prefer_vinorm=args.prefer_vinorm)

    if args.hf_dataset:
        print(
            f"[prepare] Opening HF dataset '{args.hf_dataset}' (split={args.split}, streaming={args.streaming}, max_samples={args.max_samples}) ...",
            flush=True,
        )
        sample_iter = _iter_hf_samples(
            dataset_name=args.hf_dataset,
            split=args.split,
            subset=args.subset,
            max_samples=args.max_samples,
            streaming=args.streaming,
            reuse_phones=args.reuse_phones,
        )
    else:
        sample_iter = _iter_local_samples(
            local_dir=Path(args.local_dir),
            metadata_path=Path(args.metadata) if args.metadata else None,
            audio_dir=Path(args.audio_dir) if args.audio_dir else None,
            default_speaker=args.default_speaker,
        )

    records: List[Dict[str, Any]] = []
    skipped = 0
    total_sec = 0.0
    t0 = time.perf_counter()

    for idx, item in enumerate(sample_iter, 1):
        wav, dur = _preprocess_audio(item["wav"], item["sr"], trim_db=args.trim_db)
        if not (args.min_sec <= dur <= args.max_sec):
            skipped += 1
            continue

        norm_text = normalize_vietnamese_text(item["text"], prefer_vinorm=args.prefer_vinorm)
        if not norm_text:
            skipped += 1
            continue

        phones = item["phones"] or phonemizer.phonemize(norm_text)
        if not phones or not phones.strip():
            skipped += 1
            continue

        wav_tensor = torch.from_numpy(wav).float().unsqueeze(0).unsqueeze(0).to(device)
        with torch.no_grad():
            codes = codec.encode_code(audio_or_path=wav_tensor).squeeze(0).squeeze(0).cpu().tolist()

        if not codes:
            skipped += 1
            continue

        records.append(
            {
                "id": item["id"],
                "text": item["text"],
                "normalized_text": norm_text,
                "phones": phones,
                "codes": [int(c) for c in codes],
                "speaker_id": item["speaker_id"],
                "duration_s": round(dur, 3),
            }
        )
        total_sec += dur

        if idx == 1 or idx % 25 == 0:
            elapsed = time.perf_counter() - t0
            print(
                f"[prepare] processed={idx} kept={len(records)} skipped={skipped} "
                f"audio={total_sec/60:.1f}m ({elapsed:.1f}s)",
                flush=True,
            )

    if not records:
        raise RuntimeError("No valid samples were encoded. Check input paths, duration bounds, and text.")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(records)
    pq.write_table(table, str(out_path), compression="zstd")

    elapsed = time.perf_counter() - t0
    speakers = len({r["speaker_id"] for r in records})
    print(
        f"[prepare] Done! Saved {len(records)} samples ({total_sec/3600:.2f} hours, {speakers} speakers) "
        f"to {out_path} in {elapsed:.1f}s (skipped {skipped})."
    )


if __name__ == "__main__":
    main()
