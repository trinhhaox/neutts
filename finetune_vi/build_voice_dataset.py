"""Turn a single long voice recording (10–30 min .m4a/.mp3/.wav) into a clean
single-speaker dataset ready for `colab_train_vi.ipynb` (`DATA_SOURCE = "local_drive"`).

Pipeline:
1. Convert audio to 24 kHz mono, apply gentle 80 Hz high-pass filter, peak-normalize.
2. Automatically segment on natural pauses into 3.5–13.0s clips.
3. Auto-transcribe each clip in Vietnamese using `faster-whisper` (default: `medium`)
   to generate `metadata.csv` (`file_name|text`) + `raw_audio/*.wav`.

Example:
    pip install faster-whisper
    python finetune_vi/build_voice_dataset.py \
        --audio ~/Downloads/giong_doc_15phut.m4a \
        --out-dir data/my_voice \
        --whisper-model medium
"""

from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path
from typing import List, Tuple

import numpy as np


def split_on_silence(
    wav: np.ndarray,
    sr: int,
    min_sec: float = 3.5,
    max_sec: float = 13.0,
    top_db: float = 28.0,
    pad_sec: float = 0.12,
) -> List[Tuple[int, int]]:
    """Split waveform into speech chunks between `min_sec` and `max_sec` using librosa VAD."""
    import librosa

    intervals = librosa.effects.split(wav, top_db=top_db, frame_length=2048, hop_length=512)
    if len(intervals) == 0:
        return []

    pad = int(pad_sec * sr)
    min_samples = int(min_sec * sr)
    max_samples = int(max_sec * sr)

    merged: List[Tuple[int, int]] = []
    cur_start, cur_end = int(intervals[0][0]), int(intervals[0][1])

    for s, e in intervals[1:]:
        s, e = int(s), int(e)
        # Merge adjacent speech segments if combined length stays under max_samples
        if (e - cur_start) <= max_samples and (cur_end - cur_start) < min_samples * 1.4:
            cur_end = e
        elif (e - cur_start) <= max_samples and (s - cur_end) < int(0.6 * sr):
            cur_end = e
        else:
            if (cur_end - cur_start) >= min_samples:
                merged.append((max(0, cur_start - pad), min(len(wav), cur_end + pad)))
            cur_start, cur_end = s, e

    if (cur_end - cur_start) >= min_samples:
        merged.append((max(0, cur_start - pad), min(len(wav), cur_end + pad)))

    # Filter out chunks still exceeding max_samples
    final: List[Tuple[int, int]] = []
    for s, e in merged:
        if (e - s) <= max_samples + 2 * pad:
            final.append((s, e))
    return final


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Auto-segment and transcribe a long Vietnamese recording into a LoRA training dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--audio", type=str, required=True, help="Input long audio (.m4a, .mp3, .wav, .flac)")
    parser.add_argument("--out-dir", type=str, default="data/my_voice", help="Output dataset directory")
    parser.add_argument("--min-sec", type=float, default=3.5, help="Minimum clip length (seconds)")
    parser.add_argument("--max-sec", type=float, default=13.0, help="Maximum clip length (seconds)")
    parser.add_argument("--top-db", type=float, default=28.0, help="Silence detection threshold in dB")
    parser.add_argument("--whisper-model", type=str, default="medium", help="faster-whisper model (small, medium, large-v3)")
    parser.add_argument("--no-transcribe", action="store_true", help="Only cut audio clips without Whisper transcription")
    args = parser.parse_args()

    import soundfile as sf

    src = Path(args.audio).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Audio file not found: {src}")

    out_dir = Path(args.out_dir).resolve()
    raw_dir = out_dir / "raw_audio"
    raw_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as td:
        clean_wav = Path(td) / "clean_24k.wav"
        print(f"[dataset] Converting & filtering {src.name} -> 24 kHz mono ...")
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(src),
                "-af",
                "highpass=f=80",
                "-ac",
                "1",
                "-ar",
                "24000",
                str(clean_wav),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        wav, sr = sf.read(str(clean_wav), dtype="float32", always_2d=False)

    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    wav = wav - float(np.mean(wav))  # remove DC offset
    peak = float(np.max(np.abs(wav))) if len(wav) > 0 else 0.0
    if peak > 1e-6:
        wav = wav * (0.90 / peak)

    spans = split_on_silence(wav, sr, min_sec=args.min_sec, max_sec=args.max_sec, top_db=args.top_db)
    print(f"[dataset] Found {len(spans)} clean segments ({args.min_sec}–{args.max_sec}s).")
    if not spans:
        raise RuntimeError("No valid speech segments found. Try adjusting --top-db (e.g. 22 or 32).")

    whisper_model = None
    if not args.no_transcribe:
        try:
            from faster_whisper import WhisperModel

            print(f"[dataset] Loading faster-whisper ({args.whisper_model}) for Vietnamese transcription ...")
            whisper_model = WhisperModel(args.whisper_model, device="cpu", compute_type="int8")
        except ImportError:
            print(
                "[dataset] WARNING: `faster-whisper` not installed. "
                "Install with `pip install faster-whisper` to auto-generate metadata.csv. "
                "Exporting clips only."
            )

    rows: List[str] = ["file_name|text"]
    total_s = 0.0
    for idx, (s, e) in enumerate(spans, 1):
        clip = wav[s:e].copy()
        # Normalize each clip gently and apply 10ms edge fades
        c_peak = float(np.max(np.abs(clip)))
        if c_peak > 1e-6:
            clip = clip * (0.90 / c_peak)
        fade = min(int(0.01 * sr), len(clip) // 4)
        if fade > 0:
            clip[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
            clip[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)

        fname = f"clip_{idx:04d}.wav"
        clip_path = raw_dir / fname
        sf.write(str(clip_path), clip, sr, subtype="PCM_16")
        dur = len(clip) / float(sr)
        total_s += dur

        text = ""
        if whisper_model is not None:
            import librosa

            clip_16k = librosa.resample(clip, orig_sr=sr, target_sr=16000).astype(np.float32)
            segs, _ = whisper_model.transcribe(clip_16k, language="vi", vad_filter=False)
            text = " ".join(seg.text.strip() for seg in segs).strip()
            if text and text[-1] not in ".?!":
                text += "."

        rows.append(f"{fname}|{text}")
        if idx % 10 == 0 or idx == len(spans):
            print(f"[dataset] Saved {idx}/{len(spans)} clips ({total_s/60:.1f} min) | last: {text[:60]}")

    meta_path = out_dir / "metadata.csv"
    meta_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(
        f"[dataset] Done! {len(spans)} clips ({total_s/60:.1f} min) written to {out_dir}.\n"
        f"Next step: review {meta_path}, upload `{out_dir.name}/` to Google Drive "
        f"`MyDrive/neutts_data/{out_dir.name}/`, and run `colab_train_vi.ipynb` with DATA_SOURCE='local_drive'."
    )


if __name__ == "__main__":
    main()
