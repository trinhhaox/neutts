"""Benchmark & evaluate Vietnamese NeuTTS checkpoints (RTF, audio sanity, optional Whisper WER).

Runs a curated suite of Vietnamese test sentences covering:
- Six-tone minimal pairs & natural prosody
- Numbers, dates, times, currency, percentages, and measurement units
- Common Vietnamese abbreviations & long multi-clause sentences

Example:
    python finetune_vi/eval_vi.py \
        --backbone outputs/my-voice-vi/merged \
        --ref-audio ref.wav \
        --ref-text "Xin chào, đây là giọng mẫu." \
        --out-dir eval_results/run1 \
        --whisper-model small
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neutts.vi_normalizer import normalize_vietnamese_text

DEFAULT_VI_BENCHMARK_SENTENCES = [
    ("tones_basic", "Xin chào, hôm nay trời nắng đẹp và không khí rất dễ chịu."),
    ("tones_hard", "Mỗi buổi sáng, bác sĩ Bảo đều mang bát phở nóng ra bàn ăn cùng cả nhà."),
    ("numbers_date", "Hôm nay ngày 23/12/2026, cuộc họp bắt đầu lúc 14:30 tại phòng 305."),
    ("currency_pct", "Tổng hóa đơn là 150.000đ, đã giảm 20% so với mức giá niêm yết ban đầu."),
    ("units_abbr", "Tốc độ di chuyển trung bình tại TP.HCM đạt 35 km/h với nhiệt độ 28°C."),
    (
        "long_prosody",
        "Công nghệ tổng hợp giọng nói trên thiết bị cá nhân giúp bảo vệ quyền riêng tư, "
        "giảm độ trễ phản hồi xuống chỉ còn vài chục mili giây và hoạt động ổn định ngay cả khi không có mạng.",
    ),
]


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Standard Levenshtein Word Error Rate (case-insensitive, punctuation-stripped)."""
    import re

    def _tok(s: str) -> List[str]:
        s = re.sub(r"[^\w\sÀ-ỹ]", " ", s.lower())
        return [w for w in s.split() if w]

    ref = _tok(reference)
    hyp = _tok(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0

    dp = [[0] * (len(hyp) + 1) for _ in range(len(ref) + 1)]
    for i in range(len(ref) + 1):
        dp[i][0] = i
    for j in range(len(hyp) + 1):
        dp[0][j] = j
    for i in range(1, len(ref) + 1):
        for j in range(1, len(hyp) + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[len(ref)][len(hyp)] / float(len(ref))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate Vietnamese NeuTTS model speed (RTF) and intelligibility (optional Whisper WER).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--backbone", type=str, default="dinhthuan/neutts-air-vi")
    parser.add_argument("--codec", type=str, default="neuphonic/neucodec")
    parser.add_argument("--backbone-device", type=str, default="auto")
    parser.add_argument("--codec-device", type=str, default="auto")
    parser.add_argument("--lang", type=str, default="vi")
    ref = parser.add_mutually_exclusive_group(required=True)
    ref.add_argument("--ref-audio", type=str)
    ref.add_argument("--ref-codes", type=str)
    parser.add_argument("--ref-text", type=str, required=True)
    parser.add_argument("--out-dir", type=str, default="eval_results")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--whisper-model",
        type=str,
        default=None,
        help="Optional faster-whisper model name (e.g. small, medium) to compute Vietnamese WER",
    )
    args = parser.parse_args()

    import soundfile as sf
    import torch
    from neutts import NeuTTS

    def _auto(dev: str) -> str:
        if dev != "auto":
            return dev
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    is_gguf = args.backbone.endswith(".gguf") or "gguf" in args.backbone.lower()
    is_onnx = "onnx" in args.codec.lower()
    bb_dev = "cpu" if is_gguf and args.backbone_device == "auto" else _auto(args.backbone_device)
    cc_dev = "cpu" if is_onnx else _auto(args.codec_device)

    tts = NeuTTS(
        backbone_repo=args.backbone,
        backbone_device=bb_dev,
        codec_repo=args.codec,
        codec_device=cc_dev,
        language=args.lang,
        seed=args.seed,
    )

    if args.ref_codes:
        p = Path(args.ref_codes)
        ref_codes = np.load(p) if p.suffix == ".npy" else torch.load(p, map_location="cpu")
    else:
        ref_codes = tts.encode_reference(args.ref_audio)

    whisper_asr = None
    if args.whisper_model:
        from faster_whisper import WhisperModel

        whisper_asr = WhisperModel(args.whisper_model, device="cpu", compute_type="int8")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results: List[Dict[str, Any]] = []
    for tag, sentence in DEFAULT_VI_BENCHMARK_SENTENCES:
        t0 = time.perf_counter()
        wav = tts.infer_long(sentence, ref_codes=ref_codes, ref_text=args.ref_text)
        gen_s = time.perf_counter() - t0
        dur_s = len(wav) / float(tts.sample_rate)
        rtf = gen_s / max(dur_s, 1e-6)
        silence_ratio = float(np.mean(np.abs(wav) < 0.005)) if len(wav) > 0 else 1.0

        wav_path = out_dir / f"{tag}.wav"
        sf.write(str(wav_path), wav, tts.sample_rate)

        row: Dict[str, Any] = {
            "id": tag,
            "text": sentence,
            "normalized_text": normalize_vietnamese_text(sentence),
            "audio_sec": round(dur_s, 3),
            "gen_sec": round(gen_s, 3),
            "rtf": round(rtf, 3),
            "silence_ratio": round(silence_ratio, 3),
            "wav_path": str(wav_path),
        }

        if whisper_asr is not None:
            segs, _ = whisper_asr.transcribe(str(wav_path), language="vi")
            hyp = " ".join(s.text.strip() for s in segs).strip()
            row["asr_transcript"] = hyp
            row["wer"] = round(word_error_rate(row["normalized_text"], hyp), 4)

        results.append(row)
        wer_str = f" | WER={row['wer']:.2%}" if "wer" in row else ""
        print(f"[eval] {tag:14s} | dur={dur_s:5.2f}s | gen={gen_s:5.2f}s | RTF={rtf:.3f}{wer_str}")

    summary: Dict[str, Any] = {
        "backbone": args.backbone,
        "codec": args.codec,
        "median_rtf": round(float(np.median([r["rtf"] for r in results])), 3),
        "mean_rtf": round(float(np.mean([r["rtf"] for r in results])), 3),
        "items": results,
    }
    if any("wer" in r for r in results):
        summary["mean_wer"] = round(float(np.mean([r["wer"] for r in results if "wer" in r])), 4)

    report_path = out_dir / "eval_report.json"
    report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[eval] Summary saved to {report_path} | median_rtf={summary['median_rtf']}")


if __name__ == "__main__":
    main()
