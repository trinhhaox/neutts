"""Vietnamese TTS inference CLI supporting PyTorch, local fine-tuned checkpoints,
and on-device GGUF + ONNX CPU execution with voice cloning & long-text stitching.

Examples:
    # 1. Run directly with dinhthuan/neutts-air-vi (PyTorch)
    python finetune_vi/infer_vi.py \
        --backbone dinhthuan/neutts-air-vi \
        --ref-audio ref.wav \
        --ref-text "Xin chào, đây là giọng mẫu tiếng Việt." \
        --text "Hôm nay ngày 23/12/2026, giá vé là 150.000đ, giảm 20% so với tuần trước." \
        --out output.wav

    # 2. Run on-device CPU with exported GGUF + ONNX int8 decoder
    python finetune_vi/infer_vi.py \
        --backbone outputs/neutts-vi-gguf/neutts-air-vi-q4_k_m.gguf \
        --codec neuphonic/neucodec-onnx-decoder-int8 \
        --backbone-device cpu --codec-device cpu \
        --ref-codes ref_codes.pt \
        --ref-text "Xin chào, đây là giọng mẫu tiếng Việt." \
        --text "Văn bản dài nhiều câu sẽ tự động được tách và nối cross-fade mượt mà." \
        --out output_cpu.wav
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neutts import NeuTTS


def _auto_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Synthesize Vietnamese speech with NeuTTS-Air (PyTorch or GGUF+ONNX).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--backbone",
        type=str,
        default="dinhthuan/neutts-air-vi",
        help="HF repo, local checkpoint dir, or .gguf file path",
    )
    parser.add_argument(
        "--codec",
        type=str,
        default="neuphonic/neucodec",
        help="Codec repo: neuphonic/neucodec, neuphonic/distill-neucodec, or neuphonic/neucodec-onnx-decoder-int8",
    )
    parser.add_argument("--backbone-device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--codec-device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--lang", type=str, default="vi", help="vi, vi-vn-x-central, or vi-vn-x-south")

    ref_group = parser.add_mutually_exclusive_group(required=True)
    ref_group.add_argument("--ref-audio", type=str, help="Path to 3-8s clean reference .wav for voice cloning")
    ref_group.add_argument("--ref-codes", type=str, help="Path to pre-encoded reference .pt/.npy codes (required for ONNX codec)")

    parser.add_argument("--ref-text", type=str, required=True, help="Exact transcript of the reference audio")
    parser.add_argument("--text", type=str, required=True, help="Vietnamese text to synthesize")
    parser.add_argument("--out", type=str, default="output_vi.wav", help="Output .wav path")
    parser.add_argument("--save-ref-codes", type=str, default=None, help="Optionally cache encoded ref_codes to .pt")
    parser.add_argument("--max-chars", type=int, default=220, help="Max characters per chunk for long-text synthesis")
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    is_gguf = args.backbone.endswith(".gguf") or "gguf" in args.backbone.lower()
    is_onnx = "onnx" in args.codec.lower()
    bb_dev = "cpu" if is_gguf and args.backbone_device == "auto" else _auto_device(args.backbone_device)
    cc_dev = "cpu" if is_onnx else _auto_device(args.codec_device)

    t0 = time.perf_counter()
    tts = NeuTTS(
        backbone_repo=args.backbone,
        backbone_device=bb_dev,
        codec_repo=args.codec,
        codec_device=cc_dev,
        language=args.lang,
        seed=args.seed,
    )
    print(f"[infer] Model loaded in {time.perf_counter() - t0:.2f}s (backbone={bb_dev}, codec={cc_dev})")

    if args.ref_codes:
        p = Path(args.ref_codes)
        ref_codes = np.load(p) if p.suffix == ".npy" else torch.load(p, map_location="cpu")
    else:
        ref_codes = tts.encode_reference(args.ref_audio)
        if args.save_ref_codes:
            torch.save(ref_codes.cpu(), args.save_ref_codes)
            print(f"[infer] Saved ref_codes to {args.save_ref_codes}")

    t1 = time.perf_counter()
    wav = tts.infer_long(
        text=args.text,
        ref_codes=ref_codes,
        ref_text=args.ref_text,
        temperature=args.temperature,
        top_k=args.top_k,
        max_chars=args.max_chars,
    )
    gen_time = time.perf_counter() - t1
    audio_dur = len(wav) / float(tts.sample_rate)
    rtf = gen_time / max(audio_dur, 1e-6)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), wav, tts.sample_rate)
    print(
        f"[infer] Saved {out_path} | duration={audio_dur:.2f}s | "
        f"gen_time={gen_time:.2f}s | RTF={rtf:.3f}"
    )


if __name__ == "__main__":
    main()
