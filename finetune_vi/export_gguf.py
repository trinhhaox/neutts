"""Convert a fine-tuned Vietnamese NeuTTS-Air Hugging Face checkpoint to GGUF (F16 / Q8_0 / Q4_K_M).

Produces GGUF models that run directly on CPU/Apple Silicon/Android via `llama-cpp-python`
and `neuphonic/neucodec-onnx-decoder-int8` inside `neutts.NeuTTS`.

Example:
    python finetune_vi/export_gguf.py \
        --model-dir outputs/neutts-vi-finetune/merged \
        --out-dir outputs/neutts-vi-gguf \
        --llama-cpp-dir ~/llama.cpp \
        --quants Q8_0 Q4_K_M
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


def _find_convert_script(llama_cpp_dir: Path) -> Path:
    for name in ("convert_hf_to_gguf.py", "convert-hf-to-gguf.py"):
        cand = llama_cpp_dir / name
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"convert_hf_to_gguf.py not found in {llama_cpp_dir}. "
        "Clone llama.cpp: git clone https://github.com/ggml-org/llama.cpp"
    )


def _find_quantize_bin(llama_cpp_dir: Path) -> Path | None:
    candidates = [
        llama_cpp_dir / "build" / "bin" / "llama-quantize",
        llama_cpp_dir / "build" / "bin" / "Release" / "llama-quantize.exe",
        llama_cpp_dir / "llama-quantize",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    which = shutil.which("llama-quantize")
    return Path(which) if which else None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export a fine-tuned NeuTTS-Air Vietnamese checkpoint to GGUF.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model-dir", type=str, required=True, help="HF checkpoint dir (merged or final)")
    parser.add_argument("--out-dir", type=str, required=True, help="Output directory for .gguf files")
    parser.add_argument("--name", type=str, default="neutts-air-vi", help="Base filename for GGUF outputs")
    parser.add_argument(
        "--llama-cpp-dir",
        type=str,
        required=True,
        help="Path to local llama.cpp checkout containing convert_hf_to_gguf.py",
    )
    parser.add_argument(
        "--outtype",
        type=str,
        default="f16",
        choices=["f16", "bf16", "f32", "q8_0"],
        help="Precision of initial converted GGUF",
    )
    parser.add_argument(
        "--quants",
        type=str,
        nargs="*",
        default=["Q8_0", "Q4_K_M"],
        help="Quantization types to run with llama-quantize (empty to skip quantization)",
    )
    parser.add_argument("--keep-f16", action="store_true", help="Keep intermediate F16 GGUF after quantizing")
    args = parser.parse_args()

    model_dir = Path(args.model_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    llama_dir = Path(args.llama_cpp_dir).resolve()

    if not (model_dir / "config.json").is_file():
        raise FileNotFoundError(f"Not a valid HF checkpoint (missing config.json): {model_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    convert_script = _find_convert_script(llama_dir)
    base_gguf = out_dir / f"{args.name}-{args.outtype}.gguf"

    cmd = [
        sys.executable,
        str(convert_script),
        str(model_dir),
        "--outfile",
        str(base_gguf),
        "--outtype",
        args.outtype,
    ]
    print(f"[export] Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    print(f"[export] Created base GGUF: {base_gguf}")

    if args.quants:
        quant_bin = _find_quantize_bin(llama_dir)
        if quant_bin is None:
            print(
                "[export] WARNING: `llama-quantize` binary not found. "
                "Build llama.cpp (`cmake -B build && cmake --build build --target llama-quantize -j`) "
                "or install via `brew install llama.cpp` to create Q8_0 / Q4_K_M files."
            )
            return

        for q in args.quants:
            q_file = out_dir / f"{args.name}-{q.lower()}.gguf"
            q_cmd = [str(quant_bin), str(base_gguf), str(q_file), q]
            print(f"[export] Quantizing {q}: {' '.join(q_cmd)}")
            subprocess.run(q_cmd, check=True)
            print(f"[export] Created quantized GGUF: {q_file}")

        if not args.keep_f16 and args.outtype in ("f16", "bf16", "f32") and base_gguf.is_file():
            base_gguf.unlink()
            print(f"[export] Removed intermediate {base_gguf.name} (pass --keep-f16 to preserve).")


if __name__ == "__main__":
    main()
