"""Optimized Vietnamese fine-tuning for NeuTTS-Air (Qwen2.5-0.5B + NeuCodec).

Key improvements over `examples/finetune.py`:
1. Warm-start support: initialize from `dinhthuan/neutts-air-vi` (Apache 2.0, fast
   adaptation for custom voices/domains) OR `neuphonic/neutts-air` (from scratch
   with large Vietnamese datasets such as `pnnbao-ump/VieNeu-TTS-140h`).
2. Both Full Fine-tuning and LoRA (`peft`) + automatic merge to standalone HF checkpoint.
3. EOS-safe budget filtering (inspired by VieNeu-TTS): samples exceeding `max_seq_len`
   are dropped instead of truncated so `<|SPEECH_GENERATION_END|>` is never lost.
4. Dynamic Padding Collator: pads per batch instead of fixed 2048 tokens (3-4x faster).
5. In-context Voice Cloning Pairing: optionally pairs two utterances from the same
   speaker (`ref_phones + target_phones -> ref_codes + target_codes`) and masks loss
   to target speech tokens only, preserving 3-5s zero-shot voice cloning quality.
6. Eval split + top-1 speech token accuracy metric (`speech_token_acc`) for early
   detection of phoneme/code misalignment or overfitting.
"""

from __future__ import annotations

import argparse
import os
import random
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

IGNORE_INDEX = -100


def load_parquet_rows(paths: Sequence[str]) -> List[Dict[str, Any]]:
    """Load one or more Parquet/JSONL dataset files produced by `prepare_dataset.py`."""
    import json
    import pyarrow.parquet as pq

    rows: List[Dict[str, Any]] = []
    for raw_path in paths:
        p = Path(raw_path)
        if not p.is_file():
            raise FileNotFoundError(f"Dataset file not found: {p}")
        if p.suffix == ".parquet":
            rows.extend(pq.read_table(str(p)).to_pylist())
        elif p.suffix == ".jsonl":
            with open(p, encoding="utf-8") as f:
                rows.extend(json.loads(line) for line in f if line.strip())
        else:
            raise ValueError(f"Unsupported dataset format: {p} (use .parquet or .jsonl)")
    return rows


def build_training_sequence(
    tokenizer,
    target_phones: str,
    target_codes: Sequence[int],
    ref_phones: Optional[str] = None,
    ref_codes: Optional[Sequence[int]] = None,
    input_format: str = "phonemes",
) -> Tuple[List[int], List[int]]:
    """Construct `(input_ids, labels)` matching `NeuTTS._apply_chat_template` exactly.

    Loss is computed ONLY on target speech tokens + `<|SPEECH_GENERATION_END|>`.
    When `ref_phones` and `ref_codes` are provided, they act as in-context voice
    cloning prompt and are masked with `IGNORE_INDEX`.
    """
    if ref_phones and ref_codes:
        full_text = f"{ref_phones.strip()} {target_phones.strip()}"
        ref_codes_str = "".join(f"<|speech_{int(c)}|>" for c in ref_codes)
    else:
        full_text = target_phones.strip()
        ref_codes_str = ""

    target_codes_str = "".join(f"<|speech_{int(c)}|>" for c in target_codes)

    if input_format == "BPE":
        prompt_prefix = (
            f"<|TEXT_PROMPT_START|>{full_text}<|TEXT_PROMPT_END|>"
            f"<|SPEECH_GENERATION_START|>{ref_codes_str}"
        )
    else:
        prompt_prefix = (
            f"user: Convert the text to speech:<|TEXT_PROMPT_START|>{full_text}"
            f"<|TEXT_PROMPT_END|>\nassistant:<|SPEECH_GENERATION_START|>{ref_codes_str}"
        )

    target_suffix = f"{target_codes_str}<|SPEECH_GENERATION_END|>"

    prompt_ids = tokenizer.encode(prompt_prefix, add_special_tokens=False)
    target_ids = tokenizer.encode(target_suffix, add_special_tokens=False)

    input_ids = prompt_ids + target_ids
    labels = [IGNORE_INDEX] * len(prompt_ids) + list(target_ids)
    return input_ids, labels


class VietnameseNeuTTSDataset(Dataset):
    """EOS-safe dataset with optional same-speaker in-context voice cloning pairing."""

    def __init__(
        self,
        rows: Sequence[Dict[str, Any]],
        tokenizer,
        max_seq_len: int = 2048,
        input_format: str = "phonemes",
        cloning_pair_prob: float = 0.5,
        seed: int = 1337,
    ):
        self.tokenizer = tokenizer
        self.max_seq_len = int(max_seq_len)
        self.input_format = input_format
        self.cloning_pair_prob = float(cloning_pair_prob)
        self.rng = random.Random(seed)

        self.rows: List[Dict[str, Any]] = []
        self.by_speaker: Dict[str, List[int]] = defaultdict(list)

        n_invalid = 0
        n_too_long = 0
        text_key = "phones" if input_format == "phonemes" else "normalized_text"

        for r in rows:
            txt = (r.get(text_key) or r.get("phones") or r.get("text") or "").strip()
            codes = r.get("codes")
            if not txt or not codes:
                n_invalid += 1
                continue

            # EOS-safe budget check: never truncate away <|SPEECH_GENERATION_END|>
            ids, _ = build_training_sequence(
                tokenizer=tokenizer,
                target_phones=txt,
                target_codes=codes,
                input_format=input_format,
            )
            if len(ids) > self.max_seq_len:
                n_too_long += 1
                continue

            idx = len(self.rows)
            speaker = str(r.get("speaker_id") or "default")
            self.rows.append(
                {
                    "text": txt,
                    "codes": [int(c) for c in codes],
                    "speaker_id": speaker,
                    "single_len": len(ids),
                }
            )
            self.by_speaker[speaker].append(idx)

        if n_invalid or n_too_long:
            print(
                f"[dataset] kept={len(self.rows)} | dropped invalid={n_invalid}, "
                f"exceeded max_seq_len({self.max_seq_len})={n_too_long}"
            )
        if not self.rows:
            raise ValueError("No valid training rows after EOS-safe filtering.")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, List[int]]:
        item = self.rows[idx]
        ref_phones = None
        ref_codes = None

        if self.cloning_pair_prob > 0 and self.rng.random() < self.cloning_pair_prob:
            peers = self.by_speaker.get(item["speaker_id"], [])
            if len(peers) >= 2:
                # Pick a different utterance from the same speaker as reference
                ref_idx = idx
                for _ in range(4):
                    cand = self.rng.choice(peers)
                    if cand != idx:
                        ref_idx = cand
                        break
                if ref_idx != idx:
                    ref_item = self.rows[ref_idx]
                    # Only pair if combined length fits safely under max_seq_len
                    if item["single_len"] + ref_item["single_len"] <= self.max_seq_len:
                        ref_phones = ref_item["text"]
                        ref_codes = ref_item["codes"]

        input_ids, labels = build_training_sequence(
            tokenizer=self.tokenizer,
            target_phones=item["text"],
            target_codes=item["codes"],
            ref_phones=ref_phones,
            ref_codes=ref_codes,
            input_format=self.input_format,
        )
        return {"input_ids": input_ids, "labels": labels}


@dataclass
class DynamicPaddingCollator:
    """Pads each batch only to the longest sequence in that batch (aligned to 8)."""

    pad_token_id: int
    pad_to_multiple_of: int = 8

    def __call__(self, features: List[Dict[str, List[int]]]) -> Dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        if self.pad_to_multiple_of > 1:
            rem = max_len % self.pad_to_multiple_of
            if rem != 0:
                max_len += self.pad_to_multiple_of - rem

        batch_input_ids: List[List[int]] = []
        batch_labels: List[List[int]] = []
        batch_attention: List[List[int]] = []

        for f in features:
            ids = f["input_ids"]
            lbl = f["labels"]
            pad_len = max_len - len(ids)
            batch_input_ids.append(ids + [self.pad_token_id] * pad_len)
            batch_labels.append(lbl + [IGNORE_INDEX] * pad_len)
            batch_attention.append([1] * len(ids) + [0] * pad_len)

        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention, dtype=torch.long),
        }


def compute_speech_metrics(eval_pred) -> Dict[str, float]:
    """Top-1 next-token accuracy on unmasked speech tokens (sanity check for alignment)."""
    logits, labels = eval_pred
    preds = np.argmax(logits[..., :-1, :], axis=-1)
    shift_labels = labels[..., 1:]
    mask = shift_labels != IGNORE_INDEX
    total = int(mask.sum())
    if total == 0:
        return {"speech_token_acc": 0.0}
    correct = int((preds[mask] == shift_labels[mask]).sum())
    return {"speech_token_acc": round(correct / total, 4)}


def _preprocess_logits_for_metrics(logits, labels):
    """Avoid storing full float32 vocab logits on GPU during evaluation."""
    if isinstance(logits, tuple):
        logits = logits[0]
    return logits.argmax(dim=-1)


def compute_speech_metrics_argmax(eval_pred) -> Dict[str, float]:
    preds, labels = eval_pred
    shift_preds = preds[..., :-1]
    shift_labels = labels[..., 1:]
    mask = shift_labels != IGNORE_INDEX
    total = int(mask.sum())
    if total == 0:
        return {"speech_token_acc": 0.0}
    correct = int((shift_preds[mask] == shift_labels[mask]).sum())
    return {"speech_token_acc": round(correct / total, 4)}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune NeuTTS-Air for Vietnamese (Full or LoRA, Dynamic Padding, Cloning Pairing).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", type=str, default=None, help="Optional YAML config file")
    parser.add_argument("--data", type=str, nargs="+", help="One or more .parquet/.jsonl dataset files")
    parser.add_argument(
        "--base-model",
        type=str,
        default=None,
        help="HF repo or local path (e.g. dinhthuan/neutts-air-vi or neuphonic/neutts-air)",
    )
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory for checkpoints")
    parser.add_argument("--mode", type=str, choices=["lora", "full"], default=None, help="Training mode")
    parser.add_argument("--lora-r", type=int, default=None)
    parser.add_argument("--lora-alpha", type=int, default=None)
    parser.add_argument("--lora-dropout", type=float, default=None)
    parser.add_argument("--merge-lora", action="store_true", help="Merge LoRA adapter into standalone model")
    parser.add_argument("--epochs", type=float, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--max-seq-len", type=int, default=None)
    parser.add_argument("--cloning-pair-prob", type=float, default=None)
    parser.add_argument("--eval-ratio", type=float, default=None)
    parser.add_argument("--input-format", type=str, choices=["phonemes", "BPE"], default=None)
    parser.add_argument("--grad-checkpoint", action="store_true", help="Enable gradient checkpointing")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    # Defaults merged with YAML config (if provided) and CLI overrides
    cfg: Dict[str, Any] = {
        "base_model": "dinhthuan/neutts-air-vi",
        "output_dir": "outputs/neutts-vi-finetune",
        "mode": "lora",
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "merge_lora": True,
        "epochs": 3.0,
        "max_steps": -1,
        "batch_size": 4,
        "grad_accum": 4,
        "lr": 1e-4,
        "warmup_ratio": 0.05,
        "max_seq_len": 2048,
        "cloning_pair_prob": 0.5,
        "eval_ratio": 0.05,
        "input_format": "phonemes",
        "grad_checkpoint": True,
        "num_workers": 4,
        "logging_steps": 25,
        "save_steps": 500,
        "eval_steps": 500,
        "seed": 1337,
        "data": [],
    }
    if args.config:
        from omegaconf import OmegaConf

        file_cfg = OmegaConf.to_container(OmegaConf.load(args.config), resolve=True)
        cfg.update({k: v for k, v in file_cfg.items() if v is not None})

    cli_overrides = {
        "data": args.data,
        "base_model": args.base_model,
        "output_dir": args.output_dir,
        "mode": args.mode,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "epochs": args.epochs,
        "max_steps": args.max_steps,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "lr": args.lr,
        "max_seq_len": args.max_seq_len,
        "cloning_pair_prob": args.cloning_pair_prob,
        "eval_ratio": args.eval_ratio,
        "input_format": args.input_format,
        "seed": args.seed,
    }
    for k, v in cli_overrides.items():
        if v is not None:
            cfg[k] = v
    if args.merge_lora:
        cfg["merge_lora"] = True
    if args.grad_checkpoint:
        cfg["grad_checkpoint"] = True

    if not cfg["data"]:
        raise ValueError("Provide dataset files via --data or config YAML `data: [...]`.")

    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

    print(f"[train] Base model: {cfg['base_model']} | Mode: {cfg['mode']}")
    tokenizer = AutoTokenizer.from_pretrained(cfg["base_model"])
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_cuda = torch.cuda.is_available()
    use_mps = (not use_cuda) and torch.backends.mps.is_available()
    use_bf16 = (use_cuda and torch.cuda.is_bf16_supported()) or use_mps
    use_fp16 = use_cuda and not use_bf16
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_fp16 else torch.float32)
    if use_mps:
        cfg["num_workers"] = 0
        print("[train] Apple Silicon MPS detected -> using bf16 + num_workers=0")

    model = AutoModelForCausalLM.from_pretrained(cfg["base_model"], torch_dtype=dtype)
    if cfg["grad_checkpoint"]:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    if cfg["mode"] == "lora":
        from peft import LoraConfig, TaskType, get_peft_model

        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=int(cfg["lora_r"]),
            lora_alpha=int(cfg["lora_alpha"]),
            lora_dropout=float(cfg["lora_dropout"]),
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            bias="none",
        )
        model = get_peft_model(model, lora_cfg)
        model.print_trainable_parameters()

    # Load & split dataset
    rows = load_parquet_rows(cfg["data"])
    rng = random.Random(int(cfg["seed"]))
    rng.shuffle(rows)

    eval_ratio = float(cfg["eval_ratio"])
    n_eval = int(len(rows) * eval_ratio) if eval_ratio > 0 and len(rows) >= 20 else 0
    eval_rows = rows[:n_eval]
    train_rows = rows[n_eval:]

    train_ds = VietnameseNeuTTSDataset(
        rows=train_rows,
        tokenizer=tokenizer,
        max_seq_len=int(cfg["max_seq_len"]),
        input_format=cfg["input_format"],
        cloning_pair_prob=float(cfg["cloning_pair_prob"]),
        seed=int(cfg["seed"]),
    )
    eval_ds = (
        VietnameseNeuTTSDataset(
            rows=eval_rows,
            tokenizer=tokenizer,
            max_seq_len=int(cfg["max_seq_len"]),
            input_format=cfg["input_format"],
            cloning_pair_prob=0.0,
            seed=int(cfg["seed"]) + 1,
        )
        if eval_rows
        else None
    )

    collator = DynamicPaddingCollator(pad_token_id=tokenizer.pad_token_id)
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(out_dir),
        do_train=True,
        do_eval=eval_ds is not None,
        eval_strategy="steps" if eval_ds is not None else "no",
        eval_steps=int(cfg["eval_steps"]) if eval_ds is not None else None,
        learning_rate=float(cfg["lr"]),
        lr_scheduler_type="cosine",
        warmup_ratio=float(cfg["warmup_ratio"]),
        num_train_epochs=float(cfg["epochs"]),
        max_steps=int(cfg["max_steps"]),
        per_device_train_batch_size=int(cfg["batch_size"]),
        per_device_eval_batch_size=int(cfg["batch_size"]),
        gradient_accumulation_steps=int(cfg["grad_accum"]),
        bf16=use_bf16,
        fp16=use_fp16,
        logging_steps=int(cfg["logging_steps"]),
        save_strategy="steps",
        save_steps=int(cfg["save_steps"]),
        save_total_limit=3,
        load_best_model_at_end=eval_ds is not None,
        metric_for_best_model="eval_loss" if eval_ds is not None else None,
        dataloader_num_workers=int(cfg["num_workers"]),
        remove_unused_columns=False,
        seed=int(cfg["seed"]),
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        processing_class=tokenizer,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=collator,
        compute_metrics=compute_speech_metrics_argmax if eval_ds is not None else None,
        preprocess_logits_for_metrics=_preprocess_logits_for_metrics if eval_ds is not None else None,
    )

    trainer.train()

    if cfg["mode"] == "lora":
        adapter_dir = out_dir / "adapter"
        model.save_pretrained(str(adapter_dir))
        tokenizer.save_pretrained(str(adapter_dir))
        print(f"[train] Saved LoRA adapter to {adapter_dir}")

        if cfg["merge_lora"]:
            merged_dir = out_dir / "merged"
            print(f"[train] Merging LoRA adapter into standalone checkpoint: {merged_dir} ...")
            merged = model.merge_and_unload()
            merged.config.use_cache = True
            merged.save_pretrained(str(merged_dir), safe_serialization=True)
            tokenizer.save_pretrained(str(merged_dir))
            print(f"[train] Merged model saved to {merged_dir}")
    else:
        final_dir = out_dir / "final"
        model.config.use_cache = True
        trainer.save_model(str(final_dir))
        tokenizer.save_pretrained(str(final_dir))
        print(f"[train] Saved full fine-tuned model to {final_dir}")


if __name__ == "__main__":
    main()
