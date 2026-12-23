"""Unit tests for Vietnamese normalization, phonemizer registry, and fine-tuning pipeline."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neutts.vi_normalizer import (
    decimal_to_vietnamese,
    int_to_vietnamese,
    normalize_vietnamese_text,
    split_vietnamese_sentences,
)


class _DummyTokenizer:
    """Minimal deterministic tokenizer for testing sequence building without HF downloads."""

    pad_token_id = 0

    def __init__(self):
        self._vocab = {"<pad>": 0}

    def _id(self, tok: str) -> int:
        if tok not in self._vocab:
            self._vocab[tok] = len(self._vocab)
        return self._vocab[tok]

    def encode(self, text: str, add_special_tokens: bool = False):
        import re

        tokens = re.findall(r"<\|[^|]+\|>|\S+", text)
        return [self._id(t) for t in tokens]


class TestVietnameseNormalizer(unittest.TestCase):
    def test_integers(self):
        self.assertEqual(int_to_vietnamese(0), "không")
        self.assertEqual(int_to_vietnamese(15), "mười lăm")
        self.assertEqual(int_to_vietnamese(21), "hai mươi mốt")
        self.assertEqual(int_to_vietnamese(105), "một trăm linh năm")
        self.assertEqual(int_to_vietnamese(2026), "hai nghìn không trăm hai mươi sáu")
        self.assertEqual(int_to_vietnamese(1_000_000), "một triệu")

    def test_decimals_and_thousands(self):
        self.assertEqual(decimal_to_vietnamese("150.000"), "một trăm năm mươi nghìn")
        self.assertEqual(decimal_to_vietnamese("3,5"), "ba phẩy năm")
        self.assertEqual(decimal_to_vietnamese("2.05"), "hai phẩy không năm")

    def test_full_sentence_normalization(self):
        raw = "Ngày 23/12/2026 lúc 14:30 tại TP.HCM, giá vé 150.000đ giảm 20%, nhiệt độ 28°C."
        norm = normalize_vietnamese_text(raw)
        self.assertIn("ngày hai mươi ba tháng mười hai năm hai nghìn không trăm hai mươi sáu", norm)
        self.assertIn("mười bốn giờ ba mươi phút", norm)
        self.assertIn("thành phố Hồ Chí Minh", norm)
        self.assertIn("một trăm năm mươi nghìn đồng", norm)
        self.assertIn("hai mươi phần trăm", norm)
        self.assertIn("hai mươi tám độ xê", norm)
        self.assertNotRegex(norm, r"\d")

    def test_sentence_splitting(self):
        long_text = (
            "Đây là câu thứ nhất rất ngắn. "
            "Đây là câu thứ hai có nội dung dài hơn một chút để kiểm tra bộ chia đoạn, "
            "với nhiều mệnh đề nối nhau bằng dấu phẩy, đảm bảo không bị cắt ngang giữa từ. "
            "Và đây là câu thứ ba kết thúc đoạn văn."
        )
        chunks = split_vietnamese_sentences(long_text, max_chars=90)
        self.assertGreater(len(chunks), 2)
        for ch in chunks:
            self.assertLessEqual(len(ch), 90)


class TestFineTunePipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Load train_vi module directly by path
        spec = importlib.util.spec_from_file_location("train_vi", ROOT / "finetune_vi" / "train_vi.py")
        cls.train_vi = importlib.util.module_from_spec(spec)
        sys.modules["train_vi"] = cls.train_vi
        spec.loader.exec_module(cls.train_vi)

    def test_eos_safe_and_cloning_pairing(self):
        tok = _DummyTokenizer()
        rows = [
            {"phones": "sin tɕaːw", "codes": [1, 2, 3, 4], "speaker_id": "spk_a"},
            {"phones": "hoːm naj", "codes": [5, 6, 7, 8], "speaker_id": "spk_a"},
            # Overly long sample that must be dropped instead of losing EOS
            {"phones": "qua dai", "codes": list(range(300)), "speaker_id": "spk_a"},
        ]
        ds = self.train_vi.VietnameseNeuTTSDataset(
            rows=rows,
            tokenizer=tok,
            max_seq_len=64,
            input_format="phonemes",
            cloning_pair_prob=1.0,
            seed=42,
        )
        # Long row dropped, 2 valid rows kept
        self.assertEqual(len(ds), 2)

        sample = ds[0]
        eos_id = tok._id("<|SPEECH_GENERATION_END|>")
        self.assertEqual(sample["input_ids"][-1], eos_id)
        self.assertEqual(sample["labels"][-1], eos_id)

        # Prompt tokens + ref codes must be masked with IGNORE_INDEX (-100),
        # only target codes (4 tokens) + EOS (1 token) = 5 unmasked labels
        unmasked = [x for x in sample["labels"] if x != self.train_vi.IGNORE_INDEX]
        self.assertEqual(len(unmasked), 5)

    def test_dynamic_padding_collator(self):
        collator = self.train_vi.DynamicPaddingCollator(pad_token_id=0, pad_to_multiple_of=8)
        batch = collator(
            [
                {"input_ids": [1, 2, 3], "labels": [-100, 2, 3]},
                {"input_ids": [1, 2, 3, 4, 5, 6, 7, 8, 9], "labels": [-100, -100, 3, 4, 5, 6, 7, 8, 9]},
            ]
        )
        # Longest is 9 -> padded to multiple of 8 => 16
        self.assertEqual(tuple(batch["input_ids"].shape), (2, 16))
        self.assertEqual(tuple(batch["labels"].shape), (2, 16))
        self.assertEqual(int(batch["attention_mask"][0].sum()), 3)
        self.assertEqual(int(batch["attention_mask"][1].sum()), 9)
        self.assertEqual(int(batch["labels"][0, -1]), self.train_vi.IGNORE_INDEX)


class TestProductionTools(unittest.TestCase):
    @staticmethod
    def _load_mod(name: str, rel_path: str):
        spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    def test_voice_quality_inspector(self):
        import numpy as np

        mod = self._load_mod("make_voice_vi", "finetune_vi/make_voice_vi.py")
        # 1.5s clipped audio should trigger SHORT and CLIPPED warnings
        sr = 16000
        short_loud = np.ones(int(sr * 1.5), dtype=np.float32)
        metrics, warns = mod.inspect_voice_quality(short_loud, sr)
        self.assertAlmostEqual(metrics["duration_s"], 1.5, places=2)
        joined = " ".join(warns)
        self.assertIn("SHORT", joined)
        self.assertIn("CLIPPED", joined)

        # 5s clean sine wave padded with 0.2s silence at both edges should pass cleanly
        t = np.linspace(0, 4.6, int(sr * 4.6), dtype=np.float32)
        pad = np.zeros(int(sr * 0.2), dtype=np.float32)
        clean = np.concatenate([pad, 0.25 * np.sin(2 * np.pi * 220 * t), pad])
        metrics2, warns2 = mod.inspect_voice_quality(clean, sr)
        self.assertAlmostEqual(metrics2["duration_s"], 5.0, places=2)
        self.assertEqual(warns2, [])

    def test_wer_calculation(self):
        mod = self._load_mod("eval_vi", "finetune_vi/eval_vi.py")
        self.assertEqual(mod.word_error_rate("Xin chào Việt Nam!", "xin chào việt nam"), 0.0)
        self.assertAlmostEqual(mod.word_error_rate("một hai ba bốn", "một hai năm bốn"), 0.25)

    def test_server_pcm_encoding(self):
        import numpy as np

        mod = self._load_mod("server_vi", "finetune_vi/server_vi.py")
        wav = np.array([0.0, 0.5, -0.5, 1.0], dtype=np.float32)
        # Test PCM path (does not require soundfile for raw PCM)
        # Mock soundfile import only for this call if not installed
        if "soundfile" not in sys.modules:
            import types

            sys.modules["soundfile"] = types.ModuleType("soundfile")
        data, mime = mod._encode_audio_bytes(wav, 24000, "pcm")
        self.assertEqual(mime, "audio/pcm")
        self.assertEqual(len(data), 4 * 2)  # 4 samples * 2 bytes (int16)


if __name__ == "__main__":
    unittest.main()
