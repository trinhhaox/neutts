"""Pure-Python Vietnamese text normalizer and sentence chunker for NeuTTS.

Works across macOS (Apple Silicon & Intel), Linux, and Windows without requiring
platform-specific C++ binaries. Optionally delegates to `vinorm.TTSnorm` when
`prefer_vinorm=True` and `vinorm` is installed.
"""

from __future__ import annotations

import re
import unicodedata
from typing import List

_DIGITS = ("không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín")
_GROUPS = ("", "nghìn", "triệu", "tỷ")

_ABBREVIATIONS = {
    "TP.HCM": "thành phố Hồ Chí Minh",
    "TPHCM": "thành phố Hồ Chí Minh",
    "TP.": "thành phố ",
    "TNHH": "trách nhiệm hữu hạn",
    "CTCP": "công ty cổ phần",
    "PGS.TS": "phó giáo sư tiến sĩ",
    "GS.TS": "giáo sư tiến sĩ",
    "ThS.": "thạc sĩ ",
    "TS.": "tiến sĩ ",
    "BS.": "bác sĩ ",
    "VNĐ": "Việt Nam đồng",
    "VND": "Việt Nam đồng",
    "USD": "đô la Mỹ",
    "UBND": "ủy ban nhân dân",
    "HĐND": "hội đồng nhân dân",
    "CSGT": "cảnh sát giao thông",
    "BGD&ĐT": "Bộ Giáo dục và Đào tạo",
    "ĐH": "đại học",
    "THPT": "trung học phổ thông",
    "THCS": "trung học cơ sở",
}

_UNITS = {
    "km/h": "ki lô mét trên giờ",
    "m/s": "mét trên giây",
    "km2": "ki lô mét vuông",
    "km²": "ki lô mét vuông",
    "m2": "mét vuông",
    "m²": "mét vuông",
    "m3": "mét khối",
    "m³": "mét khối",
    "cm": "xen ti mét",
    "mm": "mi li mét",
    "km": "ki lô mét",
    "kg": "ki lô gam",
    "mg": "mi li gam",
    "ml": "mi li lít",
    "khz": "ki lô héc",
    "mhz": "mê ga héc",
    "ghz": "gi ga héc",
    "hz": "héc",
    "gb": "gi ga bai",
    "mb": "mê ga bai",
    "kb": "ki lô bai",
    "tb": "tê ra bai",
    "ms": "mi li giây",
    "°c": "độ xê",
    "°f": "độ ép",
}

_QUOTE_TRANSLATION = str.maketrans(
    {
        "“": '"',
        "”": '"',
        "‘": "'",
        "’": "'",
        "–": "-",
        "—": ", ",
        "…": "...",
        "\u00a0": " ",
    }
)


def _read_three_digits(num: int, full: bool = False) -> str:
    hundreds = num // 100
    tens = (num % 100) // 10
    ones = num % 10
    parts: List[str] = []

    if hundreds > 0 or full:
        parts.append(f"{_DIGITS[hundreds]} trăm")
        if tens == 0 and ones > 0:
            parts.append("linh")

    if tens > 1:
        parts.append(f"{_DIGITS[tens]} mươi")
        if ones == 1:
            parts.append("mốt")
        elif ones == 4:
            parts.append("tư")
        elif ones == 5:
            parts.append("lăm")
        elif ones > 0:
            parts.append(_DIGITS[ones])
    elif tens == 1:
        parts.append("mười")
        if ones == 5:
            parts.append("lăm")
        elif ones > 0:
            parts.append(_DIGITS[ones])
    elif ones > 0:
        parts.append(_DIGITS[ones])

    return " ".join(parts)


def int_to_vietnamese(n: int) -> str:
    """Convert an integer into spoken Vietnamese words."""
    if n == 0:
        return "không"
    if n < 0:
        return f"âm {int_to_vietnamese(-n)}"

    chunks: List[int] = []
    temp = n
    while temp > 0:
        chunks.append(temp % 1000)
        temp //= 1000

    parts: List[str] = []
    num_chunks = len(chunks)
    for idx in range(num_chunks - 1, -1, -1):
        val = chunks[idx]
        if val == 0:
            continue
        is_highest = idx == num_chunks - 1
        words = _read_three_digits(val, full=not is_highest)
        unit = _GROUPS[idx % 4]
        if idx >= 4 and idx % 4 == 0:
            unit = " ".join(["tỷ"] * (idx // 4))
        elif idx > 4 and idx % 4 != 0:
            unit = f"{_GROUPS[idx % 4]} {' '.join(['tỷ'] * (idx // 4))}"
        parts.append(f"{words} {unit}".strip())

    return " ".join(parts)


def decimal_to_vietnamese(raw: str) -> str:
    """Convert a decimal or thousand-separated number string into Vietnamese."""
    cleaned = raw.strip()
    if cleaned.startswith("-"):
        return f"âm {decimal_to_vietnamese(cleaned[1:])}"

    # Thousand separators like 1.000.000 or 1,000,000
    if re.fullmatch(r"\d{1,3}([.,]\d{3})+", cleaned):
        digits_only = re.sub(r"[.,]", "", cleaned)
        return int_to_vietnamese(int(digits_only))

    sep = "," if "," in cleaned else "."
    if sep in cleaned:
        left, right = cleaned.split(sep, 1)
        left_words = int_to_vietnamese(int(left)) if left else "không"
        if len(right) <= 2 and not right.startswith("0"):
            right_words = int_to_vietnamese(int(right))
        else:
            right_words = " ".join(_DIGITS[int(ch)] for ch in right if ch.isdigit())
        return f"{left_words} phẩy {right_words}"

    return int_to_vietnamese(int(cleaned))


def _replace_abbreviations(text: str) -> str:
    for abbr, expanded in sorted(_ABBREVIATIONS.items(), key=lambda kv: -len(kv[0])):
        pattern = r"(?<!\w)" + re.escape(abbr) + r"(?!\w)"
        text = re.sub(pattern, expanded, text)
    return text


def _replace_dates(text: str) -> str:
    # dd/mm/yyyy or dd-mm-yyyy (avoid duplicating a leading "ngày")
    def _dmy(match: re.Match) -> str:
        d, m, y = int(match.group(2)), int(match.group(3)), int(match.group(4))
        if not (1 <= d <= 31 and 1 <= m <= 12):
            return match.group(0)
        return f"ngày {int_to_vietnamese(d)} tháng {int_to_vietnamese(m)} năm {int_to_vietnamese(y)}"

    text = re.sub(r"\b(ngày\s+)?(\d{1,2})[/\-](\d{1,2})[/\-](\d{4})\b", _dmy, text, flags=re.IGNORECASE)

    # dd/mm (when preceded by ngày or standalone valid date)
    def _dm(match: re.Match) -> str:
        prefix = match.group(1) or ""
        d, m = int(match.group(2)), int(match.group(3))
        if not (1 <= d <= 31 and 1 <= m <= 12):
            return match.group(0)
        if prefix.strip().lower() == "ngày":
            return f"ngày {int_to_vietnamese(d)} tháng {int_to_vietnamese(m)}"
        return f"{int_to_vietnamese(d)} tháng {int_to_vietnamese(m)}"

    text = re.sub(r"\b(ngày\s+)?(\d{1,2})/(\d{1,2})\b", _dm, text, flags=re.IGNORECASE)
    return text


def _replace_times(text: str) -> str:
    def _hm(match: re.Match) -> str:
        h, m = int(match.group(1)), int(match.group(2))
        if not (0 <= h <= 24 and 0 <= m <= 59):
            return match.group(0)
        if m == 0:
            return f"{int_to_vietnamese(h)} giờ"
        return f"{int_to_vietnamese(h)} giờ {int_to_vietnamese(m)} phút"

    text = re.sub(r"\b(\d{1,2})[:hH](\d{2})\b", _hm, text)
    text = re.sub(
        r"\b(\d{1,2})[hH]\b",
        lambda m: f"{int_to_vietnamese(int(m.group(1)))} giờ"
        if int(m.group(1)) <= 24
        else m.group(0),
        text,
    )
    return text


def _replace_currency_and_units(text: str) -> str:
    # Prices like $100 or $5.5
    text = re.sub(
        r"\$\s*(\d+(?:[.,]\d+)?)",
        lambda m: f"{decimal_to_vietnamese(m.group(1))} đô la",
        text,
    )
    # Prices like 500k, 2.5tr, 100.000đ
    text = re.sub(
        r"\b(\d+(?:[.,]\d+)?)\s*k\b",
        lambda m: f"{decimal_to_vietnamese(m.group(1))} nghìn",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b(\d+(?:[.,]\d+)?)\s*(?:đ|vnđ|vnd)\b",
        lambda m: f"{decimal_to_vietnamese(m.group(1))} đồng",
        text,
        flags=re.IGNORECASE,
    )
    # Percentages
    text = re.sub(
        r"(-?\d+(?:[.,]\d+)?)\s*%",
        lambda m: f"{decimal_to_vietnamese(m.group(1))} phần trăm",
        text,
    )
    # Common measurement units attached to numbers
    unit_pattern = "|".join(re.escape(u) for u in sorted(_UNITS.keys(), key=len, reverse=True))
    text = re.sub(
        rf"(-?\d+(?:[.,]\d+)?)\s*({unit_pattern})(?![a-zA-ZÀ-ỹ0-9])",
        lambda m: f"{decimal_to_vietnamese(m.group(1))} {_UNITS[m.group(2).lower()]}",
        text,
        flags=re.IGNORECASE,
    )
    return text


def _replace_numbers(text: str) -> str:
    # Ranges like 3-5 or 10–20
    text = re.sub(
        r"\b(\d+)\s*-\s*(\d+)\b",
        lambda m: f"{int_to_vietnamese(int(m.group(1)))} đến {int_to_vietnamese(int(m.group(2)))}",
        text,
    )
    # Remaining numbers (thousand-grouped, decimal, or integers)
    text = re.sub(
        r"(?<!\w)-?\d+(?:[.,]\d+)*(?!\w)",
        lambda m: decimal_to_vietnamese(m.group(0)),
        text,
    )
    return text


def normalize_vietnamese_text(text: str, prefer_vinorm: bool = False) -> str:
    """Normalize raw Vietnamese text into clean spoken form for G2P/phonemization.

    Args:
        text: Raw UTF-8 Vietnamese text (may contain numbers, dates, prices, units).
        prefer_vinorm: If True and `vinorm` is installed, run `vinorm.TTSnorm` first.
    """
    if not text or not text.strip():
        return ""

    text = unicodedata.normalize("NFC", text).translate(_QUOTE_TRANSLATION)
    text = re.sub(r"\s+", " ", text).strip()

    if prefer_vinorm:
        try:
            from vinorm import TTSnorm

            norm = TTSnorm(text, punc=False, unknown=True, lower=False, rule=False)
            if norm and norm.strip():
                return re.sub(r"\s+", " ", norm).strip()
        except Exception:
            pass

    text = _replace_abbreviations(text)
    text = _replace_dates(text)
    text = _replace_times(text)
    text = _replace_currency_and_units(text)
    text = _replace_numbers(text)

    # Clean stray symbols while preserving sentence punctuation for prosody
    text = re.sub(r"[()\[\]{}\"*_~`#<>]", " ", text)
    text = re.sub(r"\s+([,.;:?!])", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def split_vietnamese_sentences(text: str, max_chars: int = 220) -> List[str]:
    """Split long Vietnamese text into natural chunks under `max_chars` for TTS.

    Preserves sentence boundaries first, then falls back to commas/semicolons and
    finally whitespace so each chunk stays well within NeuTTS's 30-second context.
    """
    cleaned = re.sub(r"\s+", " ", text.strip())
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    # Split on sentence-ending punctuation
    raw_sentences = re.split(r"(?<=[.?!;])\s+", cleaned)
    chunks: List[str] = []
    current = ""

    for sent in raw_sentences:
        sent = sent.strip()
        if not sent:
            continue

        if len(sent) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            # Sub-split long sentence on commas/colons
            clauses = re.split(r"(?<=[,:])\s+", sent)
            sub_cur = ""
            for clause in clauses:
                if len(clause) > max_chars:
                    if sub_cur:
                        chunks.append(sub_cur)
                        sub_cur = ""
                    # Hard word-level split as last resort
                    words = clause.split()
                    buf = ""
                    for w in words:
                        candidate = f"{buf} {w}".strip()
                        if len(candidate) <= max_chars:
                            buf = candidate
                        else:
                            if buf:
                                chunks.append(buf)
                            buf = w
                    if buf:
                        chunks.append(buf)
                else:
                    candidate = f"{sub_cur} {clause}".strip()
                    if len(candidate) <= max_chars:
                        sub_cur = candidate
                    else:
                        if sub_cur:
                            chunks.append(sub_cur)
                        sub_cur = clause
            if sub_cur:
                chunks.append(sub_cur)
        else:
            candidate = f"{current} {sent}".strip()
            if len(candidate) <= max_chars:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                current = sent

    if current:
        chunks.append(current)

    return chunks
