"""Pure text cleanup and pause-aware segmentation for speech synthesis."""

from __future__ import annotations

import re

_FENCE = re.compile(r"(`{3,}|~{3,})[^\n]*?\1|(`{3,}|~{3,})[\s\S]*?(?:\2|\Z)")
_LINK = re.compile(r"!?\[([^\]\n]*)\]\((?:[^()\n]|\([^()\n]*\))*\)")
_URL = re.compile(r"(?i)(?<![A-Za-z0-9])(?:https?://|www\.)[^\s<>\[\]。！？；，、\u3400-\u9fff]+")
_MARKERS = re.compile(r"(?m)^[ \t]*(?:(?:>[ \t]*|#{1,6}[ \t]+|(?:[-+*]|\d+[.)])[ \t]+))+")
_HAN = r"[\u3400-\u9fff]"
_UNITS = {
    "km": "千米", "m": "米", "cm": "厘米", "mm": "毫米",
    "kg": "千克", "g": "克", "mg": "毫克", "ms": "毫秒", "s": "秒",
    "KB": "千字节", "MB": "兆字节", "GB": "吉字节", "TB": "太字节",
    "Hz": "赫兹", "kHz": "千赫兹", "MHz": "兆赫兹", "GHz": "吉赫兹",
    "mL": "毫升", "ml": "毫升", "L": "升", "°C": "摄氏度", "℃": "摄氏度",
}
_UNIT = re.compile(r"(\d(?:\.\d+)?)\s*(" + "|".join(
    re.escape(key) for key in sorted(_UNITS, key=len, reverse=True)
) + r")(?![A-Za-z0-9])")
_STRONG_PAUSE = re.compile(r"[。！？!?…]+|\.(?=\s|$)")
_WEAK_PAUSE = re.compile(r"[，、；;：,]+|:(?!\d)")
_SPACE = re.compile(r"\s+")


def clean_tts_text(raw: str, *, text_lang: str | None = None) -> str:
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = _FENCE.sub("\n\n", text)
    text = _LINK.sub(r"\1", text)
    text = _URL.sub(lambda m: m[0][len(m[0].rstrip(".,;!?")):], text)
    text = re.sub(r"\[CQ:[^\]\n]*\]", " ", text, flags=re.IGNORECASE)
    text = _MARKERS.sub("", text)
    text = re.sub(r"(?m)^[ \t]*(?:[-*_=][ \t]*){3,}$", "\n", text)
    text = re.sub(r"(\*{1,3})(?=\S)(.+?)(?<=\S)\1", r"\2", text)
    text = re.sub(r"(?<!\w)_{1,2}(?=\S)|(?<=\S)_{1,2}(?!\w)", "", text)
    text = re.sub(r"[`“”\"「」『』]|~~", "", text)
    text = re.sub(r"[—―-]{1,2}\.{2,}|[—―]{2,}", "……", text)
    text = re.sub(r"[^\w\s，。！？、；：…,.!?;:%％°℃+×/=()（）-]{2,}", " ", text)
    is_chinese = (text_lang or "").lower() in {"zh", "all_zh", "yue", "all_yue"} or (
        (text_lang is None or text_lang.startswith("auto")) and re.search(_HAN, text)
        and not re.search(r"[ぁ-ヿ]", text)
    )
    if is_chinese:
        text = re.sub(r"(?<!\d)(\d{4})-(\d{1,2})-(\d{1,2})(?!\d)", r"\1年\2月\3日", text)
        text = re.sub(r"(?<![\d:])([01]?\d|2[0-3]):([0-5]\d)(?![\d:])", r"\1点\2分", text)
        text = re.sub(r"(-?\d+(?:\.\d+)?)\s*[%％]", r"百分之\1", text)
        text = _UNIT.sub(lambda m: m[1] + _UNITS[m[2]], text)
        text = re.sub(rf"(?<={_HAN})[ \t]+(?=[\w])|(?<=[\w])[ \t]+(?={_HAN})", "", text)
        text = re.sub(r"(?<=\D):[ \t]+", "：", text)
    paragraphs = []
    for paragraph in re.split(r"\n[ \t]*\n+", text):
        cleaned = re.sub(r"(?<=[^\s。！？!?….，,])\n(?=\S)", "，" if is_chinese else ". ", paragraph)
        cleaned = _SPACE.sub(" ", cleaned).strip()
        if cleaned:
            paragraphs.append(cleaned)
    pause = "。" if is_chinese else ". "
    result = ""
    for paragraph in paragraphs:
        if result:
            result += (" " if result[-1] in "。！？!?…." else pause)
        result += paragraph
    result = re.sub(r"([，、；,;])\1+|([!?！？])\2{2,}", lambda m: m[1] or m[2], result)
    return result if any(char.isalnum() for char in result) else ""


def split_tts_segments(text: str, *, max_chars: int = 160) -> list[str]:
    """Prefer nearby sentence ends, then clause ends and whitespace."""
    if type(max_chars) is not int or max_chars < 1:
        raise ValueError("max_chars must be a positive integer")
    remaining = text.strip()
    segments = []
    while len(remaining) > max_chars:
        prefix = remaining[:max_chars]
        minimum = max_chars // 3
        split = 0
        for pattern in (_STRONG_PAUSE, _WEAK_PAUSE, _SPACE):
            split = max((match.end() for match in pattern.finditer(prefix) if match.end() >= minimum), default=0)
            if split:
                break
        split = split or max_chars
        if segment := remaining[:split].strip():
            segments.append(segment)
        remaining = remaining[split:].lstrip()
    if remaining:
        segments.append(remaining)
    return segments
