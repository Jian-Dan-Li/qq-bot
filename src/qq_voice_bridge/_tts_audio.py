"""Conservative pause trimming for uncompressed GPT-SoVITS WAV responses."""

from __future__ import annotations

import io
import logging
import sys
import wave
from array import array
from collections.abc import Sequence

logger = logging.getLogger(__name__)


def _quiet(block: bytes, width: int) -> bool:
    # Peak across all channels, about -50 dBFS. Preserve even brief consonants.
    if width == 1:
        return block.count(128) == len(block)
    if width == 3:
        # Take the most significant 16 bits of each little-endian sample.
        high = bytearray(len(block) // 3 * 2)
        high[::2], high[1::2] = block[1::3], block[2::3]
        block, width = high, 2
    samples = array("h" if width == 2 else "i", block)
    if sys.byteorder != "little":
        samples.byteswap()
    limit = 104 << (8 * (width - 2))
    return max(samples) < limit and min(samples) > -limit


def normalize_pauses(audio: bytes) -> bytes | None:
    """Return None for silence. Preserve original bytes when no cut is needed."""
    with wave.open(io.BytesIO(audio), "rb") as source:
        channels, width, rate, frames = source.getparams()[:4]
        if channels not in (1, 2) or not 8000 <= rate <= 192000 or width not in (1, 2, 3, 4):
            raise wave.Error("Unsupported PCM format")
        pcm = source.readframes(frames)
    stride = channels * width
    if len(pcm) != frames * stride:
        raise wave.Error("Truncated PCM")
    step = rate // 100
    edge = rate // 5
    half_pause = round(rate * 0.225)
    output = bytearray()
    quiet_frames = longest = last_sound = copied = 0
    for start in range(0, frames, step):
        end = min(start + step, frames)
        if _quiet(pcm[start * stride:end * stride], width):
            quiet_frames += end - start
            longest = max(longest, end - last_sound)
            continue
        if not last_sound:
            copied = max(0, start - edge)
        elif (start - last_sound) * 2 > 3 * rate:
            output.extend(pcm[copied * stride:(last_sound + half_pause) * stride])
            copied = start - half_pause
        last_sound = end

    stop = min(frames, last_sound + edge) if last_sound else 0
    kept = len(output) // stride + stop - copied
    logger.info(
        "TTS PCM input=%.2fs output=%.2fs quiet=%.1f%% longest=%.2fs",
        frames / rate, kept / rate, 100 * quiet_frames / frames if frames else 100, longest / rate,
    )
    if not last_sound:
        return None
    if kept == frames:
        return audio
    output.extend(pcm[copied * stride:stop * stride])
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as dest:
        dest.setparams((channels, width, rate, kept, "NONE", "not compressed"))
        dest.writeframes(output)
    return buffer.getvalue()


def concatenate_pcm_wavs(audio: Sequence[bytes], *, max_bytes: int, pause_ms: int = 100) -> bytes:
    """Join matching PCM formats with digital silence between segments."""
    buffer = io.BytesIO()
    expected = None
    with wave.open(buffer, "wb") as dest:
        for segment in audio:
            with wave.open(io.BytesIO(segment), "rb") as source:
                channels, width, rate, count, compression, _ = source.getparams()
                fmt = channels, width, rate, compression
                stride = channels * width
                frames = source.readframes(count)
                if len(frames) != count * stride or compression != "NONE":
                    raise wave.Error("Invalid PCM segment")
            if expected is None:
                expected = fmt
                dest.setnchannels(channels)
                dest.setsampwidth(width)
                dest.setframerate(rate)
                pause = bytes([128 if width == 1 else 0]) * (stride * round(rate * pause_ms / 1000))
            elif expected != fmt:
                raise wave.Error("PCM segment formats differ")
            if len(frames) + (len(pause) if buffer.tell() else 44) + buffer.tell() > max_bytes:
                raise wave.Error("Combined WAV response too large")
            if buffer.tell():
                dest.writeframesraw(pause)
            dest.writeframesraw(frames)
    return buffer.getvalue()
