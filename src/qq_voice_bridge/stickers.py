from __future__ import annotations

import os
import random
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Callable, Sequence

STICKER_CATEGORIES: dict[str, str] = {
    "tsundere": "傲娇 / 哼",
    "happy": "开心 / 贴贴",
    "laugh": "大笑 / 嘲笑",
    "angry": "气鼓鼓 / 炸毛",
    "question": "疑惑 / 问号",
    "comfort": "安慰 / 摸头",
    "sleepy": "困了 / 晚安",
}

ALLOWED_IMAGE_EXTS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".gif", ".webp"})
MAX_STICKER_BYTES = 5 * 1024 * 1024  # 5 MiB per sticker


def detect_image_extension(data: bytes) -> str | None:
    """Validate image magic bytes and return a normalized file extension."""
    if len(data) < 12:
        return None
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if data.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return ".gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    return None


class StickerStore:
    """Manages categorized local sticker/meme images stored on disk."""

    def __init__(self, root_dir: Path) -> None:
        self._root = root_dir
        self._lock = threading.RLock()
        self._last_sent: dict[str, str] = {}
        self.ensure_dirs()

    @property
    def root_dir(self) -> Path:
        return self._root

    def ensure_dirs(self) -> None:
        with self._lock:
            self._root.mkdir(parents=True, exist_ok=True)
            for category in STICKER_CATEGORIES:
                (self._root / category).mkdir(parents=True, exist_ok=True)

    @staticmethod
    def validate_category(category: str) -> str:
        clean = str(category or "").strip().lower()
        if clean not in STICKER_CATEGORIES:
            allowed = ", ".join(STICKER_CATEGORIES.keys())
            raise ValueError(f"不支持的表情包分类 {category!r}，可选：{allowed}")
        return clean

    def _category_files(self, category: str) -> list[Path]:
        cat_dir = self._root / category
        if not cat_dir.is_dir():
            return []
        files = [
            p
            for p in cat_dir.iterdir()
            if p.is_file()
            and not p.name.startswith(".")
            and p.suffix.lower() in ALLOWED_IMAGE_EXTS
        ]
        files.sort(key=lambda p: p.name)
        return files

    def available_categories(self) -> list[str]:
        with self._lock:
            return [cat for cat in STICKER_CATEGORIES if self._category_files(cat)]

    def has_any(self) -> bool:
        return bool(self.available_categories())

    def summary(self) -> dict[str, object]:
        with self._lock:
            items: dict[str, list[dict[str, object]]] = {}
            counts: dict[str, int] = {}
            total = 0
            for cat in STICKER_CATEGORIES:
                files = self._category_files(cat)
                cat_items: list[dict[str, object]] = []
                for p in files:
                    try:
                        size = p.stat().st_size
                    except OSError:
                        size = 0
                    cat_items.append(
                        {
                            "name": p.name,
                            "category": cat,
                            "size": size,
                        }
                    )
                items[cat] = cat_items
                counts[cat] = len(cat_items)
                total += len(cat_items)
            return {
                "categories": dict(STICKER_CATEGORIES),
                "counts": counts,
                "total": total,
                "items": items,
            }

    def save_upload(self, category: str, original_name: str, data: bytes) -> dict[str, object]:
        cat = self.validate_category(category)
        if not data:
            raise ValueError("上传的文件为空。")
        if len(data) > MAX_STICKER_BYTES:
            raise ValueError(
                f"单张图片不能超过 {MAX_STICKER_BYTES // (1024 * 1024)} MB。"
            )
        ext = detect_image_extension(data)
        if ext is None:
            raise ValueError(
                f"文件 {original_name!r} 不是有效的图片（仅支持 JPG / PNG / GIF / WebP）。"
            )

        with self._lock:
            cat_dir = self._root / cat
            cat_dir.mkdir(parents=True, exist_ok=True)
            filename = f"stk-{uuid.uuid4().hex[:12]}{ext}"
            target = cat_dir / filename

            fd, tmp_name = tempfile.mkstemp(prefix=".stk-", suffix=ext, dir=str(cat_dir))
            tmp_path = Path(tmp_name)
            try:
                with os.fdopen(fd, "wb") as handle:
                    handle.write(data)
                    handle.flush()
                os.replace(tmp_path, target)
            except Exception:
                try:
                    if tmp_path.exists():
                        tmp_path.unlink()
                except OSError:
                    pass
                raise

            return {
                "name": filename,
                "category": cat,
                "size": len(data),
            }

    def resolve_file(self, category: str, filename: str) -> Path | None:
        clean_cat = str(category or "").strip().lower()
        clean_name = str(filename or "").strip()
        if clean_cat not in STICKER_CATEGORIES:
            return None
        if (
            not clean_name
            or "/" in clean_name
            or "\\" in clean_name
            or ".." in clean_name
            or clean_name.startswith(".")
        ):
            return None
        candidate = (self._root / clean_cat / clean_name).resolve()
        cat_root = (self._root / clean_cat).resolve()
        try:
            candidate.relative_to(cat_root)
        except ValueError:
            return None
        if not candidate.is_file() or candidate.suffix.lower() not in ALLOWED_IMAGE_EXTS:
            return None
        return candidate

    def delete(self, category: str, filename: str) -> bool:
        with self._lock:
            target = self.resolve_file(category, filename)
            if target is None:
                return False
            try:
                target.unlink()
                return True
            except OSError:
                return False

    def pick(
        self,
        category: str,
        chat_key: str,
        *,
        random_fn: Callable[[], float] | None = None,
    ) -> Path | None:
        clean_cat = str(category or "").strip().lower()
        if clean_cat not in STICKER_CATEGORIES:
            return None
        rand = random_fn or random.random
        with self._lock:
            files = self._category_files(clean_cat)
            if not files:
                return None
            last_key = self._last_sent.get(chat_key)
            candidates = [p for p in files if str(p) != last_key] or files
            idx = int(rand() * len(candidates)) % len(candidates)
            chosen = candidates[idx]
            self._last_sent[chat_key] = str(chosen)
            return chosen

    def pick_from_any(
        self,
        categories: Sequence[str],
        chat_key: str,
        *,
        random_fn: Callable[[], float] | None = None,
    ) -> tuple[str, Path] | None:
        rand = random_fn or random.random
        with self._lock:
            pool: list[tuple[str, Path]] = []
            for cat in categories:
                clean_cat = str(cat or "").strip().lower()
                if clean_cat not in STICKER_CATEGORIES:
                    continue
                for p in self._category_files(clean_cat):
                    pool.append((clean_cat, p))
            if not pool:
                return None
            last_key = self._last_sent.get(chat_key)
            candidates = [item for item in pool if str(item[1]) != last_key] or pool
            idx = int(rand() * len(candidates)) % len(candidates)
            chosen_cat, chosen_path = candidates[idx]
            self._last_sent[chat_key] = str(chosen_path)
            return chosen_cat, chosen_path
