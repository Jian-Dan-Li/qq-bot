from __future__ import annotations

import os
import random
import stat
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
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
MAX_STICKERS_PER_CATEGORY = 200
MAX_STICKERS_TOTAL = 1000
_LIST_CACHE_SECONDS = 10


def detect_image_extension(data: bytes | bytearray) -> str | None:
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


@dataclass(frozen=True)
class _CategoryListing:
    modified_ns: int
    expires_at: float
    images: tuple[tuple[Path, int], ...]


class StickerStore:
    """Manages categorized local sticker/meme images stored on disk."""

    def __init__(self, root_dir: Path) -> None:
        self._root = root_dir
        self._resolved_root = root_dir.resolve()
        self._lock = threading.RLock()
        self._last_sent: dict[str, str] = {}
        self._listings: dict[str, _CategoryListing] = {}
        self.ensure_dirs()

    @property
    def root_dir(self) -> Path:
        return self._root

    def ensure_dirs(self) -> None:
        with self._lock:
            self._resolved_root.mkdir(parents=True, exist_ok=True)
            for category in STICKER_CATEGORIES:
                cat_dir = self._safe_category_dir(category)
                if cat_dir is not None:
                    cat_dir.mkdir(mode=0o750, exist_ok=True)

    @staticmethod
    def validate_category(category: str) -> str:
        clean = str(category or "").strip().lower()
        if clean not in STICKER_CATEGORIES:
            allowed = ", ".join(STICKER_CATEGORIES.keys())
            raise ValueError(f"不支持的表情包分类 {category!r}，可选：{allowed}")
        return clean

    def _safe_category_dir(self, category: str) -> Path | None:
        if category not in STICKER_CATEGORIES:
            return None
        cat_dir = self._resolved_root / category
        try:
            if cat_dir.is_symlink():
                return None
            is_junction = getattr(cat_dir, "is_junction", None)
            if is_junction is not None:
                if is_junction():
                    return None
            elif os.name == "nt":
                # pathlib exposes is_junction() only from Python 3.12.
                try:
                    if cat_dir.lstat().st_reparse_tag == stat.IO_REPARSE_TAG_MOUNT_POINT:
                        return None
                except FileNotFoundError:
                    pass
            if cat_dir.resolve() == cat_dir:
                return cat_dir
        except (OSError, RuntimeError, ValueError):
            pass
        return None

    def _safe_sticker_path(self, cat_dir: Path, filename: str) -> Path | None:
        candidate = cat_dir / filename
        try:
            if candidate.is_symlink():
                return None
            resolved = candidate.resolve()
            if resolved.is_relative_to(self._resolved_root) and resolved.parent == cat_dir:
                return resolved
        except (OSError, RuntimeError, ValueError):
            pass
        return None

    def _category_listing(self, category: str) -> _CategoryListing:
        cat_dir = self._safe_category_dir(category)
        now = time.monotonic()
        if cat_dir is None:
            self._listings.pop(category, None)
            return _CategoryListing(0, now, ())
        try:
            modified_ns = cat_dir.stat().st_mtime_ns
            cached = self._listings.get(category)
            if cached and cached.modified_ns == modified_ns and now < cached.expires_at:
                # Validate paths again before using a cached listing.
                images = tuple(
                    (path, size) for path, size in cached.images
                    if self._safe_sticker_path(cat_dir, path.name) == path
                )
                return _CategoryListing(modified_ns, cached.expires_at, images)

            images = []
            with os.scandir(cat_dir) as entries:
                for entry in entries:
                    if entry.name.startswith("."):
                        continue
                    if Path(entry.name).suffix.lower() not in ALLOWED_IMAGE_EXTS:
                        continue
                    path = self._safe_sticker_path(cat_dir, entry.name)
                    if path is None or not entry.is_file(follow_symlinks=False):
                        continue
                    try:
                        size = entry.stat(follow_symlinks=False).st_size
                    except OSError:
                        size = 0
                    images.append((path, size))
                    if len(images) >= MAX_STICKERS_TOTAL:
                        break
        except (FileNotFoundError, NotADirectoryError):
            self._listings.pop(category, None)
            return _CategoryListing(0, now, ())

        images.sort(key=lambda image: image[0].name)
        listing = _CategoryListing(modified_ns, now + _LIST_CACHE_SECONDS, tuple(images))
        self._listings[category] = listing
        return listing

    def _category_files(self, category: str) -> list[Path]:
        return [path for path, _ in self._category_listing(category).images]

    def available_categories(self) -> list[str]:
        with self._lock:
            return [cat for cat in STICKER_CATEGORIES if self._category_listing(cat).images]

    def has_any(self) -> bool:
        return bool(self.available_categories())

    def summary(self) -> dict[str, object]:
        with self._lock:
            items: dict[str, list[dict[str, object]]] = {}
            counts: dict[str, int] = {}
            total = 0
            for cat in STICKER_CATEGORIES:
                limit = min(MAX_STICKERS_PER_CATEGORY, MAX_STICKERS_TOTAL - total)
                images = self._category_listing(cat).images[:limit] if limit else ()
                cat_items = [{"name": path.name, "category": cat, "size": size} for path, size in images]
                items[cat] = cat_items
                counts[cat] = len(cat_items)
                total += len(cat_items)
            return {
                "categories": dict(STICKER_CATEGORIES),
                "counts": counts,
                "total": total,
                "items": items,
            }

    def save_upload(self, category: str, original_name: str, data: bytes | bytearray) -> dict[str, object]:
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
            cat_dir = self._safe_category_dir(cat)
            if cat_dir is None:
                raise ValueError("表情包分类目录不安全。")
            if len(self._category_listing(cat).images) >= MAX_STICKERS_PER_CATEGORY:
                raise ValueError(f"每个分类最多保存 {MAX_STICKERS_PER_CATEGORY} 张图片。")
            if sum(len(self._category_listing(c).images) for c in STICKER_CATEGORIES) >= MAX_STICKERS_TOTAL:
                raise ValueError(f"图库最多保存 {MAX_STICKERS_TOTAL} 张图片。")
            cat_dir.mkdir(mode=0o750, exist_ok=True)
            filename = f"stk-{uuid.uuid4().hex[:12]}{ext}"
            target = self._safe_sticker_path(cat_dir, filename)
            if target is None:
                raise ValueError("表情包文件路径不安全。")

            fd, tmp_name = tempfile.mkstemp(prefix=".stk-", suffix=ext, dir=str(cat_dir))
            tmp_path = Path(tmp_name)
            try:
                with os.fdopen(fd, "wb") as handle:
                    handle.write(data)
                    handle.flush()
                if self._safe_category_dir(cat) != cat_dir or self._safe_sticker_path(cat_dir, filename) != target:
                    raise ValueError("表情包文件路径不安全。")
                os.replace(tmp_path, target)
                if os.name == "posix":
                    try:
                        target.chmod(0o640)
                    except OSError:
                        target.unlink(missing_ok=True)
                        raise
            except Exception:
                try:
                    if tmp_path.exists():
                        tmp_path.unlink()
                except OSError:
                    pass
                raise

            self._listings.pop(cat, None)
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
            or ":" in clean_name
            or ".." in clean_name
            or clean_name.startswith(".")
        ):
            return None
        cat_dir = self._safe_category_dir(clean_cat)
        if cat_dir is None:
            return None
        target = self._safe_sticker_path(cat_dir, clean_name)
        if target is None or target.suffix.lower() not in ALLOWED_IMAGE_EXTS or not target.is_file():
            return None
        return target

    def delete(self, category: str, filename: str) -> bool:
        with self._lock:
            target = self.resolve_file(category, filename)
            if target is None:
                return False
            try:
                target.unlink()
                self._listings.pop(category.strip().lower(), None)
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
