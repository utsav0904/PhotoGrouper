"""Folder scanning, EXIF/hash extraction, SQLite feature caching, and batched inference."""

from __future__ import annotations

import hashlib
import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional

import imagehash
import numpy as np
from PIL import Image, ImageOps

from .model import VisionEmbedder, ensure_model, preprocess_image

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:
    pass

Image.MAX_IMAGE_PIXELS = None

PHOTO_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".bmp",
    ".tif",
    ".tiff",
    ".heic",
    ".heif",
    ".avif",
    ".gif",
}

_EXIF_DATE_ORIGINAL = 36867
_EXIF_DATE_DIGITIZED = 36868
_EXIF_DATE_TIME = 306
_EXIF_MAKE = 271
_EXIF_MODEL = 272


@dataclass
class PhotoRecord:
    path: str
    name: str
    size_bytes: int
    mtime_ns: int
    width: int
    height: int
    sha256: str
    exif_date: str
    exif_camera: str
    phash: int
    dhash: int
    cls_vec: np.ndarray   # (384,) float32
    reg_vecs: np.ndarray  # (10, 384) float32


def _cache_db_path() -> Path:
    cache_dir = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "photogrouper"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / "features_v1.db"


def _init_db(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS photo_features (
            path TEXT PRIMARY KEY,
            size_bytes INTEGER NOT NULL,
            mtime_ns INTEGER NOT NULL,
            width INTEGER NOT NULL,
            height INTEGER NOT NULL,
            sha256 TEXT NOT NULL,
            exif_date TEXT NOT NULL,
            exif_camera TEXT NOT NULL,
            phash TEXT NOT NULL,
            dhash TEXT NOT NULL,
            cls_blob BLOB NOT NULL,
            reg_blob BLOB NOT NULL
        )
        """
    )
    conn.commit()


def _hash_to_int(h: imagehash.ImageHash) -> int:
    return int(str(h), 16)


def _extract_exif(img: Image.Image) -> tuple[str, str]:
    """Extract normalized EXIF capture timestamp and camera make/model."""
    try:
        exif = img.getexif()
    except Exception:
        return "", ""
    if not exif:
        return "", ""

    date_val = ""
    for tag in (_EXIF_DATE_ORIGINAL, _EXIF_DATE_DIGITIZED, _EXIF_DATE_TIME):
        val = exif.get(tag)
        if not val and hasattr(exif, "get_ifd"):
            try:
                sub = exif.get_ifd(0x8769)
                val = sub.get(tag) if sub else None
            except Exception:
                val = None
        if val:
            date_val = str(val).strip()
            break

    make = str(exif.get(_EXIF_MAKE, "") or "").strip()
    model = str(exif.get(_EXIF_MODEL, "") or "").strip()
    if make and model.lower().startswith(make.lower()):
        camera = model
    else:
        camera = f"{make} {model}".strip()
    return date_val, camera


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def discover_photos(folder: Path, recursive: bool = True) -> List[Path]:
    """Return sorted photo paths inside folder, skipping hidden directories."""
    results: List[Path] = []
    if recursive:
        for root, dirs, files in os.walk(folder):
            dirs[:] = [d for d in sorted(dirs) if not d.startswith(".")]
            for fname in sorted(files):
                if fname.startswith("."):
                    continue
                p = Path(root) / fname
                if p.suffix.lower() in PHOTO_EXTENSIONS:
                    results.append(p)
    else:
        for p in sorted(folder.iterdir()):
            if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in PHOTO_EXTENSIONS:
                results.append(p)
    return results


def scan_folder(
    folder: Path,
    recursive: bool = True,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> List[PhotoRecord]:
    """Scan folder, reuse cached features where unchanged, and embed new/modified photos."""
    paths = discover_photos(folder, recursive=recursive)
    total = len(paths)
    if total == 0:
        return []

    conn = sqlite3.connect(_cache_db_path())
    _init_db(conn)

    records: List[PhotoRecord] = []
    pending_items: List[tuple[Path, int, int, int, int, str, str, str, int, int, np.ndarray]] = []
    embedder: Optional[VisionEmbedder] = None

    def flush_batch() -> None:
        nonlocal embedder
        if not pending_items:
            return
        if embedder is None:
            if progress_cb:
                progress_cb(len(records), total, "Loading DINOv2-small vision model...")
            model_path = ensure_model(
                lambda msg: progress_cb(len(records), total, msg) if progress_cb else None
            )
            embedder = VisionEmbedder(model_path)

        tensors = [item[10] for item in pending_items]
        cls_batch, reg_batch = embedder.embed_batch(tensors)

        rows_to_insert = []
        for idx, item in enumerate(pending_items):
            p, size_b, mtime_ns, w, h, sha, edate, ecam, ph_int, dh_int, _ = item
            cls_v = cls_batch[idx]
            reg_v = reg_batch[idx]
            rec = PhotoRecord(
                path=str(p),
                name=p.name,
                size_bytes=size_b,
                mtime_ns=mtime_ns,
                width=w,
                height=h,
                sha256=sha,
                exif_date=edate,
                exif_camera=ecam,
                phash=ph_int,
                dhash=dh_int,
                cls_vec=cls_v,
                reg_vecs=reg_v,
            )
            records.append(rec)
            rows_to_insert.append(
                (
                    rec.path,
                    rec.size_bytes,
                    rec.mtime_ns,
                    rec.width,
                    rec.height,
                    rec.sha256,
                    rec.exif_date,
                    rec.exif_camera,
                    f"{rec.phash:016x}",
                    f"{rec.dhash:016x}",
                    cls_v.astype(np.float16).tobytes(),
                    reg_v.astype(np.float16).tobytes(),
                )
            )

        conn.executemany(
            """
            INSERT OR REPLACE INTO photo_features
            (path, size_bytes, mtime_ns, width, height, sha256, exif_date, exif_camera,
             phash, dhash, cls_blob, reg_blob)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows_to_insert,
        )
        conn.commit()
        pending_items.clear()

    try:
        for idx, p in enumerate(paths):
            if cancel_check and cancel_check():
                break

            try:
                st = p.stat()
            except OSError:
                continue

            size_b = st.st_size
            mtime_ns = st.st_mtime_ns
            p_str = str(p)

            row = conn.execute(
                """
                SELECT width, height, sha256, exif_date, exif_camera, phash, dhash, cls_blob, reg_blob
                FROM photo_features
                WHERE path = ? AND size_bytes = ? AND mtime_ns = ?
                """,
                (p_str, size_b, mtime_ns),
            ).fetchone()

            if row is not None:
                w, h, sha, edate, ecam, ph_hex, dh_hex, cls_b, reg_b = row
                cls_v = np.frombuffer(cls_b, dtype=np.float16).astype(np.float32)
                reg_v = np.frombuffer(reg_b, dtype=np.float16).astype(np.float32).reshape(10, 384)
                records.append(
                    PhotoRecord(
                        path=p_str,
                        name=p.name,
                        size_bytes=size_b,
                        mtime_ns=mtime_ns,
                        width=w,
                        height=h,
                        sha256=sha,
                        exif_date=edate,
                        exif_camera=ecam,
                        phash=int(ph_hex, 16),
                        dhash=int(dh_hex, 16),
                        cls_vec=cls_v,
                        reg_vecs=reg_v,
                    )
                )
                if progress_cb and (idx % 10 == 0 or idx + 1 == total):
                    progress_cb(idx + 1, total, f"Cached: {p.name}")
                continue

            if progress_cb:
                progress_cb(idx + 1, total, f"Analyzing: {p.name}")

            try:
                with Image.open(p) as raw_im:
                    edate, ecam = _extract_exif(raw_im)
                    im = ImageOps.exif_transpose(raw_im)
                    w, h = im.size
                    # Downscale huge images before hashing/preprocessing to keep RAM & CPU low
                    work_im = im.convert("RGB")
                    work_im.thumbnail((1024, 1024), Image.Resampling.BILINEAR)
                    ph_int = _hash_to_int(imagehash.phash(work_im))
                    dh_int = _hash_to_int(imagehash.dhash(work_im))
                    tensor = preprocess_image(work_im)
                sha = _file_sha256(p)
            except Exception:
                # Skip corrupt or unreadable image files gracefully
                continue

            pending_items.append(
                (p, size_b, mtime_ns, w, h, sha, edate, ecam, ph_int, dh_int, tensor)
            )
            if len(pending_items) >= 16:
                flush_batch()

        if not (cancel_check and cancel_check()):
            flush_batch()
    finally:
        conn.close()

    return records
