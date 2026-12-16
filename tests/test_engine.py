"""End-to-end tests for scanning, DINOv2-small crop/edit matching, and descending size sorting."""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance

from photogrouper.grouper import group_photos
from photogrouper.scanner import scan_folder


def _make_rich_scene(path: Path, size=(800, 600), seed: int = 0) -> Image.Image:
    """Draw a structured synthetic photo with asymmetric shapes so crops & edits are testable."""
    im = Image.new("RGB", size, (30 + seed * 40, 50, 90))
    draw = ImageDraw.Draw(im)
    if seed == 0:
        # Warm sunset landscape with sun on right, building on left, road in center
        draw.rectangle([0, 320, 800, 600], fill=(45, 70, 40))
        draw.polygon([(350, 600), (450, 600), (415, 320), (385, 320)], fill=(90, 90, 95))
        draw.ellipse([560, 70, 700, 210], fill=(245, 190, 60))
        draw.rectangle([90, 200, 230, 420], fill=(180, 95, 70))
        draw.polygon([(80, 200), (160, 130), (240, 200)], fill=(120, 50, 45))
        for y in range(230, 390, 40):
            draw.rectangle([120, y, 150, y + 20], fill=(230, 230, 140))
    else:
        # Cool night geometric portrait with distinct grid & diagonal stripes
        for x in range(0, size[0], 60):
            draw.line([(x, 0), (x, size[1])], fill=(40, 180, 220), width=4)
        for y in range(0, size[1], 60):
            draw.line([(0, y), (size[0], y)], fill=(20, 110, 160), width=3)
        draw.ellipse([220, 150, 580, 450], fill=(210, 60, 140), outline=(255, 255, 255), width=6)
    im.save(path, quality=95)
    return im


class TestPhotoGrouper(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="photogrouper_test_"))
        # Isolate cache DB during tests
        self._old_cache = os.environ.get("XDG_CACHE_HOME")
        os.environ["XDG_CACHE_HOME"] = str(self.tmp / "cache")

    def tearDown(self) -> None:
        if self._old_cache is None:
            os.environ.pop("XDG_CACHE_HOME", None)
        else:
            os.environ["XDG_CACHE_HOME"] = self._old_cache
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_exact_edited_cropped_and_size_desc(self) -> None:
        p_orig = self.tmp / "01_orig.png"
        base = _make_rich_scene(p_orig, size=(900, 660), seed=0)
        base.save(p_orig, format="PNG")  # Largest file

        # Exact copy with different filename
        p_copy = self.tmp / "02_exact_copy.png"
        shutil.copy2(p_orig, p_copy)

        # Edited: resized + compressed JPEG + brightness boost (different size & metadata)
        p_edit = self.tmp / "03_edited.jpg"
        edited = ImageEnhance.Brightness(base).enhance(1.25).resize((450, 330))
        edited.save(p_edit, format="JPEG", quality=75)

        # Cropped: left 60% crop saved as JPEG (different aspect, size & metadata)
        p_crop = self.tmp / "04_cropped.jpg"
        cropped = base.crop((0, 60, 540, 600))
        cropped.save(p_crop, format="JPEG", quality=85)

        # Distinct unrelated image
        p_other = self.tmp / "99_distinct.jpg"
        _make_rich_scene(p_other, size=(800, 600), seed=1)

        records = scan_folder(self.tmp, recursive=False)
        self.assertEqual(len(records), 5)

        groups, singles = group_photos(records, threshold=0.72, sort_mode="largest_file")
        self.assertEqual(len(groups), 1, f"Expected 1 similar group, got {len(groups)}")
        self.assertEqual(len(singles), 1, f"Expected 1 unique photo, got {len(singles)}")
        self.assertEqual(singles[0].name, "99_distinct.jpg")

        grp = groups[0]
        names = [item.record.name for item in grp.items]
        sizes = [item.record.size_bytes for item in grp.items]
        self.assertEqual(set(names), {"01_orig.png", "02_exact_copy.png", "03_edited.jpg", "04_cropped.jpg"})
        # Strictly descending by file size
        self.assertEqual(sizes, sorted(sizes, reverse=True))


if __name__ == "__main__":
    unittest.main()
