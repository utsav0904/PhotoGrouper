"""Small vision model (DINOv2-small quantized ONNX) for visual & crop similarity."""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np
import onnxruntime as ort
from PIL import Image

MODEL_URL = (
    "https://huggingface.co/Xenova/dinov2-small/resolve/main/onnx/model_quantized.onnx"
)
MODEL_FILENAME = "dinov2_small_q.onnx"

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def get_model_path() -> Path:
    """Return path to the local quantized DINOv2-small ONNX model."""
    repo_model = Path(__file__).resolve().parents[2] / "models" / MODEL_FILENAME
    if repo_model.exists() and repo_model.stat().st_size > 1_000_000:
        return repo_model

    cache_dir = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "photogrouper" / "models"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / MODEL_FILENAME


def ensure_model(progress_cb: Optional[Callable[[str], None]] = None) -> Path:
    """Download the quantized DINOv2-small ONNX model (~24 MB) if not cached."""
    model_path = get_model_path()
    if model_path.exists() and model_path.stat().st_size > 1_000_000:
        return model_path

    if progress_cb:
        progress_cb("Downloading small vision model (DINOv2-small, ~24 MB)...")

    tmp_path = model_path.with_suffix(".onnx.part")
    urllib.request.urlretrieve(MODEL_URL, tmp_path)
    tmp_path.replace(model_path)
    return model_path


def _l2_norm(vec: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vec, axis=-1, keepdims=True)
    return (vec / np.maximum(norm, 1e-8)).astype(np.float32)


def preprocess_image(img: Image.Image) -> np.ndarray:
    """Convert a PIL image to a (3, 224, 224) float32 tensor normalized for DINOv2."""
    rgb = img.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    arr = (arr - _MEAN) / _STD
    return arr.transpose(2, 0, 1)


def extract_region_vectors(last_hidden_state: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Extract normalized CLS vector and 10 spatial region vectors from DINOv2 output.

    Returns:
        cls_vecs: (B, 384) float32
        reg_vecs: (B, 10, 384) float32 covering global patches, center, 4 quadrants, 4 halves
    """
    cls_vecs = _l2_norm(last_hidden_state[:, 0, :])
    patches = last_hidden_state[:, 1:, :].reshape(-1, 16, 16, 384)

    regions = np.stack(
        [
            patches.mean(axis=(1, 2)),           # 0: global mean patch
            patches[:, 4:12, 4:12].mean(axis=(1, 2)),  # 1: center 50%
            patches[:, 0:8, 0:8].mean(axis=(1, 2)),    # 2: top-left quadrant
            patches[:, 0:8, 8:16].mean(axis=(1, 2)),   # 3: top-right quadrant
            patches[:, 8:16, 0:8].mean(axis=(1, 2)),   # 4: bottom-left quadrant
            patches[:, 8:16, 8:16].mean(axis=(1, 2)),  # 5: bottom-right quadrant
            patches[:, 0:10, :].mean(axis=(1, 2)),     # 6: top ~62%
            patches[:, 6:16, :].mean(axis=(1, 2)),     # 7: bottom ~62%
            patches[:, :, 0:10].mean(axis=(1, 2)),     # 8: left ~62%
            patches[:, :, 6:16].mean(axis=(1, 2)),     # 9: right ~62%
        ],
        axis=1,
    )
    reg_vecs = _l2_norm(regions)
    return cls_vecs, reg_vecs


class VisionEmbedder:
    """Thread-safe wrapper around ONNX Runtime DINOv2-small."""

    def __init__(self, model_path: Optional[Path] = None) -> None:
        path = model_path or ensure_model()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, min(6, os.cpu_count() or 4))
        opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._input_name = self._session.get_inputs()[0].name

    def embed_batch(self, tensors: list[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        """Run batched inference on preprocessed (3, 224, 224) arrays."""
        batch = np.stack(tensors, axis=0).astype(np.float32)
        outputs = self._session.run(None, {self._input_name: batch})[0]
        return extract_region_vectors(outputs)
