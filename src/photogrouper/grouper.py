"""Fast multi-signal photo similarity clustering and descending size sorting."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Literal, Tuple

import numpy as np

from .scanner import PhotoRecord

SortMode = Literal["largest_file", "total_size", "count", "recoverable"]


@dataclass
class GroupedPhoto:
    record: PhotoRecord
    similarity: float   # 0.0 - 1.0 relative to the group's largest (anchor) photo
    reason: str         # "Largest", "Exact copy", "Same metadata & size", "Cropped / edited", etc.


@dataclass
class PhotoGroup:
    group_id: int
    items: List[GroupedPhoto]  # Always sorted by size_bytes DESC
    max_size_bytes: int
    total_size_bytes: int
    recoverable_bytes: int
    summary_reason: str


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def _pair_similarity(
    a: PhotoRecord,
    b: PhotoRecord,
    cls_sim: float,
    gp_sim: float,
) -> Tuple[float, str]:
    """Compute similarity score in [0, 1] and human-readable match reason."""
    if a.sha256 == b.sha256:
        return 1.0, "Exact copy"

    same_exif = bool(a.exif_date and a.exif_date == b.exif_date and a.exif_camera == b.exif_camera)
    if same_exif and a.size_bytes == b.size_bytes and (a.width, a.height) == (b.width, b.height):
        return 0.99, "Same metadata & size"

    p_dist = (a.phash ^ b.phash).bit_count()
    d_dist = (a.dhash ^ b.dhash).bit_count()
    min_hdist = min(p_dist, d_dist)
    if min_hdist <= 6:
        score = max(0.90, 1.0 - (min_hdist / 64.0))
        return score, "Edited / resized"

    global_sim = 0.55 * cls_sim + 0.45 * gp_sim
    crop_sim = float(max((a.reg_vecs @ b.reg_vecs[0]).max(), (b.reg_vecs @ a.reg_vecs[0]).max()))
    crop_blend = 0.35 * cls_sim + 0.65 * crop_sim

    visual_score = max(global_sim, crop_blend)

    if same_exif and visual_score >= 0.55:
        return max(visual_score, 0.92), "Same metadata"

    if crop_blend > global_sim + 0.03 and crop_sim > gp_sim + 0.04:
        return visual_score, "Cropped / edited"

    return visual_score, "Visually similar"


def group_photos(
    records: List[PhotoRecord],
    threshold: float = 0.72,
    sort_mode: SortMode = "largest_file",
) -> Tuple[List[PhotoGroup], List[PhotoRecord]]:
    """Cluster similar photos and sort both items and groups by size descending.

    Returns:
        groups: List of PhotoGroup with >= 2 photos, each sorted by size_bytes DESC
        singles: List of unmatched PhotoRecord sorted by size_bytes DESC
    """
    n = len(records)
    if n == 0:
        return [], []
    if n == 1:
        return [], list(records)

    uf = _UnionFind(n)

    # 1. Instant hash & metadata buckets (O(N))
    by_sha: Dict[str, List[int]] = defaultdict(list)
    by_meta: Dict[Tuple[str, str, int, int, int], List[int]] = defaultdict(list)
    by_exif_shot: Dict[Tuple[str, str], List[int]] = defaultdict(list)
    for i, r in enumerate(records):
        by_sha[r.sha256].append(i)
        if r.exif_date:
            by_meta[(r.exif_date, r.exif_camera, r.size_bytes, r.width, r.height)].append(i)
            by_exif_shot[(r.exif_date, r.exif_camera)].append(i)

    for bucket in list(by_sha.values()) + list(by_meta.values()):
        for k in range(1, len(bucket)):
            uf.union(bucket[0], bucket[k])

    # 2. Vectorized DINOv2 similarity matrix (O(N^2) tiny float32 matmul)
    cls_mat = np.stack([r.cls_vec for r in records], axis=0)
    gp_mat = np.stack([r.reg_vecs[0] for r in records], axis=0)

    cls_sims = cls_mat @ cls_mat.T
    gp_sims = gp_mat @ gp_mat.T

    # Check same EXIF timestamp+camera pairs (catches edited/cropped copies that kept EXIF)
    for bucket in by_exif_shot.values():
        if len(bucket) < 2:
            continue
        for a_pos in range(len(bucket)):
            i = bucket[a_pos]
            for b_pos in range(a_pos + 1, len(bucket)):
                j = bucket[b_pos]
                if uf.find(i) == uf.find(j):
                    continue
                score, _ = _pair_similarity(
                    records[i], records[j], float(cls_sims[i, j]), float(gp_sims[i, j])
                )
                if score >= threshold:
                    uf.union(i, j)
    phash_arr = np.array([r.phash for r in records], dtype=np.uint64)
    dhash_arr = np.array([r.dhash for r in records], dtype=np.uint64)

    # Vectorized candidate filtering so only plausible pairs are checked in detail
    for i in range(n - 1):
        rec_i = records[i]
        row_cls = cls_sims[i, i + 1 :]
        row_gp = gp_sims[i, i + 1 :]

        p_dists = np.bitwise_count(phash_arr[i + 1 :] ^ np.uint64(rec_i.phash))
        d_dists = np.bitwise_count(dhash_arr[i + 1 :] ^ np.uint64(rec_i.dhash))
        cand_mask = (row_cls >= 0.38) | (p_dists <= 6) | (d_dists <= 6)
        cand_offsets = np.where(cand_mask)[0]

        for off in cand_offsets:
            j = i + 1 + int(off)
            if uf.find(i) == uf.find(j):
                continue

            score, _ = _pair_similarity(
                rec_i,
                records[j],
                float(cls_sims[i, j]),
                float(gp_sims[i, j]),
            )
            if score >= threshold:
                uf.union(i, j)

    # 3. Collect clusters
    clusters: Dict[int, List[int]] = defaultdict(list)
    for i in range(n):
        clusters[uf.find(i)].append(i)

    groups: List[PhotoGroup] = []
    singles: List[PhotoRecord] = []

    for indices in clusters.values():
        if len(indices) == 1:
            singles.append(records[indices[0]])
            continue

        # Sort items inside the group strictly by size_bytes DESC, then pixel area DESC, then name
        indices.sort(
            key=lambda idx: (
                records[idx].size_bytes,
                records[idx].width * records[idx].height,
                records[idx].name,
            ),
            reverse=True,
        )

        anchor_idx = indices[0]
        anchor = records[anchor_idx]
        grouped_items: List[GroupedPhoto] = [
            GroupedPhoto(record=anchor, similarity=1.0, reason="Largest")
        ]
        reasons_seen: List[str] = []

        for idx in indices[1:]:
            rec = records[idx]
            score, reason = _pair_similarity(
                anchor,
                rec,
                float(cls_sims[anchor_idx, idx]),
                float(gp_sims[anchor_idx, idx]),
            )
            grouped_items.append(GroupedPhoto(record=rec, similarity=score, reason=reason))
            reasons_seen.append(reason)

        max_sz = anchor.size_bytes
        tot_sz = sum(g.record.size_bytes for g in grouped_items)
        summary = reasons_seen[0] if len(set(reasons_seen)) == 1 else "Mixed matches"

        groups.append(
            PhotoGroup(
                group_id=0,
                items=grouped_items,
                max_size_bytes=max_sz,
                total_size_bytes=tot_sz,
                recoverable_bytes=tot_sz - max_sz,
                summary_reason=summary,
            )
        )

    # Sort groups by chosen descending metric
    if sort_mode == "total_size":
        groups.sort(key=lambda g: (g.total_size_bytes, g.max_size_bytes, len(g.items)), reverse=True)
    elif sort_mode == "count":
        groups.sort(key=lambda g: (len(g.items), g.max_size_bytes, g.total_size_bytes), reverse=True)
    elif sort_mode == "recoverable":
        groups.sort(key=lambda g: (g.recoverable_bytes, g.max_size_bytes), reverse=True)
    else:  # "largest_file"
        groups.sort(key=lambda g: (g.max_size_bytes, g.total_size_bytes, len(g.items)), reverse=True)

    for gid, grp in enumerate(groups, start=1):
        grp.group_id = gid

    singles.sort(
        key=lambda r: (r.size_bytes, r.width * r.height, r.name),
        reverse=True,
    )
    return groups, singles
