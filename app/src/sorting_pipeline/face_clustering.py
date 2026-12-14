"""Two-pass quality-weighted constrained agglomerative face clustering."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.settings import PipelineConfig

_DEFAULTS = PipelineConfig()


@dataclass(frozen=True)
class FaceNode:
    face_id: int
    photo_id: int
    embedding: np.ndarray
    quality_score: float
    is_sharp: bool


@dataclass(frozen=True)
class ClusterStats:
    total_faces: int
    sharp_faces: int
    blurry_faces: int
    clusters_created: int
    blurry_assigned: int
    unsorted_faces: int
    must_not_link_blocks: int


@dataclass(frozen=True)
class ClusteringResult:
    assignments: dict[int, int | None]
    centroids: dict[int, np.ndarray]
    stats: ClusterStats


def _norm_rows(mat: np.ndarray) -> np.ndarray:
    m = np.asarray(mat, dtype=np.float64)
    return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)


def _unit(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float64)
    return v / max(float(np.linalg.norm(v)), 1e-12)


def compute_quality_weighted_centroid(embeddings: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Compute L2-normalized quality-weighted mean embedding."""
    vec = np.sum(np.asarray(embeddings, float) * np.asarray(weights, float).reshape(-1, 1), axis=0)
    norm = float(np.linalg.norm(vec))
    if norm < 1e-12:
        vec = np.mean(embeddings, axis=0)
        norm = max(float(np.linalg.norm(vec)), 1e-12)
    return (vec / norm).astype(np.float32)


def cluster_faces(
    faces: list[FaceNode],
    merge_threshold: float = _DEFAULTS.cluster_merge_threshold,
    blurry_assign_threshold: float = _DEFAULTS.blurry_assign_threshold,
    enforce_must_not_link: bool = True,
    use_quality_gating: bool = True,
    allow_blurry_fallback: bool = True,
) -> ClusteringResult:
    """Pass 1: Average-linkage on sharp faces with Must-Not-Link; Pass 2: assign blurry faces."""
    if not faces:
        return ClusteringResult({}, {}, ClusterStats(0, 0, 0, 0, 0, 0, 0))

    if use_quality_gating:
        core = [f for f in faces if f.is_sharp]
        deferred = [f for f in faces if not f.is_sharp]
        if not core and allow_blurry_fallback:
            core, deferred = list(faces), []
    else:
        core, deferred = list(faces), []

    assignments: dict[int, int | None] = {f.face_id: None for f in faces}
    mnl_blocks = 0
    cluster_nodes: list[list[FaceNode]] = []
    cluster_photos: list[set[int]] = []

    # --- Pass 1: Constrained Average-Linkage Agglomerative Clustering ---
    if core:
        n = len(core)
        embs = _norm_rows(np.stack([f.embedding for f in core]))
        sim = embs @ embs.T
        np.fill_diagonal(sim, -np.inf)

        active = [True] * n
        members = [[i] for i in range(n)]
        photos = [{core[i].photo_id} for i in range(n)]

        if enforce_must_not_link:
            for i in range(n):
                for j in range(i + 1, n):
                    if core[i].photo_id == core[j].photo_id:
                        mnl_blocks += int(sim[i, j] >= merge_threshold)
                        sim[i, j] = sim[j, i] = -np.inf

        while True:
            a, b = divmod(int(np.argmax(sim)), n)
            if not np.isfinite(sim[a, b]) or float(sim[a, b]) < merge_threshold:
                break
            if a > b:
                a, b = b, a

            na, nb = len(members[a]), len(members[b])
            members[a].extend(members[b])
            photos[a].update(photos[b])
            active[b] = False

            for c in range(n):
                if not active[c] or c == a:
                    continue
                if enforce_must_not_link and not photos[a].isdisjoint(photos[c]):
                    if np.isfinite(sim[a, c]) and np.isfinite(sim[b, c]):
                        mnl_blocks += int((na * sim[a, c] + nb * sim[b, c]) / (na + nb) >= merge_threshold)
                    sim[a, c] = sim[c, a] = -np.inf
                else:
                    sim[a, c] = sim[c, a] = (na * sim[a, c] + nb * sim[b, c]) / (na + nb)
            sim[b, :] = sim[:, b] = -np.inf

        order = sorted(
            (i for i in range(n) if active[i]),
            key=lambda i: (-len(members[i]), min(core[m].face_id for m in members[i])),
        )
        cluster_nodes = [[core[m] for m in members[i]] for i in order]
        cluster_photos = [set(photos[i]) for i in order]

    centroids: dict[int, np.ndarray] = {}
    for cid, nodes in enumerate(cluster_nodes):
        for node in nodes:
            assignments[node.face_id] = cid
        weights = np.array([node.quality_score if use_quality_gating else 1.0 for node in nodes])
        centroids[cid] = compute_quality_weighted_centroid(np.stack([n.embedding for n in nodes]), weights)

    # --- Pass 2: Match blurry faces to clean centroids (respecting Must-Not-Link) ---
    blurry_assigned = 0
    if deferred and centroids:
        cids = sorted(centroids)
        cmat = _norm_rows(np.stack([centroids[c] for c in cids]))
        for node in sorted(deferred, key=lambda f: (-f.quality_score, f.face_id)):
            sims = cmat @ _unit(node.embedding)
            best_cid, best_s = None, -np.inf
            for pos, cid in enumerate(cids):
                s = float(sims[pos])
                if enforce_must_not_link and node.photo_id in cluster_photos[cid]:
                    mnl_blocks += int(s >= blurry_assign_threshold)
                    continue
                if s > best_s:
                    best_cid, best_s = cid, s
            if best_cid is not None and best_s >= blurry_assign_threshold:
                assignments[node.face_id] = best_cid
                cluster_photos[best_cid].add(node.photo_id)
                blurry_assigned += 1

    stats = ClusterStats(
        total_faces=len(faces),
        sharp_faces=sum(f.is_sharp for f in faces),
        blurry_faces=sum(not f.is_sharp for f in faces),
        clusters_created=len(centroids),
        blurry_assigned=blurry_assigned,
        unsorted_faces=sum(v is None for v in assignments.values()),
        must_not_link_blocks=mnl_blocks,
    )
    return ClusteringResult(assignments, centroids, stats)


def assign_and_cluster_incremental(
    new_faces: list[FaceNode],
    existing_centroids: dict[int, np.ndarray],
    existing_photo_ids: dict[int, set[int]],
    incremental_match_threshold: float = _DEFAULTS.incremental_match_threshold,
    merge_threshold: float = _DEFAULTS.cluster_merge_threshold,
    blurry_assign_threshold: float = _DEFAULTS.blurry_assign_threshold,
) -> tuple[dict[int, int], ClusteringResult]:
    """Match new faces 1-to-1 per group photo against known people, then cluster the rest."""
    matched: dict[int, int] = {}
    if not new_faces:
        return matched, cluster_faces([])

    unmatched: list[FaceNode] = []
    if existing_centroids:
        pids = sorted(existing_centroids)
        cmat = _norm_rows(np.stack([existing_centroids[p] for p in pids]))
        used_photos = {p: set(existing_photo_ids.get(p, set())) for p in pids}

        by_photo: dict[int, list[FaceNode]] = {}
        for f in new_faces:
            by_photo.setdefault(f.photo_id, []).append(f)

        for photo_id, pfaces in sorted(by_photo.items()):
            cands: list[tuple[float, int, int]] = []
            for fi, node in enumerate(pfaces):
                sims = cmat @ _unit(node.embedding)
                thr = incremental_match_threshold if node.is_sharp else blurry_assign_threshold
                for pos, pid in enumerate(pids):
                    if photo_id not in used_photos[pid] and float(sims[pos]) >= thr:
                        cands.append((float(sims[pos]), fi, pid))

            used_f, used_p = set(), set()
            for _, fi, pid in sorted(cands, reverse=True):
                if fi in used_f or pid in used_p:
                    continue
                used_f.add(fi)
                used_p.add(pid)
                matched[pfaces[fi].face_id] = pid
                used_photos[pid].add(photo_id)

            unmatched.extend(n for i, n in enumerate(pfaces) if i not in used_f)
    else:
        unmatched = list(new_faces)

    new_res = cluster_faces(
        unmatched,
        merge_threshold=merge_threshold,
        blurry_assign_threshold=blurry_assign_threshold,
        allow_blurry_fallback=not bool(existing_centroids),
    )
    return matched, new_res
