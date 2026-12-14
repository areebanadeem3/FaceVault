"""Unit tests for two-pass quality-weighted Must-Not-Link constrained clustering."""

from __future__ import annotations

import numpy as np

from src.sorting_pipeline.face_clustering import (
    FaceNode,
    assign_and_cluster_incremental,
    cluster_faces,
)
from helpers import noisy as _noisy
from helpers import unit_vec as _unit_vec


def test_must_not_link_blocks_same_photo_twins_from_merging() -> None:
    # Two lookalike twins with cosine similarity ~0.85 appear in the SAME photo (photo_id=1)
    twin_base = _unit_vec(1)
    twin_a1 = _noisy(twin_base, 0.015, seed=10)
    twin_b1 = _noisy(twin_base, 0.015, seed=11)
    twin_a2 = _noisy(twin_a1, 0.010, seed=12)

    nodes = [
        FaceNode(face_id=1, photo_id=1, embedding=twin_a1, quality_score=0.9, is_sharp=True),
        FaceNode(face_id=2, photo_id=1, embedding=twin_b1, quality_score=0.9, is_sharp=True),
        FaceNode(face_id=3, photo_id=2, embedding=twin_a2, quality_score=0.9, is_sharp=True),
    ]

    # With Must-Not-Link enabled: faces 1 and 2 MUST stay in separate clusters
    res = cluster_faces(nodes, merge_threshold=0.45, enforce_must_not_link=True)
    assert res.assignments[1] is not None
    assert res.assignments[2] is not None
    assert res.assignments[1] != res.assignments[2]
    assert res.stats.must_not_link_blocks >= 1

    # Without Must-Not-Link (ablation baseline): they wrongly collapse into 1 cluster
    res_unconstrained = cluster_faces(nodes, merge_threshold=0.45, enforce_must_not_link=False)
    assert res_unconstrained.assignments[1] == res_unconstrained.assignments[2]


def test_two_pass_quality_gating_prevents_blurry_bridge_chaining() -> None:
    person_a = _unit_vec(100)
    person_b = _unit_vec(200)
    # A blurry face sits directly halfway between A and B (cosine ~0.707 to each!)
    bridge = (person_a + person_b) / np.linalg.norm(person_a + person_b)

    nodes = [
        FaceNode(face_id=1, photo_id=1, embedding=person_a, quality_score=0.95, is_sharp=True),
        FaceNode(face_id=2, photo_id=2, embedding=_noisy(person_a, 0.01, 1), quality_score=0.90, is_sharp=True),
        FaceNode(face_id=3, photo_id=3, embedding=person_b, quality_score=0.95, is_sharp=True),
        FaceNode(face_id=4, photo_id=4, embedding=_noisy(person_b, 0.01, 2), quality_score=0.90, is_sharp=True),
        FaceNode(face_id=5, photo_id=5, embedding=bridge, quality_score=0.20, is_sharp=False),
    ]

    # With quality gating: A and B form 2 clean separate clusters in Pass 1; bridge assigns in Pass 2
    res = cluster_faces(nodes, merge_threshold=0.50, blurry_assign_threshold=0.45, use_quality_gating=True)
    assert res.assignments[1] == res.assignments[2]
    assert res.assignments[3] == res.assignments[4]
    assert res.assignments[1] != res.assignments[3]
    assert res.stats.clusters_created == 2
    assert res.stats.blurry_assigned == 1


def test_incremental_ingest_enforces_one_to_one_per_group_photo() -> None:
    base_a = _unit_vec(300)
    existing_centroids = {10: base_a}
    existing_photos = {10: {1}}

    # New group photo (photo_id=2) has two faces both somewhat close to person 10
    f1 = _noisy(base_a, 0.01, 301)  # Closer match
    f2 = _noisy(base_a, 0.03, 302)  # Second face in same photo cannot also map to person 10

    new_nodes = [
        FaceNode(face_id=11, photo_id=2, embedding=f1, quality_score=0.9, is_sharp=True),
        FaceNode(face_id=12, photo_id=2, embedding=f2, quality_score=0.9, is_sharp=True),
    ]

    matched, new_clust = assign_and_cluster_incremental(
        new_faces=new_nodes,
        existing_centroids=existing_centroids,
        existing_photo_ids=existing_photos,
        incremental_match_threshold=0.45,
    )
    assert len(matched) == 1
    assert 11 in matched and matched[11] == 10
    assert 12 not in matched
    assert new_clust.assignments[12] is not None


def test_all_soft_batch_falls_back_cleanly_while_incremental_blurry_stranger_stays_unsorted() -> None:
    p1 = _unit_vec(501)
    p2 = _unit_vec(502)

    # Initial batch where ALL faces are soft/compressed -> still sorts into 2 people
    soft_batch = [
        FaceNode(face_id=1, photo_id=1, embedding=p1, quality_score=0.35, is_sharp=False),
        FaceNode(face_id=2, photo_id=2, embedding=_noisy(p1, 0.01, 1), quality_score=0.30, is_sharp=False),
        FaceNode(face_id=3, photo_id=3, embedding=p2, quality_score=0.35, is_sharp=False),
    ]
    res = cluster_faces(soft_batch, merge_threshold=0.45, use_quality_gating=True, allow_blurry_fallback=True)
    assert res.stats.clusters_created == 2
    assert res.assignments[1] == res.assignments[2]
    assert res.assignments[1] != res.assignments[3]

    # Incremental ingest with 1 blurry unknown stranger -> stays Unsorted (None)
    stranger = FaceNode(face_id=9, photo_id=9, embedding=_unit_vec(999), quality_score=0.2, is_sharp=False)
    matched, new_clust = assign_and_cluster_incremental(
        new_faces=[stranger],
        existing_centroids={1: p1},
        existing_photo_ids={1: {1}},
    )
    assert matched == {}
    assert new_clust.assignments[9] is None
