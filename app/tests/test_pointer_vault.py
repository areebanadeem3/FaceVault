"""Unit tests for the single-vault zero-duplication pointer filesystem."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from helpers import StubPipeline as _StubPipeline
from helpers import jpg_bytes as _make_jpg_bytes
from helpers import unit_vec as _unit
from src.settings import PipelineConfig
from src.sorting_pipeline.pointer_vault import VaultManager


def test_group_photo_creates_zero_copy_pointers_and_saves_space(tmp_path: Path) -> None:
    vault = VaultManager(vault_dir=tmp_path / "vault")
    emb_a = _unit(1)
    emb_b = _unit(2)

    # Photo 0: Person A solo; Photo 1: Group photo (A + B); Photo 2: No faces (unsorted)
    stub = _StubPipeline(
        {
            0: [(emb_a, True)],
            1: [(emb_a, True), (emb_b, True)],
            2: [],
        }
    )

    items = [
        ("solo_a.jpg", _make_jpg_bytes(10)),
        ("group_ab.jpg", _make_jpg_bytes(11)),
        ("landscape.jpg", _make_jpg_bytes(12)),
    ]
    summary = vault.ingest_items(items, pipeline=stub)  # type: ignore[arg-type]
    assert summary.added_photos == 3
    assert summary.faces_detected == 3
    assert summary.new_people_created == 2

    # Check symlink integrity & storage savings
    stats = vault.get_storage_stats()
    assert stats.photo_count == 3
    assert stats.people_count == 2
    assert stats.unsorted_photo_count == 1
    assert stats.total_pointers == 4  # A has 2, B has 1, unsorted has 1
    assert stats.saved_bytes > 0
    assert stats.broken_pointers == 0
    assert stats.zero_duplicate_verified

    # Verify every symlink target is relative (portable vault!)
    for ptr in vault.inspect_pointers():
        assert ptr.link_type == "symlink"
        assert ptr.valid
        assert ptr.same_inode
        assert not Path(ptr.target_path).is_absolute()

    # Switch to hardlink mode and re-verify zero duplication (same inode!)
    vault.set_link_mode("hardlink")
    stats_hl = vault.get_storage_stats()
    assert stats_hl.link_mode == "hardlink"
    assert stats_hl.zero_duplicate_verified
    for ptr in vault.inspect_pointers():
        assert ptr.link_type == "hardlink"
        assert ptr.valid
        assert ptr.same_inode

    # Rename person and verify folder moves cleanly with no stale folder left behind
    people = vault.list_people()
    p_first = people[0]
    vault.rename_person(p_first["id"], "Hassan")
    assert (vault.people_dir / "Hassan").is_dir()
    assert not (vault.people_dir / p_first["name"]).exists()

    # Duplicate photo upload should be skipped
    dup_summary = vault.ingest_items([("solo_a_copy.jpg", items[0][1])], pipeline=stub)  # type: ignore[arg-type]
    assert dup_summary.added_photos == 0
    assert dup_summary.skipped_duplicates == 1

    # Merge two people -> 1 person folder, group photo has single pointer (no duplicates)
    people_after = vault.list_people()
    assert len(people_after) == 2
    vault.merge_people(people_after[1]["id"], people_after[0]["id"])
    assert len(vault.list_people()) == 1
    assert vault.get_storage_stats().zero_duplicate_verified


def test_recluster_preserves_custom_names_and_persists_thresholds(tmp_path: Path) -> None:
    vault = VaultManager(vault_dir=tmp_path / "vault")
    emb_a = _unit(21)
    emb_b = _unit(22)
    stub = _StubPipeline({0: [(emb_a, True)], 1: [(emb_b, True)]})
    vault.ingest_items(
        [("a.jpg", _make_jpg_bytes(21)), ("b.jpg", _make_jpg_bytes(22))],
        pipeline=stub,  # type: ignore[arg-type]
    )
    first = vault.list_people()[0]
    vault.rename_person(first["id"], "Zara")

    vault.recluster_all(
        PipelineConfig(cluster_merge_threshold=0.48, blurry_assign_threshold=0.41, blur_laplacian_threshold=55.0)
    )
    names = {p["name"] for p in vault.list_people()}
    assert "Zara" in names

    saved = vault.get_clustering_settings()
    assert np.isclose(saved["merge_threshold"], 0.48)
    assert np.isclose(saved["blurry_assign_threshold"], 0.41)
    assert np.isclose(saved["blur_laplacian_threshold"], 55.0)
