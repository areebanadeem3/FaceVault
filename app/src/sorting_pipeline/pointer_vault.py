"""Single-vault photo storage with SQLite index and zero-copy OS pointers."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sqlite3
from collections import Counter
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable

import cv2
import numpy as np

from src.dip_stages.blur_quality_gate import is_core_face
from src.settings import DEFAULT_VAULT_DIR, PipelineConfig, SUPPORTED_IMAGE_EXTENSIONS
from src.sorting_pipeline.face_clustering import (
    ClusterStats,
    FaceNode,
    assign_and_cluster_incremental,
    cluster_faces,
    compute_quality_weighted_centroid,
)
from src.sorting_pipeline.photo_processor import FacePipeline, load_image_bgr_exif

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS photos (
    id INTEGER PRIMARY KEY AUTOINCREMENT, sha256 TEXT UNIQUE NOT NULL,
    orig_name TEXT NOT NULL, stored_name TEXT UNIQUE NOT NULL,
    width INTEGER NOT NULL, height INTEGER NOT NULL, size_bytes INTEGER NOT NULL,
    enhanced INTEGER NOT NULL DEFAULT 0, mean_luma_before REAL NOT NULL DEFAULT 0.0,
    mean_luma_after REAL NOT NULL DEFAULT 0.0, gamma_used REAL NOT NULL DEFAULT 1.0,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS people (
    id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT UNIQUE NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS faces (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    photo_id INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    person_id INTEGER REFERENCES people(id) ON DELETE SET NULL,
    bbox_json TEXT NOT NULL, landmarks_json TEXT NOT NULL,
    det_score REAL NOT NULL, rotation_deg REAL NOT NULL, scale REAL NOT NULL,
    rms_error_px REAL NOT NULL, laplacian_var REAL NOT NULL, iod_px REAL NOT NULL,
    quality_score REAL NOT NULL, is_sharp INTEGER NOT NULL,
    local_enhanced INTEGER NOT NULL DEFAULT 0, embedding BLOB NOT NULL, thumb_name TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_faces_photo ON faces(photo_id);
CREATE INDEX IF NOT EXISTS idx_faces_person ON faces(person_id);
INSERT OR IGNORE INTO meta (key, value) VALUES ('link_mode', 'symlink');
"""

# A photo is "unsorted" when none of its faces is assigned to a person.
UNSORTED_SQL = "NOT EXISTS (SELECT 1 FROM faces f WHERE f.photo_id = ph.id AND f.person_id IS NOT NULL)"

# Thresholds the user can persist (meta key -> PipelineConfig field).
SAVED_SETTINGS = {
    "merge_threshold": "cluster_merge_threshold",
    "blurry_assign_threshold": "blurry_assign_threshold",
    "blur_laplacian_threshold": "blur_laplacian_threshold",
}


@dataclass(frozen=True)
class StorageStats:
    photo_count: int
    face_count: int
    people_count: int
    unsorted_photo_count: int
    total_pointers: int
    originals_bytes: int
    naive_copy_bytes: int
    saved_bytes: int
    savings_pct: float
    link_mode: str
    broken_pointers: int
    zero_duplicate_verified: bool


@dataclass(frozen=True)
class PointerRecord:
    folder: str
    link_name: str
    link_path: str
    target_path: str
    link_type: str
    valid: bool
    same_inode: bool


@dataclass(frozen=True)
class IngestSummary:
    added_photos: int
    skipped_duplicates: int
    failed_files: list[str]
    faces_detected: int
    new_people_created: int
    matched_existing_faces: int


def _sanitize_name(raw: str, fallback: str = "item") -> str:
    return re.sub(r"[^A-Za-z0-9._ -]+", "_", raw).strip(" .") or fallback


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _create_people(conn: sqlite3.Connection, cluster_ids: Iterable[int], preset: dict[int, str] | None = None) -> dict[int, int]:
    """Insert one person per cluster (preset name or next free "Person N"); return cluster id -> person id."""
    preset = preset or {}
    used = {r["name"] for r in conn.execute("SELECT name FROM people")} | set(preset.values())
    cid_to_pid, n = {}, 1
    for cid in sorted(cluster_ids):
        name = preset.get(cid)
        if not name:
            while f"Person {n}" in used:
                n += 1
            name = f"Person {n}"
            used.add(name)
        cid_to_pid[cid] = int(conn.execute("INSERT INTO people VALUES (NULL,?,?)", (name, _now_iso())).lastrowid)
    return cid_to_pid


class VaultManager:
    """Stores originals once and materializes per-person symlink/hardlink folders."""

    def __init__(self, vault_dir: Path | None = None) -> None:
        self.vault_dir = Path(vault_dir) if vault_dir is not None else DEFAULT_VAULT_DIR
        self.originals_dir = self.vault_dir / "originals"
        self.people_dir = self.vault_dir / "people"
        self.unsorted_dir = self.vault_dir / "unsorted"
        self.thumbs_dir = self.vault_dir / "thumbs"
        self.db_path = self.vault_dir / "index.db"
        for d in (self.vault_dir, self.originals_dir, self.people_dir, self.unsorted_dir, self.thumbs_dir):
            d.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)

    def _person_dir(self, person_id: int, name: str) -> Path:
        return self.people_dir / _sanitize_name(name, f"Person_{person_id}")

    def _thumb_path(self, thumb_name: str | None) -> str | None:
        path = self.thumbs_dir / thumb_name if thumb_name else None
        return str(path) if path and path.is_file() else None

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    # --- Settings ---

    def get_link_mode(self) -> str:
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM meta WHERE key = 'link_mode'").fetchone()
        return row["value"] if (row and row["value"] in ("symlink", "hardlink")) else "symlink"

    def set_link_mode(self, mode: str) -> None:
        if mode not in ("symlink", "hardlink"):
            raise ValueError(f"Unsupported link mode: {mode}")
        with self._connect() as conn:
            conn.execute("INSERT OR REPLACE INTO meta VALUES ('link_mode', ?)", (mode,))
        self.sync_pointers(link_mode=mode)

    def get_clustering_settings(self) -> dict[str, float]:
        defaults = PipelineConfig()
        cfg = {key: getattr(defaults, field) for key, field in SAVED_SETTINGS.items()}
        with self._connect() as conn:
            for r in conn.execute("SELECT key, value FROM meta WHERE key IN (?, ?, ?)", tuple(cfg)):
                cfg[r["key"]] = float(r["value"])
        return cfg

    def save_clustering_settings(self, cfg: PipelineConfig) -> None:
        with self._connect() as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO meta VALUES (?, ?)",
                [(key, f"{getattr(cfg, field):.4f}") for key, field in SAVED_SETTINGS.items()],
            )

    def get_active_pipeline_config(self) -> PipelineConfig:
        s = self.get_clustering_settings()
        return replace(
            PipelineConfig(),
            **{field: s[key] for key, field in SAVED_SETTINGS.items()},
            incremental_match_threshold=s["merge_threshold"],
        )

    # --- Ingest ---

    def _existing_centroids(self, conn: sqlite3.Connection) -> tuple[dict[int, np.ndarray], dict[int, set[int]]]:
        """Quality-weighted centroid per person (sharp faces only, unless a person has none) and their photo ids."""
        sharp, all_f, psets = {}, {}, {}
        for r in conn.execute("SELECT person_id, photo_id, embedding, quality_score, is_sharp FROM faces WHERE person_id IS NOT NULL"):
            pid = int(r["person_id"])
            item = (np.frombuffer(r["embedding"], np.float32).copy(), float(r["quality_score"]))
            psets.setdefault(pid, set()).add(int(r["photo_id"]))
            all_f.setdefault(pid, []).append(item)
            if r["is_sharp"]:
                sharp.setdefault(pid, []).append(item)
        centroids = {}
        for pid, items in all_f.items():
            chosen = sharp.get(pid) or items
            centroids[pid] = compute_quality_weighted_centroid(np.stack([e for e, _ in chosen]), np.array([q for _, q in chosen]))
        return centroids, psets

    def ingest_items(
        self,
        items: Iterable[tuple[str, bytes]],
        pipeline: FacePipeline,
        config: PipelineConfig | None = None,
        progress_callback: Callable[[int, int, str], None] | None = None,
    ) -> IngestSummary:
        cfg = config or self.get_active_pipeline_config()
        item_list = list(items)
        added = skipped = 0
        failed: list[str] = []
        new_nodes: list[FaceNode] = []

        for idx, (orig_name, raw) in enumerate(item_list, 1):
            if progress_callback:
                progress_callback(idx - 1, len(item_list), orig_name)
            sha = hashlib.sha256(raw).hexdigest()
            with self._connect() as conn:
                if conn.execute("SELECT 1 FROM photos WHERE sha256 = ?", (sha,)).fetchone():
                    skipped += 1
                    continue

            ext = Path(orig_name).suffix.lower()
            ext = ext if ext in SUPPORTED_IMAGE_EXTENSIONS else ".jpg"
            stored_name = f"{sha[:12]}_{_sanitize_name(Path(orig_name).stem, 'photo')[:64]}{ext}"
            stored_path = self.originals_dir / stored_name
            try:
                stored_path.write_bytes(raw)
                bgr = load_image_bgr_exif(stored_path)
                res = pipeline.analyze_image(bgr, config_override=cfg)
            except Exception as exc:
                stored_path.unlink(missing_ok=True)
                failed.append(f"{orig_name} ({exc})")
                continue

            h, w = bgr.shape[:2]
            with self._connect() as conn:
                pid = int(
                    conn.execute(
                        "INSERT INTO photos VALUES (NULL,?,?,?,?,?,?,?,?,?,?,?)",
                        (sha, orig_name, stored_name, w, h, len(raw), int(res.enhancement.applied),
                         res.enhancement.mean_luma_before, res.enhancement.mean_luma_after,
                         res.enhancement.gamma_used, _now_iso()),
                    ).lastrowid
                )
                added += 1
                for f in res.faces:
                    fid = int(
                        conn.execute(
                            "INSERT INTO faces VALUES (NULL,?,NULL,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                            (pid, json.dumps(f.detection.bbox.tolist()), json.dumps(f.detection.landmarks_5.tolist()),
                             f.detection.score, f.alignment.rotation_deg, f.alignment.scale,
                             f.alignment.rms_error_px, f.quality.laplacian_variance, f.quality.inter_ocular_px,
                             f.quality.quality_score, int(f.quality.is_sharp), int(f.local_face_enhanced),
                             f.embedding.astype(np.float32).tobytes(), ""),
                        ).lastrowid
                    )
                    tname = f"face_{fid}.jpg"
                    cv2.imwrite(str(self.thumbs_dir / tname), f.alignment.aligned_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                    conn.execute("UPDATE faces SET thumb_name = ? WHERE id = ?", (tname, fid))
                    new_nodes.append(FaceNode(fid, pid, f.embedding, f.quality.quality_score, f.quality.is_sharp))

        if progress_callback:
            progress_callback(len(item_list), len(item_list), "Clustering faces and syncing pointers...")

        matched_n = new_people_n = 0
        if new_nodes:
            with self._connect() as conn:
                centroids, psets = self._existing_centroids(conn)
                matched, new_clust = assign_and_cluster_incremental(
                    new_nodes, centroids, psets,
                    cfg.incremental_match_threshold, cfg.cluster_merge_threshold, cfg.blurry_assign_threshold,
                )
                conn.executemany("UPDATE faces SET person_id = ? WHERE id = ?", [(p, f) for f, p in matched.items()])
                matched_n = len(matched)
                cid_to_pid = _create_people(conn, new_clust.centroids)
                new_people_n = len(cid_to_pid)
                conn.executemany(
                    "UPDATE faces SET person_id = ? WHERE id = ?",
                    [(cid_to_pid[c], f) for f, c in new_clust.assignments.items() if c is not None],
                )

        self.sync_pointers()
        return IngestSummary(added, skipped, failed, len(new_nodes), new_people_n, matched_n)

    def ingest_directory(
        self, directory: Path, pipeline: FacePipeline, config: PipelineConfig | None = None,
        recursive: bool = True, progress_callback: Callable[[int, int, str], None] | None = None,
    ) -> IngestSummary:
        root = Path(directory).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"Directory not found: {root}")
        paths = sorted(p for p in root.glob("**/*" if recursive else "*") if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS)
        return self.ingest_items([(p.name, p.read_bytes()) for p in paths], pipeline, config, progress_callback)

    # --- Re-cluster & Identity Edits ---

    def recluster_all(self, config: PipelineConfig | None = None) -> ClusterStats:
        """Re-run clustering on all stored faces with new thresholds, keeping user-given names where possible."""
        cfg = config or self.get_active_pipeline_config()
        self.save_clustering_settings(cfg)
        with self._connect() as conn:
            prev_custom = {
                int(r["id"]): str(r["name"])
                for r in conn.execute("SELECT f.id, p.name FROM faces f JOIN people p ON p.id = f.person_id")
                if not re.fullmatch(r"Person\s+\d+", r["name"].strip())
            }
            nodes = []
            for r in conn.execute("SELECT id, photo_id, embedding, laplacian_var, iod_px, det_score, rms_error_px, quality_score FROM faces ORDER BY id"):
                sharp = is_core_face(r["laplacian_var"], r["iod_px"], r["det_score"], r["rms_error_px"], cfg)
                nodes.append(FaceNode(int(r["id"]), int(r["photo_id"]), np.frombuffer(r["embedding"], np.float32).copy(), float(r["quality_score"]), sharp))
            conn.executemany("UPDATE faces SET is_sharp = ? WHERE id = ?", [(int(n.is_sharp), n.face_id) for n in nodes])

            res = cluster_faces(nodes, cfg.cluster_merge_threshold, cfg.blurry_assign_threshold)

            # Greedily give each new cluster the custom name most of its faces had before.
            by_cid: dict[int, Counter] = {}
            for fid, cid in res.assignments.items():
                if cid is not None and fid in prev_custom:
                    by_cid.setdefault(cid, Counter())[prev_custom[fid]] += 1
            votes = sorted(((cnt, cid, name) for cid, c in by_cid.items() for name, cnt in c.items()), key=lambda x: (-x[0], x[1]))
            preset: dict[int, str] = {}
            for _, cid, name in votes:
                if cid not in preset and name not in preset.values():
                    preset[cid] = name

            conn.execute("UPDATE faces SET person_id = NULL")
            conn.execute("DELETE FROM people")
            cid_to_pid = _create_people(conn, res.centroids, preset)
            conn.executemany("UPDATE faces SET person_id = ? WHERE id = ?", [(cid_to_pid[c], f) for f, c in res.assignments.items() if c is not None])

        self.sync_pointers()
        return res.stats

    def rename_person(self, person_id: int, new_name: str) -> str:
        cleaned = _sanitize_name(new_name, fallback="")
        if not cleaned:
            raise ValueError("Name cannot be empty.")
        with self._connect() as conn:
            if conn.execute("SELECT 1 FROM people WHERE LOWER(name) = LOWER(?) AND id != ?", (cleaned, person_id)).fetchone():
                raise ValueError(f"A person named '{cleaned}' already exists.")
            if conn.execute("UPDATE people SET name = ? WHERE id = ?", (cleaned, person_id)).rowcount == 0:
                raise ValueError(f"Person {person_id} not found.")
        self.sync_pointers()
        return cleaned

    def merge_people(self, source_person_id: int, target_person_id: int) -> None:
        if source_person_id == target_person_id:
            return
        with self._connect() as conn:
            conn.execute("UPDATE faces SET person_id = ? WHERE person_id = ?", (target_person_id, source_person_id))
            conn.execute("DELETE FROM people WHERE id = ?", (source_person_id,))
        self.sync_pointers()

    def delete_photo(self, photo_id: int) -> None:
        with self._connect() as conn:
            row = conn.execute("SELECT stored_name FROM photos WHERE id = ?", (photo_id,)).fetchone()
            if not row:
                return
            thumbs = [r["thumb_name"] for r in conn.execute("SELECT thumb_name FROM faces WHERE photo_id = ?", (photo_id,))]
            conn.execute("DELETE FROM photos WHERE id = ?", (photo_id,))
            conn.execute("DELETE FROM people WHERE id NOT IN (SELECT DISTINCT person_id FROM faces WHERE person_id IS NOT NULL)")
        (self.originals_dir / row["stored_name"]).unlink(missing_ok=True)
        for t in thumbs:
            if t:
                (self.thumbs_dir / t).unlink(missing_ok=True)
        self.sync_pointers()

    def clear_vault(self) -> None:
        with self._connect() as conn:
            conn.executescript("DELETE FROM faces; DELETE FROM people; DELETE FROM photos;")
        for d in (self.originals_dir, self.people_dir, self.unsorted_dir, self.thumbs_dir):
            shutil.rmtree(d, ignore_errors=True)
            d.mkdir(parents=True, exist_ok=True)

    # --- Pointer Materialization & Verification ---

    def sync_pointers(self, link_mode: str | None = None) -> int:
        mode = link_mode or self.get_link_mode()
        for d in (self.people_dir, self.unsorted_dir):
            shutil.rmtree(d, ignore_errors=True)
            d.mkdir(parents=True, exist_ok=True)

        def _link(orig: Path, dest: Path) -> None:
            if mode == "hardlink":
                os.link(orig, dest)
            else:
                try:
                    os.symlink(os.path.relpath(orig, start=dest.parent), dest)
                except OSError:  # Windows without Developer Mode cannot create symlinks
                    os.link(orig, dest)

        pairs: list[tuple[Path, str]] = []  # (destination folder, stored file name)
        with self._connect() as conn:
            for p in conn.execute("SELECT id, name FROM people ORDER BY id").fetchall():
                pdir = self._person_dir(p["id"], p["name"])
                pdir.mkdir(parents=True, exist_ok=True)
                pairs += [(pdir, r["stored_name"]) for r in conn.execute(
                    "SELECT DISTINCT ph.stored_name FROM photos ph JOIN faces f ON f.photo_id = ph.id WHERE f.person_id = ?", (p["id"],))]
            pairs += [(self.unsorted_dir, r["stored_name"]) for r in conn.execute(f"SELECT stored_name FROM photos ph WHERE {UNSORTED_SQL}")]

        count = 0
        for folder, name in pairs:
            orig = self.originals_dir / name
            if orig.is_file():
                _link(orig, folder / name)
                count += 1
        return count

    def inspect_pointers(self, limit: int = 200) -> list[PointerRecord]:
        orig_inodes = {f.name: f.stat().st_ino for f in self.originals_dir.iterdir() if f.is_file()}
        records: list[PointerRecord] = []
        folders = [(f"people/{d.name}", d) for d in sorted(self.people_dir.iterdir()) if d.is_dir()] + [("unsorted", self.unsorted_dir)]
        for label, directory in folders:
            if not directory.is_dir():
                continue
            for entry in sorted(directory.iterdir()):
                if len(records) >= limit or entry.is_dir():
                    continue
                is_link = entry.is_symlink()
                target = entry.resolve() if is_link else entry
                valid = target.is_file()
                same = valid and orig_inodes.get(target.name) == target.stat().st_ino
                kind = "symlink" if is_link else ("hardlink" if same else "copy")
                target_str = os.readlink(entry) if is_link else f"originals/{entry.name}"
                records.append(PointerRecord(label, entry.name, str(entry.relative_to(self.vault_dir)), target_str, kind, valid, same))
        return records

    # --- Queries for UI ---

    def list_people(self) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT p.id, p.name, COUNT(DISTINCT f.photo_id) AS photo_count, COUNT(f.id) AS face_count,
                    (SELECT thumb_name FROM faces WHERE person_id = p.id ORDER BY is_sharp DESC, quality_score DESC, id ASC LIMIT 1) AS cover_thumb
                FROM people p LEFT JOIN faces f ON f.person_id = p.id
                GROUP BY p.id ORDER BY photo_count DESC, p.name ASC
                """
            ).fetchall()
        return [
            {**dict(r), "cover_thumb": self._thumb_path(r["cover_thumb"]), "folder_path": str(self._person_dir(r["id"], r["name"]))}
            for r in rows
        ]

    def get_person_photos(self, person_id: int) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT DISTINCT ph.id, ph.orig_name, ph.stored_name, ph.width, ph.height, ph.size_bytes, ph.enhanced,
                    (SELECT COUNT(DISTINCT person_id) FROM faces WHERE photo_id = ph.id AND person_id IS NOT NULL) AS linked_people_count
                FROM photos ph JOIN faces f ON f.photo_id = ph.id WHERE f.person_id = ? ORDER BY ph.id DESC
                """,
                (person_id,),
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["path"] = str(self.originals_dir / d["stored_name"])
                d["enhanced"] = bool(d["enhanced"])
                d["people_names"] = [
                    x["name"]
                    for x in conn.execute(
                        "SELECT DISTINCT p.name FROM faces f JOIN people p ON p.id = f.person_id WHERE f.photo_id = ? ORDER BY p.name",
                        (d["id"],),
                    )
                ]
                out.append(d)
        return out

    def get_unsorted_photos(self) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT ph.id, ph.orig_name, ph.stored_name, ph.width, ph.height, ph.size_bytes,
                    (SELECT COUNT(*) FROM faces f WHERE f.photo_id = ph.id) AS total_faces
                FROM photos ph WHERE {UNSORTED_SQL} ORDER BY ph.id DESC
                """
            ).fetchall()
        return [{**dict(r), "path": str(self.originals_dir / r["stored_name"])} for r in rows]

    def list_all_photos(self) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT ph.*, (SELECT COUNT(*) FROM faces f WHERE f.photo_id = ph.id) AS face_count FROM photos ph ORDER BY ph.id DESC"
            ).fetchall()
        return [{**dict(r), "path": str(self.originals_dir / r["stored_name"]), "enhanced": bool(r["enhanced"])} for r in rows]

    def get_photo_faces(self, photo_id: int) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT f.*, p.name AS person_name FROM faces f LEFT JOIN people p ON p.id = f.person_id WHERE f.photo_id = ? ORDER BY f.id",
                (photo_id,),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d.pop("embedding", None)
            d.update(
                person_name=d["person_name"] or "Unsorted",
                bbox=json.loads(d.pop("bbox_json")),
                landmarks_5=json.loads(d.pop("landmarks_json")),
                is_sharp=bool(d["is_sharp"]),
                local_enhanced=bool(d["local_enhanced"]),
                thumb_path=self._thumb_path(d["thumb_name"]),
            )
            out.append(d)
        return out

    def get_storage_stats(self) -> StorageStats:
        with self._connect() as conn:
            photo_n = int(conn.execute("SELECT COUNT(*) FROM photos").fetchone()[0])
            face_n = int(conn.execute("SELECT COUNT(*) FROM faces").fetchone()[0])
            people_n = int(conn.execute("SELECT COUNT(*) FROM people").fetchone()[0])
            orig_b = int(conn.execute("SELECT COALESCE(SUM(size_bytes), 0) FROM photos").fetchone()[0])
            people_b = int(
                conn.execute(
                    "SELECT COALESCE(SUM(ph.size_bytes), 0) FROM (SELECT DISTINCT photo_id, person_id FROM faces WHERE person_id IS NOT NULL) l JOIN photos ph ON ph.id = l.photo_id"
                ).fetchone()[0]
            )
            unsorted_n, unsorted_b = conn.execute(
                f"SELECT COUNT(*), COALESCE(SUM(size_bytes), 0) FROM photos ph WHERE {UNSORTED_SQL}"
            ).fetchone()

        naive_b = people_b + int(unsorted_b)
        saved_b = max(0, naive_b - orig_b)
        pct = (saved_b / naive_b * 100.0) if naive_b > 0 else 0.0
        ptrs = self.inspect_pointers(limit=100_000)
        broken = sum(not p.valid for p in ptrs)
        zero_dup = broken == 0 and all(p.same_inode for p in ptrs)
        return StorageStats(photo_n, face_n, people_n, int(unsorted_n), len(ptrs), orig_b, naive_b, saved_b, pct, self.get_link_mode(), broken, zero_dup)
