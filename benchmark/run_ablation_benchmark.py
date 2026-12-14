"""DIP ablation benchmark on a labelled solo + group dataset (manifest.json).

Each row adds one stage to the previous row, so its effect can be read off directly:
alignment, low-light enhancement, flip TTA, the two-pass quality gate, and Must-Not-Link.
Reports photo-level precision / recall / F1 / exact match, solo B-Cubed F1, spurious
("junk") folders, and the storage saved by the link-based vault.

Usage (from the repository root):
    python benchmark/run_ablation_benchmark.py demo_photos --save-dir benchmark/results
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

APP_DIR = Path(__file__).resolve().parent.parent / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from src.settings import PipelineConfig
from src.sorting_pipeline.face_clustering import FaceNode, cluster_faces
from src.sorting_pipeline.photo_processor import FacePipeline, load_image_bgr_exif
from src.sorting_pipeline.pointer_vault import VaultManager

# (row name, low_light, align, flip_tta, quality_gate, must_not_link)
VARIANTS = [
    ("Before DIP (Pretrained Only · Raw BBox)", False, False, False, False, False),
    ("+ Umeyama 5-Point SVD Alignment", False, True, False, False, False),
    ("+ Adaptive Low-Light (YCrCb Gamma+CLAHE)", True, True, False, False, False),
    ("+ Flip TTA", True, True, True, False, False),
    ("+ Two-Pass Quality Gate", True, True, True, True, False),
    ("+ Must-Not-Link (Full Pipeline)", True, True, True, True, True),
]


def compute_bcubed(truth: dict[int, str], pred: dict[int, int | None]) -> tuple[float, float, float]:
    """B-Cubed precision, recall and F1; an unassigned face counts as its own singleton cluster."""
    if not truth:
        return 0.0, 0.0, 0.0
    by_t: dict[str, set[int]] = {}
    by_p: dict[int, set[int]] = {}
    for fid, lbl in truth.items():
        by_t.setdefault(lbl, set()).add(fid)
        if pred.get(fid) is not None:
            by_p.setdefault(pred[fid], set()).add(fid)  # type: ignore[index]

    precs, recs = [], []
    for fid, lbl in truth.items():
        t_set = by_t[lbl]
        cid = pred.get(fid)
        if cid is None:
            precs.append(1.0)
            recs.append(1.0 / len(t_set))
        else:
            p_set = by_p[cid]
            ov = len(t_set & p_set)
            precs.append(ov / len(p_set))
            recs.append(ov / len(t_set))

    p, r = float(np.mean(precs)), float(np.mean(recs))
    f1 = (2 * p * r / (p + r)) if (p + r) else 0.0
    return p, r, f1


def _score_photo_multilabel(
    photos_meta: list[tuple[int, dict]],
    nodes: list[FaceNode],
    assignments: dict[int, int | None],
    cluster_to_gt: dict[int, str],
    subset: str = "all",
) -> dict:
    by_pid: dict[int, set[str]] = {}
    for n in nodes:
        cid = assignments.get(n.face_id)
        if cid is not None and cid in cluster_to_gt:
            by_pid.setdefault(n.photo_id, set()).add(cluster_to_gt[cid])

    tp = fp = fn = exact = count = 0
    for pid, meta in photos_meta:
        if subset != "all" and meta["type"] != subset:
            continue
        count += 1
        gt = set(meta["people"])
        pr = by_pid.get(pid, set())
        tp += len(gt & pr)
        fp += len(pr - gt)
        fn += len(gt - pr)
        exact += int(gt == pr)

    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return {
        "photos": count,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "exact_match": exact,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def _extract_faces(pipe: FacePipeline, loaded: list, cfg: PipelineConfig, low_light: bool, align: bool) -> tuple[list[FaceNode], dict[int, str], int, int]:
    """Run detection + (optional) DIP + embedding on every photo; return nodes, solo ground truth and stage counts."""
    nodes: list[FaceNode] = []
    solo_truth: dict[int, str] = {}
    ll_triggered = local_rescued = 0
    for pid, item, bgr in loaded:
        res = pipe.analyze_image(bgr, config_override=cfg, align=align, low_light=low_light)
        ll_triggered += int(res.enhancement.applied)
        for f in res.faces:
            fid = len(nodes) + 1
            local_rescued += int(f.local_face_enhanced)
            nodes.append(FaceNode(fid, pid, f.embedding, f.quality.quality_score, f.quality.is_sharp))
            if item["type"] == "solo":
                solo_truth[fid] = item["people"][0]
    return nodes, solo_truth, ll_triggered, local_rescued


def run_manifest_benchmark(dataset_dir: Path, config: PipelineConfig | None = None) -> dict:
    """Evaluate each ablation row on a solo + group dataset described by manifest.json."""
    cfg = config or PipelineConfig()
    dataset_dir = Path(dataset_dir)
    manifest = json.loads((dataset_dir / "manifest.json").read_text())
    true_people = len(manifest["people"])
    pipe = FacePipeline(config=cfg)

    loaded = [(i + 1, item, load_image_bgr_exif(dataset_dir / item["file"])) for i, item in enumerate(manifest["photos"])]
    photos_meta = [(pid, item) for pid, item, _ in loaded]
    meta_by_pid = dict(photos_meta)

    cache: dict[tuple[bool, bool, bool], tuple] = {}  # embeddings depend only on (low_light, align, tta)
    stage_results: list[dict] = []
    for name, use_ll, use_align, use_tta, use_gate, use_mnl in VARIANTS:
        key = (use_ll, use_align, use_tta)
        if key not in cache:
            cache[key] = _extract_faces(pipe, loaded, replace(cfg, use_flip_tta=use_tta), use_ll, use_align)
        nodes, solo_truth, ll_triggered, local_rescued = cache[key]

        clust = cluster_faces(
            nodes,
            merge_threshold=cfg.cluster_merge_threshold,
            blurry_assign_threshold=cfg.blurry_assign_threshold,
            enforce_must_not_link=use_mnl,
            use_quality_gating=use_gate,
        )

        # Map each folder to a true identity by majority vote of its solo faces.
        solo_votes: dict[int, Counter] = {}
        for n in nodes:
            cid = clust.assignments[n.face_id]
            if cid is not None and meta_by_pid[n.photo_id]["type"] == "solo":
                solo_votes.setdefault(cid, Counter())[meta_by_pid[n.photo_id]["people"][0]] += 1
        cluster_to_gt = {cid: cnt.most_common(1)[0][0] for cid, cnt in solo_votes.items()}
        bc_p, bc_r, bc_f1 = compute_bcubed(solo_truth, clust.assignments)

        stage_results.append(
            {
                "stage": name,
                "faces_detected": len(nodes),
                "true_people": true_people,
                "folders_created": clust.stats.clusters_created,
                "junk_folders": max(0, clust.stats.clusters_created - true_people),
                "impure_folders": sum(len(cnt) > 1 for cnt in solo_votes.values()),
                "unsorted_faces": clust.stats.unsorted_faces,
                "must_not_link_blocks": clust.stats.must_not_link_blocks,
                "low_light_triggered": ll_triggered,
                "local_backlit_rescued": local_rescued,
                "sharp_faces": clust.stats.sharp_faces,
                "blurry_or_profile_faces": clust.stats.blurry_faces,
                "solo_bcubed": {"precision": round(bc_p, 4), "recall": round(bc_r, 4), "f1": round(bc_f1, 4)},
                **{
                    label: _score_photo_multilabel(photos_meta, nodes, clust.assignments, cluster_to_gt, subset)
                    for label, subset in (("solo", "solo"), ("group", "group"), ("combined", "all"))
                },
            }
        )

    # Storage savings of the real vault on the same photos.
    with tempfile.TemporaryDirectory(prefix="fv_bench_vault_") as tmp:
        vault = VaultManager(Path(tmp) / "vault")
        items = [(Path(item["file"]).name, (dataset_dir / item["file"]).read_bytes()) for item in manifest["photos"]]
        vault.ingest_items(items, pipeline=pipe, config=cfg)
        st = vault.get_storage_stats()
        storage_summary = {
            "photos": st.photo_count,
            "people_folders": st.people_count,
            "junk_folders": max(0, st.people_count - true_people),
            "unsorted_photos": st.unsorted_photo_count,
            "total_pointers": st.total_pointers,
            "originals_bytes": st.originals_bytes,
            "naive_copy_bytes": st.naive_copy_bytes,
            "saved_bytes": st.saved_bytes,
            "savings_pct": round(st.savings_pct, 2),
            "broken_pointers": st.broken_pointers,
            "zero_duplicate_verified": st.zero_duplicate_verified,
        }

    return {
        "dataset": {k: manifest[k] for k in ("people", "solo_count", "group_count", "total_count")},
        "config": {
            k: getattr(cfg, k)
            for k in ("cluster_merge_threshold", "blurry_assign_threshold", "blur_laplacian_threshold", "min_core_det_score", "max_core_rms_px")
        },
        "stages": stage_results,
        "vault_storage": storage_summary,
    }


def format_markdown_report(data: dict) -> str:
    lines = [
        "# FaceVault Ablation & Classification Benchmark",
        "",
        f"Dataset: **{data['dataset']['total_count']} photos** "
        f"({data['dataset']['solo_count']} solo + {data['dataset']['group_count']} group, "
        f"{len(data['dataset']['people'])} identities).",
        "",
        "## Combined Metrics & Junk Folder Reduction",
        "",
        f"| Pipeline Stage | Faces | Folders (True={len(data['dataset']['people'])}) | Junk Folders | Impure | Unsorted Faces | MNL Blocks | Precision | Recall | F1 | Exact Match |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in data["stages"]:
        c = s["combined"]
        lines.append(
            f"| {s['stage']} | {s['faces_detected']} | {s['folders_created']} | "
            f"**{s['junk_folders']}** | {s['impure_folders']} | {s['unsorted_faces']} | {s['must_not_link_blocks']} | {c['precision']:.4f} | "
            f"{c['recall']:.4f} | **{c['f1']:.4f}** | {c['exact_match']}/{c['photos']} |"
        )

    lines += [
        "",
        "## Solo vs. Non-Solo Breakdown (Before DIP vs. After All DIP Filters)",
        "",
        "| Stage | Solo B-Cubed F1 | Solo Exact | Group Precision | Group Recall | Group F1 | Group Exact |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in (data["stages"][0], data["stages"][-1]):
        so, gr, bc = s["solo"], s["group"], s["solo_bcubed"]
        lines.append(
            f"| {s['stage']} | {bc['f1']:.4f} | {so['exact_match']}/{so['photos']} | "
            f"{gr['precision']:.4f} | {gr['recall']:.4f} | {gr['f1']:.4f} | {gr['exact_match']}/{gr['photos']} |"
        )

    vs = data["vault_storage"]
    lines += [
        "",
        "## Zero-Duplication Pointer Storage",
        "",
        f"- **Originals stored once:** `{vs['originals_bytes'] / (1024*1024):.2f} MB` ({vs['photos']} files)",
        f"- **Equivalent copied storage:** `{vs['naive_copy_bytes'] / (1024*1024):.2f} MB` ({vs['total_pointers']} pointers across {vs['people_folders']} folders)",
        f"- **Storage saved:** **`{vs['saved_bytes'] / (1024*1024):.2f} MB` ({vs['savings_pct']:.1f}%)**",
        f"- **Pointer integrity:** `{vs['broken_pointers']}` broken links · Zero-copy verified: `{vs['zero_duplicate_verified']}`",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FaceVault DIP ablation benchmark.")
    parser.add_argument("dataset", type=Path, help="Dataset dir containing manifest.json")
    parser.add_argument("--save-dir", type=Path, default=None, help="Optional dir to save JSON + MD results")
    args = parser.parse_args()

    data = run_manifest_benchmark(args.dataset)
    md = format_markdown_report(data)
    print(md)

    if args.save_dir is not None:
        args.save_dir.mkdir(parents=True, exist_ok=True)
        (args.save_dir / "benchmark_results.json").write_text(json.dumps(data, indent=2))
        (args.save_dir / "benchmark_summary.md").write_text(md)


if __name__ == "__main__":
    main()
