"""Central paths, 4-color palette, and tunable pipeline thresholds."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_VAULT_DIR = PROJECT_ROOT / "vault"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models" / "buffalo_l"

# Strict 4-color design system (Beige, Black, Brown, White)
PALETTE = {
    "beige": "#F3ECE1",
    "black": "#1A1715",
    "brown": "#6B4C3B",
    "white": "#FFFFFF",
}
SUPPORTED_IMAGE_EXTENSIONS = frozenset(
    {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
)


@dataclass(frozen=True)
class PipelineConfig:
    """Parameters for DIP preprocessing, detection, and constrained clustering."""

    # DIP 1: Adaptive Low-Light Enhancement (YCrCb Gamma + CLAHE)
    low_light_mean_threshold: float = 0.38
    low_light_median_threshold: float = 0.32
    low_light_target_luma: float = 0.50
    gamma_min: float = 0.42
    gamma_max: float = 0.88
    clahe_clip_limit: float = 2.0
    clahe_tile_grid: tuple[int, int] = (8, 8)
    face_dark_luma_threshold: float = 0.28

    # Detection & Alignment
    det_input_size: tuple[int, int] = (640, 640)
    det_score_threshold: float = 0.50
    aligned_size: int = 112

    # DIP 3: Laplacian Blur & Pose Gate + Embeddings
    blur_laplacian_threshold: float = 55.0
    min_inter_ocular_px: float = 16.0
    min_core_det_score: float = 0.65
    max_core_rms_px: float = 9.0
    use_flip_tta: bool = True

    # Two-Pass Constrained Clustering
    cluster_merge_threshold: float = 0.40
    blurry_assign_threshold: float = 0.35
    incremental_match_threshold: float = 0.40
