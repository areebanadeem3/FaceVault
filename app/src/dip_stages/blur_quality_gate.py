"""DIP Stage 3: Pure-NumPy discrete 2D Laplacian variance blur gate & quality weight."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.settings import PipelineConfig


@dataclass(frozen=True)
class QualityResult:
    laplacian_variance: float
    inter_ocular_px: float
    quality_score: float  # Weight in [0.1, 1.0] for cluster centroids
    is_sharp: bool


def compute_laplacian_variance(image_bgr: np.ndarray, margin_ratio: float = 0.14) -> float:
    """Compute interior variance of the 4-neighbor 2D Laplacian kernel [[0,1,0],[1,-4,1],[0,1,0]]."""
    gray = (
        0.114 * image_bgr[:, :, 0].astype(np.float64)
        + 0.587 * image_bgr[:, :, 1].astype(np.float64)
        + 0.299 * image_bgr[:, :, 2].astype(np.float64)
    )
    h, w = gray.shape
    my, mx = int(round(h * margin_ratio)), int(round(w * margin_ratio))
    roi = gray[my : h - my, mx : w - mx] if (h - 2 * my >= 5 and w - 2 * mx >= 5) else gray
    lap = roi[:-2, 1:-1] + roi[2:, 1:-1] + roi[1:-1, :-2] + roi[1:-1, 2:] - 4.0 * roi[1:-1, 1:-1]
    return float(np.var(lap))


def is_core_face(lap_var: float, iod_px: float, det_score: float, rms_px: float, cfg: PipelineConfig) -> bool:
    """A face is eligible for Pass-1 clustering only if it is sharp, large, confidently detected and well aligned."""
    return (
        lap_var >= cfg.blur_laplacian_threshold
        and iod_px >= cfg.min_inter_ocular_px
        and det_score >= cfg.min_core_det_score
        and rms_px <= cfg.max_core_rms_px
    )


def assess_face_quality(
    aligned_bgr: np.ndarray,
    landmarks_5: np.ndarray,
    det_score: float,
    config: PipelineConfig | None = None,
    alignment_rms_px: float = 0.0,
) -> QualityResult:
    """Classify sharp frontal core faces vs. Pass-2 faces and compute quality weight Q in [0.1, 1.0]."""
    cfg = config or PipelineConfig()
    lap_var = compute_laplacian_variance(aligned_bgr)
    iod_px = float(np.linalg.norm(np.asarray(landmarks_5[1], float) - np.asarray(landmarks_5[0], float)))

    s_norm = float(np.clip(lap_var / (cfg.blur_laplacian_threshold * 3.0), 0.0, 1.0))
    i_norm = float(np.clip(iod_px / 64.0, 0.0, 1.0))
    d_norm = float(np.clip((det_score - 0.3) / 0.65, 0.0, 1.0))
    p_norm = float(np.clip(1.0 - alignment_rms_px / (cfg.max_core_rms_px * 1.5), 0.0, 1.0))
    q = float(np.clip(0.1 + 0.9 * (0.40 * s_norm + 0.25 * i_norm + 0.20 * d_norm + 0.15 * p_norm), 0.1, 1.0))
    return QualityResult(lap_var, iod_px, q, is_core_face(lap_var, iod_px, det_score, alignment_rms_px, cfg))
