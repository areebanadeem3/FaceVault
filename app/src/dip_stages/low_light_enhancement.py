"""DIP Stage 1: Adaptive low-light restoration in YCrCb luminance space."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from src.settings import PipelineConfig


@dataclass(frozen=True)
class EnhancementResult:
    image_bgr: np.ndarray
    applied: bool
    mean_luma_before: float
    mean_luma_after: float
    median_luma_before: float
    p90_luma_before: float
    gamma_used: float


def build_gamma_lut(gamma: float) -> np.ndarray:
    """Build 256-level intensity lookup table T(r) = 255 * (r / 255)^gamma."""
    if gamma <= 0.0:
        raise ValueError(f"gamma must be positive, got {gamma}")
    levels = np.arange(256, dtype=np.float64) / 255.0
    return np.clip(np.rint(np.power(levels, gamma) * 255.0), 0, 255).astype(np.uint8)


def _adaptive_gamma(luma: float, target: float, lo: float, hi: float) -> float:
    clamped = float(np.clip(luma, 0.05, 0.95))
    return float(np.clip(np.log(target) / np.log(clamped), lo, hi))


def _apply_y_gamma_clahe(
    ycrcb: np.ndarray, gamma: float, clip_limit: float, grid: tuple[int, int]
) -> tuple[np.ndarray, float]:
    y, cr, cb = cv2.split(ycrcb)
    y_enh = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid).apply(
        build_gamma_lut(gamma)[y]
    )
    bgr = cv2.cvtColor(cv2.merge((y_enh, cr, cb)), cv2.COLOR_YCrCb2BGR)
    return bgr, float(np.mean(y_enh) / 255.0)


def adaptive_low_light_enhance(
    image_bgr: np.ndarray,
    config: PipelineConfig | None = None,
    force: bool = False,
) -> EnhancementResult:
    """Enhance underexposed photos on Y channel only; protects flash highlights via P90."""
    cfg = config or PipelineConfig()
    ycrcb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb)
    y_norm = ycrcb[:, :, 0].astype(np.float32) / 255.0
    mean_b = float(np.mean(y_norm))
    med_b = float(np.median(y_norm))
    p90_b = float(np.percentile(y_norm, 90))

    globally_dark = (
        mean_b < cfg.low_light_mean_threshold or med_b < cfg.low_light_median_threshold
    ) and p90_b < 0.72
    backlit_shadows = (
        not globally_dark
        and med_b < cfg.low_light_median_threshold * 0.85
        and p90_b >= 0.72
    )

    if not force and not globally_dark and not backlit_shadows:
        return EnhancementResult(image_bgr, False, mean_b, mean_b, med_b, p90_b, 1.0)

    if backlit_shadows and not force:
        gamma = _adaptive_gamma(med_b, 0.40, 0.72, 0.90)
        clip = 1.5
    else:
        gamma = _adaptive_gamma(mean_b, cfg.low_light_target_luma, cfg.gamma_min, cfg.gamma_max)
        clip = cfg.clahe_clip_limit

    enh_bgr, mean_a = _apply_y_gamma_clahe(ycrcb, gamma, clip, cfg.clahe_tile_grid)
    return EnhancementResult(enh_bgr, True, mean_b, mean_a, med_b, p90_b, gamma)


def enhance_dark_face_crop(
    aligned_bgr: np.ndarray,
    config: PipelineConfig | None = None,
) -> tuple[np.ndarray, bool]:
    """Rescue severely backlit individual faces inside otherwise well-lit group photos."""
    cfg = config or PipelineConfig()
    ycrcb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2YCrCb)
    mean_luma = float(np.mean(ycrcb[:, :, 0]) / 255.0)
    if mean_luma >= cfg.face_dark_luma_threshold:
        return aligned_bgr, False
    gamma = _adaptive_gamma(mean_luma, 0.45, 0.45, 0.85)
    enh_bgr, _ = _apply_y_gamma_clahe(ycrcb, gamma, 1.8, (4, 4))
    return enh_bgr, True
