"""DIP Stage 2: 5-point Umeyama SVD similarity alignment (from scratch in NumPy)."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

ARCFACE_DST_112 = np.array(
    [
        [38.2946, 51.6963],  # Left eye
        [73.5318, 51.5014],  # Right eye
        [56.0252, 71.7366],  # Nose tip
        [41.5493, 92.3655],  # Left mouth
        [70.7299, 92.2041],  # Right mouth
    ],
    dtype=np.float64,
)


@dataclass(frozen=True)
class AlignmentResult:
    aligned_bgr: np.ndarray
    matrix: np.ndarray
    rotation_deg: float
    scale: float
    rms_error_px: float
    used_fallback: bool = False


def estimate_umeyama_similarity(
    src_points: np.ndarray,
    dst_points: np.ndarray,
) -> tuple[np.ndarray, float, float, float]:
    """Closed-form least-squares 2D similarity transform via Umeyama (1991) SVD."""
    src = np.asarray(src_points, dtype=np.float64)
    dst = np.asarray(dst_points, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2 or src.shape[0] < 2:
        raise ValueError(f"Expected matching (N, 2) arrays, got {src.shape} vs {dst.shape}")

    n = src.shape[0]
    src_mean, dst_mean = src.mean(axis=0), dst.mean(axis=0)
    src_c, dst_c = src - src_mean, dst - dst_mean

    src_var = float(np.sum(src_c ** 2) / n)
    if src_var < 1e-8:
        raise ValueError("Degenerate landmarks with near-zero variance.")

    u, s_vals, vt = np.linalg.svd((dst_c.T @ src_c) / n)
    sign = np.array([1.0, -1.0 if np.linalg.det(u) * np.linalg.det(vt) < 0 else 1.0])
    rot = u @ np.diag(sign) @ vt
    scale = float(np.sum(s_vals * sign) / src_var)
    if scale <= 1e-6:
        raise ValueError("Degenerate similarity scale.")

    trans = dst_mean - scale * (rot @ src_mean)
    mat = np.hstack([scale * rot, trans.reshape(2, 1)])
    rms = float(np.sqrt(np.mean(np.sum(((src @ (scale * rot).T + trans) - dst) ** 2, axis=1))))
    angle = float(np.degrees(np.arctan2(rot[1, 0], rot[0, 0])))
    return mat, scale, angle, rms


def _warp_face(image_bgr: np.ndarray, matrix: np.ndarray, scale: float, size: int) -> np.ndarray:
    """Warp face with Nyquist Gaussian anti-aliasing when downsampling > 2x (scale < 0.5)."""
    if scale < 0.5:
        inv = cv2.invertAffineTransform(matrix.astype(np.float64))
        corners = np.array([[0, 0, 1], [size, 0, 1], [size, size, 1], [0, size, 1]], dtype=np.float64) @ inv.T
        h, w = image_bgr.shape[:2]
        sigma = float(np.clip(0.30 / scale, 0.5, 4.0))
        pad = int(np.ceil(3.0 * sigma)) + 2
        x1, y1 = max(0, int(np.floor(corners[:, 0].min())) - pad), max(0, int(np.floor(corners[:, 1].min())) - pad)
        x2, y2 = min(w, int(np.ceil(corners[:, 0].max())) + pad), min(h, int(np.ceil(corners[:, 1].max())) + pad)
        if x2 - x1 >= 4 and y2 - y1 >= 4:
            roi = cv2.GaussianBlur(image_bgr[y1:y2, x1:x2], (0, 0), sigmaX=sigma, sigmaY=sigma)
            shifted = matrix.copy()
            shifted[:, 2] = matrix[:, :2] @ np.array([x1, y1], dtype=np.float64) + matrix[:, 2]
            return cv2.warpAffine(roi, shifted.astype(np.float32), (size, size), flags=cv2.INTER_LINEAR)
    return cv2.warpAffine(image_bgr, matrix.astype(np.float32), (size, size), flags=cv2.INTER_LINEAR)


def crop_to_bbox(image_bgr: np.ndarray, bbox: np.ndarray | None, size: int) -> np.ndarray:
    """Crop an axis-aligned box (whole image if None) and resize it to size x size."""
    crop = image_bgr
    if bbox is not None:
        h, w = image_bgr.shape[:2]
        x1, y1, x2, y2 = [int(round(v)) for v in bbox]
        crop = image_bgr[max(0, y1) : min(h, max(y1 + 1, y2)), max(0, x1) : min(w, max(x1 + 1, x2))]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


def unaligned_crop(image_bgr: np.ndarray, bbox: np.ndarray | None, size: int = 112) -> AlignmentResult:
    """Baseline without alignment: plain bounding-box crop (also the fallback for degenerate landmarks)."""
    return AlignmentResult(crop_to_bbox(image_bgr, bbox, size), np.eye(2, 3, dtype=np.float64), 0.0, 1.0, 0.0, True)


def align_face_umeyama(
    image_bgr: np.ndarray,
    landmarks_5: np.ndarray,
    output_size: int = 112,
    fallback_bbox: np.ndarray | None = None,
) -> AlignmentResult:
    """Align a detected face into the canonical ArcFace frame using Umeyama SVD."""
    dst = ARCFACE_DST_112 * (output_size / 112.0)
    try:
        mat, scale, angle, rms = estimate_umeyama_similarity(landmarks_5, dst)
        return AlignmentResult(_warp_face(image_bgr, mat, scale, output_size), mat, angle, scale, rms)
    except ValueError:
        return unaligned_crop(image_bgr, fallback_bbox, output_size)
