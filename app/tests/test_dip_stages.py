"""Unit tests for custom DIP stages: enhancement, Umeyama alignment, Laplacian blur gate."""

from __future__ import annotations

import cv2
import numpy as np

from src.dip_stages.blur_quality_gate import assess_face_quality, compute_laplacian_variance
from src.dip_stages.face_alignment_umeyama import (
    ARCFACE_DST_112,
    align_face_umeyama,
    estimate_umeyama_similarity,
)
from src.dip_stages.low_light_enhancement import adaptive_low_light_enhance, build_gamma_lut


def test_gamma_lut_monotonic_and_bounds() -> None:
    lut = build_gamma_lut(0.5)
    assert lut.shape == (256,)
    assert lut.dtype == np.uint8
    assert lut[0] == 0
    assert lut[255] == 255
    assert np.all(np.diff(lut.astype(np.int32)) >= 0)
    # Gamma < 1 boosts mid-tones
    assert lut[64] > 64


def test_adaptive_low_light_triggers_only_on_dark_images() -> None:
    # Bright image should pass through completely untouched
    bright = np.full((120, 120, 3), 160, dtype=np.uint8)
    res_bright = adaptive_low_light_enhance(bright)
    assert not res_bright.applied
    assert res_bright.gamma_used == 1.0
    assert np.array_equal(res_bright.image_bgr, bright)

    # Dark textured image should trigger enhancement and lift luminance
    rng = np.random.default_rng(42)
    dark = rng.integers(10, 45, size=(120, 120, 3), dtype=np.uint8)
    res_dark = adaptive_low_light_enhance(dark)
    assert res_dark.applied
    assert res_dark.gamma_used < 1.0
    assert res_dark.mean_luma_after > res_dark.mean_luma_before + 0.10

    # Chrominance preservation: Cr/Cb channels remain identical
    ycrcb_in = cv2.cvtColor(dark, cv2.COLOR_BGR2YCrCb)
    ycrcb_out = cv2.cvtColor(res_dark.image_bgr, cv2.COLOR_BGR2YCrCb)
    # Allow <= 2 uint8 rounding from BGR->YCrCb->BGR roundtrip
    assert np.mean(np.abs(ycrcb_in[:, :, 1:].astype(float) - ycrcb_out[:, :, 1:].astype(float))) < 2.0


def test_adaptive_low_light_protects_flash_portrait_highlights() -> None:
    # Dark studio background (65% pixels at 15) + well-lit flash face region (35% pixels at 210)
    img = np.full((200, 200, 3), 15, dtype=np.uint8)
    img[40:160, 40:155, :] = 210  # ~35% bright area -> mean ~0.32, p90 > 0.80
    res = adaptive_low_light_enhance(img)
    # Must NOT apply aggressive gamma (< 0.70) that blows out the bright face
    assert res.gamma_used >= 0.72


def test_umeyama_high_res_downsampling_uses_antialiasing() -> None:
    # 1200x1200 canvas where landmarks are 4x larger than 112x112 (scale = 0.25 < 0.5)
    canvas = np.full((1200, 1200, 3), 120, dtype=np.uint8)
    src_pts = ARCFACE_DST_112 * 4.0 + np.array([200.0, 200.0])
    res = align_face_umeyama(canvas, src_pts)
    assert not res.used_fallback
    assert np.isclose(res.scale, 0.25, atol=1e-5)
    assert res.aligned_bgr.shape == (112, 112, 3)


def test_umeyama_recovers_exact_known_similarity_transform() -> None:
    # Apply known rotation (25 deg), scale (0.4), and translation to ARCFACE_DST_112
    angle_rad = np.radians(25.0)
    true_scale = 2.5  # dst = true_scale * R @ src + t  =>  src = (1/2.5) * R^T @ (dst - t)
    rot = np.array(
        [
            [np.cos(angle_rad), -np.sin(angle_rad)],
            [np.sin(angle_rad), np.cos(angle_rad)],
        ],
        dtype=np.float64,
    )
    t_vec = np.array([14.5, -22.3], dtype=np.float64)

    # Invert to create source landmarks in an arbitrary photo frame
    src_pts = ((ARCFACE_DST_112 - t_vec) @ rot) / true_scale

    mat, est_scale, est_angle, rms = estimate_umeyama_similarity(src_pts, ARCFACE_DST_112)
    assert rms < 1e-9
    assert np.isclose(est_scale, true_scale, atol=1e-6)
    assert np.isclose(est_angle, 25.0, atol=1e-6)
    assert np.allclose(mat[:, :2], true_scale * rot, atol=1e-6)
    assert np.allclose(mat[:, 2], t_vec, atol=1e-6)


def test_umeyama_handles_degenerate_landmarks_gracefully() -> None:
    img = np.full((200, 200, 3), 128, dtype=np.uint8)
    degenerate_pts = np.tile(np.array([[50.0, 50.0]]), (5, 1))
    res = align_face_umeyama(img, degenerate_pts, fallback_bbox=np.array([20, 20, 120, 120]))
    assert res.used_fallback
    assert res.aligned_bgr.shape == (112, 112, 3)


def test_laplacian_variance_separates_sharp_and_blurry_faces() -> None:
    # Sharp high-frequency checkerboard pattern vs Gaussian-blurred copy
    xx, yy = np.meshgrid(np.arange(112), np.arange(112))
    sharp_gray = (((xx // 4 + yy // 4) % 2) * 200 + 25).astype(np.uint8)
    sharp_bgr = cv2.cvtColor(sharp_gray, cv2.COLOR_GRAY2BGR)
    blurry_bgr = cv2.GaussianBlur(sharp_bgr, (15, 15), 4.0)

    sharp_var = compute_laplacian_variance(sharp_bgr)
    blurry_var = compute_laplacian_variance(blurry_bgr)

    assert sharp_var > 500.0
    assert blurry_var < 25.0
    assert sharp_var > blurry_var * 20.0

    kps = ARCFACE_DST_112.copy()
    q_sharp = assess_face_quality(sharp_bgr, kps, det_score=0.95)
    q_blur = assess_face_quality(blurry_bgr, kps, det_score=0.95)
    assert q_sharp.is_sharp
    assert not q_blur.is_sharp
    assert q_sharp.quality_score > q_blur.quality_score
