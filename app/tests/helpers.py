"""Shared test helpers: random unit embeddings, JPEG bytes, and a deterministic stub pipeline."""

from __future__ import annotations

import cv2
import numpy as np

from src.dip_stages.blur_quality_gate import QualityResult
from src.dip_stages.face_alignment_umeyama import ARCFACE_DST_112, AlignmentResult
from src.dip_stages.low_light_enhancement import EnhancementResult
from src.pretrained_models.insightface_models import DetectedFace
from src.settings import PipelineConfig
from src.sorting_pipeline.photo_processor import PhotoAnalysisResult, ProcessedFace


def unit_vec(seed: int, dim: int = 512) -> np.ndarray:
    v = np.random.default_rng(seed).standard_normal(dim).astype(np.float32)
    return v / np.linalg.norm(v)


def noisy(base: np.ndarray, noise_scale: float, seed: int) -> np.ndarray:
    v = base + noise_scale * np.random.default_rng(seed).standard_normal(base.shape).astype(np.float32)
    return v / np.linalg.norm(v)


def jpg_bytes(seed: int | None = None, size: int = 128, value: int = 120) -> bytes:
    """Random-noise JPEG (seed given) or flat grey JPEG (seed None)."""
    img = (
        np.random.default_rng(seed).integers(0, 255, size=(size, size, 3), dtype=np.uint8)
        if seed is not None
        else np.full((size, size, 3), value, dtype=np.uint8)
    )
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


class StubPipeline:
    """Replaces FacePipeline: call i returns the faces listed in plan[i] as (embedding, is_sharp)."""

    def __init__(self, plan: dict[int, list[tuple[np.ndarray, bool]]]) -> None:
        self.config = PipelineConfig()
        self._plan = plan
        self._call = 0

    def analyze_image(self, image_bgr: np.ndarray, config_override=None) -> PhotoAnalysisResult:
        entries = self._plan.get(self._call, [])
        self._call += 1
        crop = cv2.resize(image_bgr, (112, 112))
        faces = [
            ProcessedFace(
                detection=DetectedFace(np.array([10, 10, 90, 90], np.float32), 0.95, ARCFACE_DST_112.astype(np.float32)),
                alignment=AlignmentResult(crop, np.eye(2, 3), rotation_deg=2.0, scale=1.0, rms_error_px=0.5),
                quality=QualityResult(
                    laplacian_variance=180.0 if sharp else 15.0,
                    inter_ocular_px=35.0,
                    quality_score=0.9 if sharp else 0.2,
                    is_sharp=sharp,
                ),
                embedding=emb.astype(np.float32),
                local_face_enhanced=False,
            )
            for emb, sharp in entries
        ]
        enh = EnhancementResult(image_bgr, False, 0.5, 0.5, 0.5, 0.7, 1.0)
        return PhotoAnalysisResult(image_bgr, enh, faces)
