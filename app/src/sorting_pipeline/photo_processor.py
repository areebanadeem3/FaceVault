"""End-to-end photo processor wiring custom DIP stages with InsightFace models."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from src.dip_stages.blur_quality_gate import QualityResult, assess_face_quality
from src.dip_stages.face_alignment_umeyama import AlignmentResult, align_face_umeyama, unaligned_crop
from src.dip_stages.low_light_enhancement import (
    EnhancementResult,
    adaptive_low_light_enhance,
    enhance_dark_face_crop,
)
from src.pretrained_models.insightface_models import DetectedFace, InsightFaceModels
from src.settings import DEFAULT_MODELS_DIR, PipelineConfig


def load_image_bgr_exif(path: Path) -> np.ndarray:
    """Load an image file respecting EXIF orientation, returning BGR uint8."""
    with Image.open(path) as img:
        rgb = np.asarray(ImageOps.exif_transpose(img).convert("RGB"), dtype=np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


@dataclass(frozen=True)
class ProcessedFace:
    detection: DetectedFace
    alignment: AlignmentResult
    quality: QualityResult
    embedding: np.ndarray
    local_face_enhanced: bool


@dataclass(frozen=True)
class PhotoAnalysisResult:
    original_bgr: np.ndarray
    enhancement: EnhancementResult
    faces: list[ProcessedFace]


class FacePipeline:
    """Orchestrates: Adaptive Low-Light -> SCRFD -> Umeyama SVD -> Blur Gate -> ArcFace."""

    def __init__(self, config: PipelineConfig | None = None, models_dir: Path | None = None) -> None:
        self.config = config or PipelineConfig()
        self.models = InsightFaceModels(
            models_dir=models_dir or DEFAULT_MODELS_DIR,
            det_input_size=self.config.det_input_size,
            det_score_threshold=self.config.det_score_threshold,
            use_flip_tta=self.config.use_flip_tta,
        )

    def analyze_image(
        self,
        image_bgr: np.ndarray,
        config_override: PipelineConfig | None = None,
        align: bool = True,
        low_light: bool = True,
    ) -> PhotoAnalysisResult:
        """Run the full pipeline. `align` / `low_light` switch DIP stages off for the ablation baseline."""
        cfg = config_override or self.config
        if low_light:
            enh = adaptive_low_light_enhance(image_bgr, config=cfg)
        else:
            enh = EnhancementResult(image_bgr, False, 0.0, 0.0, 0.0, 0.0, 1.0)
        work = enh.image_bgr

        faces: list[ProcessedFace] = []
        for det in self.models.detect_faces(work, score_threshold=cfg.det_score_threshold):
            if align:
                aln = align_face_umeyama(work, det.landmarks_5, cfg.aligned_size, det.bbox)
            else:
                aln = unaligned_crop(work, det.bbox, cfg.aligned_size)
            # Local rescue only when the whole photo was not already enhanced.
            emb_crop, local_enh = (
                enhance_dark_face_crop(aln.aligned_bgr, config=cfg)
                if low_light and not enh.applied
                else (aln.aligned_bgr, False)
            )
            qual = assess_face_quality(
                aln.aligned_bgr, det.landmarks_5, det.score, config=cfg, alignment_rms_px=aln.rms_error_px
            )
            emb = self.models.embed_face(emb_crop, use_flip_tta=cfg.use_flip_tta)
            faces.append(ProcessedFace(det, aln, qual, emb, local_enh))

        return PhotoAnalysisResult(image_bgr, enh, faces)
