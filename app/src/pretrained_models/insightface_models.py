"""Pretrained SCRFD (detection) and ArcFace (embedding) wrappers via InsightFace."""

from __future__ import annotations

import struct
import urllib.request
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import onnxruntime as ort
from insightface import model_zoo
from insightface.utils import storage

from src.settings import DEFAULT_MODELS_DIR


MODEL_FILES = ("det_10g.onnx", "w600k_r50.onnx")
MODELS_URL = storage.model_zoo_download_url("buffalo_l.zip")


def models_ready(models_dir: Path = DEFAULT_MODELS_DIR) -> bool:
    return all((models_dir / name).is_file() for name in MODEL_FILES)


def _get_range(start: int, end: int) -> bytes:
    """Fetch bytes [start, end] of the model zip (GitHub serves HTTP range requests)."""
    req = urllib.request.Request(MODELS_URL, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        if resp.status != 206:
            raise OSError("Model server ignored the byte-range request")
        return resp.read()


def _zip_entries() -> dict[str, tuple[int, int, int, int]]:
    """Read the zip's central directory: name -> (header offset, packed size, method, crc32)."""
    req = urllib.request.Request(MODELS_URL, method="HEAD")
    with urllib.request.urlopen(req, timeout=30) as resp:
        size = int(resp.headers["Content-Length"])
    tail = _get_range(max(0, size - 65536), size - 1)
    eocd = tail.rfind(b"PK\x05\x06")
    count, cd_size, cd_off = struct.unpack("<HII", tail[eocd + 10:eocd + 20])
    cd = _get_range(cd_off, cd_off + cd_size - 1)
    entries, pos = {}, 0
    for _ in range(count):
        method, _, _, crc, packed = struct.unpack("<HHHII", cd[pos + 10:pos + 24])
        name_len, extra_len, comment_len = struct.unpack("<HHH", cd[pos + 28:pos + 34])
        offset = struct.unpack("<I", cd[pos + 42:pos + 46])[0]
        entries[Path(cd[pos + 46:pos + 46 + name_len].decode()).name] = (offset, packed, method, crc)
        pos += 46 + name_len + extra_len + comment_len
    return entries


def download_models(
    progress: Callable[[int, int], None] | None = None,
    models_dir: Path = DEFAULT_MODELS_DIR,
    chunk_size: int = 1 << 16,
) -> None:
    """Download only the two needed models out of buffalo_l.zip, reporting (bytes_done, bytes_total)."""
    models_dir.mkdir(parents=True, exist_ok=True)
    entries = _zip_entries()
    total = sum(entries[name][1] for name in MODEL_FILES)
    done = 0
    for name in MODEL_FILES:
        offset, packed, method, crc = entries[name]
        name_len, extra_len = struct.unpack("<HH", _get_range(offset + 26, offset + 29))
        start = offset + 30 + name_len + extra_len
        req = urllib.request.Request(MODELS_URL, headers={"Range": f"bytes={start}-{start + packed - 1}"})
        unpack = zlib.decompressobj(-15) if method == 8 else None
        part, checksum = models_dir / f"{name}.part", 0
        with urllib.request.urlopen(req, timeout=60) as resp, part.open("wb") as out:
            while chunk := resp.read(chunk_size):
                data = unpack.decompress(chunk) if unpack else chunk
                out.write(data)
                checksum = zlib.crc32(data, checksum)
                done += len(chunk)
                if progress:
                    progress(done, total)
        if checksum != crc:
            part.unlink()
            raise OSError(f"{name} download was incomplete; reload to retry")
        part.replace(models_dir / name)


@dataclass(frozen=True)
class DetectedFace:
    bbox: np.ndarray        # (4,) float32 [x1, y1, x2, y2]
    score: float
    landmarks_5: np.ndarray # (5, 2) float32 [left_eye, right_eye, nose, left_mouth, right_mouth]


class InsightFaceModels:
    """Thin wrapper around InsightFace SCRFD + ArcFace with close-up padding & Flip TTA."""

    def __init__(
        self,
        models_dir: Path | None = None,
        det_input_size: tuple[int, int] = (640, 640),
        det_score_threshold: float = 0.50,
        use_flip_tta: bool = True,
    ) -> None:
        self.models_dir = Path(models_dir) if models_dir is not None else DEFAULT_MODELS_DIR
        self.det_score_threshold = det_score_threshold
        self.use_flip_tta = use_flip_tta

        det_path = self.models_dir / "det_10g.onnx"
        rec_path = self.models_dir / "w600k_r50.onnx"
        if not models_ready(self.models_dir):
            download_models(models_dir=self.models_dir)

        has_cuda = "CUDAExecutionProvider" in ort.get_available_providers()
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if has_cuda else ["CPUExecutionProvider"]
        ctx_id = 0 if has_cuda else -1

        self.detector = model_zoo.get_model(str(det_path), providers=providers)
        self.detector.prepare(ctx_id=ctx_id, input_size=det_input_size, det_thresh=det_score_threshold)

        self.embedder = model_zoo.get_model(str(rec_path), providers=providers)
        self.embedder.prepare(ctx_id=ctx_id)

    def _run_det(self, image_bgr: np.ndarray, thresh: float) -> list[DetectedFace]:
        bboxes, kpss = self.detector.detect(image_bgr, det_thresh=thresh)
        if bboxes is None or len(bboxes) == 0:
            return []
        h, w = image_bgr.shape[:2]
        faces = [
            DetectedFace(
                bbox=np.array([np.clip(b[0], 0, w - 1), np.clip(b[1], 0, h - 1), np.clip(b[2], 0, w - 1), np.clip(b[3], 0, h - 1)], dtype=np.float32),
                score=float(b[4]),
                landmarks_5=np.asarray(k, dtype=np.float32),
            )
            for b, k in zip(bboxes, kpss)
        ]
        faces.sort(key=lambda f: (float(f.bbox[0]), float(f.bbox[1])))
        return faces

    def detect_faces(self, image_bgr: np.ndarray, score_threshold: float | None = None) -> list[DetectedFace]:
        """Detect faces + 5 landmarks, with border-padded fallback for tight close-ups."""
        thresh = self.det_score_threshold if score_threshold is None else score_threshold
        faces = self._run_det(image_bgr, thresh)
        if faces:
            return faces

        h, w = image_bgr.shape[:2]
        py, px = max(32, int(round(h * 0.45))), max(32, int(round(w * 0.45)))
        padded = cv2.copyMakeBorder(image_bgr, py, py, px, px, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        off_b = np.array([px, py, px, py], dtype=np.float32)
        off_k = np.array([px, py], dtype=np.float32)
        out: list[DetectedFace] = []
        for f in self._run_det(padded, thresh):
            b = np.clip(f.bbox - off_b, [0, 0, 0, 0], [w - 1, h - 1, w - 1, h - 1]).astype(np.float32)
            if (b[2] - b[0]) >= 4.0 and (b[3] - b[1]) >= 4.0:
                k = np.clip(f.landmarks_5 - off_k, [0, 0], [w - 1, h - 1]).astype(np.float32)
                out.append(DetectedFace(b, f.score, k))
        return out

    @staticmethod
    def _l2(vec: np.ndarray) -> np.ndarray:
        v = np.asarray(vec, dtype=np.float32).reshape(-1)
        n = float(np.linalg.norm(v))
        return v / n if n > 1e-12 else v

    def embed_face(self, aligned_bgr: np.ndarray, use_flip_tta: bool | None = None) -> np.ndarray:
        """Extract 512-D L2-normalized ArcFace embedding with optional horizontal Flip TTA."""
        e1 = self._l2(self.embedder.get_feat(aligned_bgr))
        do_tta = self.use_flip_tta if use_flip_tta is None else use_flip_tta
        if not do_tta:
            return e1
        e2 = self._l2(self.embedder.get_feat(cv2.flip(aligned_bgr, 1)))
        return self._l2(e1 + e2)
