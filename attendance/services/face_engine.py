"""Face detection + recognition engine.

The engine has two modes:
- ``insightface_buffalo_l`` (recommended): RetinaFace detection + ArcFace embeddings
- ``opencv_lbph`` (fallback): Haar cascade detection + LBPH recognizer

This module is framework independent so it can be used both by the Django app
and by the command-line scripts in ``scripts/``.
"""
import json
import os
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass
class DetectedFace:
    box: tuple[int, int, int, int]  # x, y, w, h
    embedding: Optional[np.ndarray]
    crop: np.ndarray
    score: float = 1.0


class FaceEngine:
    """
    Face detection + recognition engine with two modes:
    - insightface_buffalo_l (recommended): RetinaFace detection + ArcFace embeddings
    - opencv_lbph (fallback): Haar cascade detection + LBPH recognizer

    The engine exposes a common interface so the rest of the system stays the same.
    """

    def __init__(
        self,
        mode: str | None = None,
        detector_name: str | None = None,
        min_face_size: int | None = None,
    ):
        self.mode = mode or os.getenv("RECOGNITION_MODEL", "insightface_buffalo_l")
        self.detector_name = detector_name or os.getenv("DETECTION_MODEL", "retinaface")
        self.min_face_size = (
            min_face_size
            if min_face_size is not None
            else int(os.getenv("MIN_FACE_SIZE", "60"))
        )
        self._insight_app = None
        self._haar = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self._lbph = (
            cv2.face.LBPHFaceRecognizer_create() if hasattr(cv2, "face") else None
        )
        self._lbph_label_map: dict[int, str] = {}
        self._lbph_trained = False

    # ---------------------- InsightFace (RetinaFace + ArcFace) ----------------------
    def _load_insightface(self):
        if self._insight_app is not None:
            return
        try:
            from insightface.app import FaceAnalysis
        except Exception as e:
            raise RuntimeError(
                "InsightFace is not installed. Install with: pip install insightface onnxruntime. "
                f"Original error: {e}"
            )
        # buffalo_l includes RetinaFace detector + ArcFace recognizer
        self._insight_app = FaceAnalysis(
            name="buffalo_l", providers=["CPUExecutionProvider"]
        )
        self._insight_app.prepare(ctx_id=0, det_size=(640, 640))

    def _detect_recognize_insightface(
        self, image_bgr: np.ndarray
    ) -> list[DetectedFace]:
        self._load_insightface()
        faces = self._insight_app.get(image_bgr)
        results: list[DetectedFace] = []
        for f in faces:
            x1, y1, x2, y2 = [int(v) for v in f.bbox]
            w, h = max(0, x2 - x1), max(0, y2 - y1)
            if w < self.min_face_size or h < self.min_face_size:
                continue
            crop = image_bgr[max(0, y1):max(0, y2), max(0, x1):max(0, x2)].copy()
            emb = getattr(f, "normed_embedding", None)
            if emb is None and getattr(f, "embedding", None) is not None:
                emb = f.embedding
                norm = np.linalg.norm(emb) + 1e-9
                emb = emb / norm
            results.append(
                DetectedFace(
                    box=(x1, y1, w, h),
                    embedding=np.array(emb, dtype=np.float32)
                    if emb is not None
                    else None,
                    crop=crop,
                    score=float(getattr(f, "det_score", 1.0)),
                )
            )
        return results

    def get_embedding_insightface(
        self, image_bgr: np.ndarray
    ) -> Optional[np.ndarray]:
        faces = self._detect_recognize_insightface(image_bgr)
        if not faces:
            return None
        # pick largest face
        faces.sort(key=lambda d: d.box[2] * d.box[3], reverse=True)
        return faces[0].embedding

    # ---------------------- OpenCV fallback (Haar + LBPH) ----------------------
    def _detect_haar(self, image_bgr: np.ndarray) -> list[tuple[int, int, int, int]]:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        faces = self._haar.detectMultiScale(
            gray,
            scaleFactor=1.2,
            minNeighbors=5,
            minSize=(self.min_face_size, self.min_face_size),
        )
        return [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces]

    def _detect_recognize_lbph(self, image_bgr: np.ndarray) -> list[DetectedFace]:
        boxes = self._detect_haar(image_bgr)
        results = []
        for (x, y, w, h) in boxes:
            crop = image_bgr[y:y + h, x:x + w].copy()
            results.append(
                DetectedFace(box=(x, y, w, h), embedding=None, crop=crop, score=1.0)
            )
        return results

    # ---------------------- Public API ----------------------
    def detect_and_extract(self, image_bgr: np.ndarray) -> list[DetectedFace]:
        if self.mode == "insightface_buffalo_l":
            try:
                return self._detect_recognize_insightface(image_bgr)
            except Exception:
                # Fall back gracefully to Haar detection (no embeddings) so the app still runs.
                return self._detect_recognize_lbph(image_bgr)
        return self._detect_recognize_lbph(image_bgr)

    def extract_embedding(self, image_bgr: np.ndarray) -> Optional[np.ndarray]:
        faces = self.detect_and_extract(image_bgr)
        if not faces:
            return None
        faces.sort(key=lambda d: d.box[2] * d.box[3], reverse=True)
        return faces[0].embedding

    @staticmethod
    def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        a = a.astype(np.float32)
        b = b.astype(np.float32)
        denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-9
        return float(np.dot(a, b) / denom)

    @staticmethod
    def embedding_to_json(emb: np.ndarray) -> str:
        return json.dumps(emb.astype(float).tolist())

    @staticmethod
    def embedding_from_json(s: str) -> np.ndarray:
        return np.array(json.loads(s), dtype=np.float32)

    def match_embedding(
        self,
        query: np.ndarray,
        enrolled: list[tuple[str, str, np.ndarray]],
        threshold: float,
    ) -> tuple[Optional[str], Optional[str], float]:
        """
        enrolled: list of (student_code, full_name, embedding)
        returns (student_code, full_name, best_score)
        """
        best_code, best_name, best_score = None, None, -1.0
        for code, name, emb in enrolled:
            score = self.cosine_similarity(query, emb)
            if score > best_score:
                best_code, best_name, best_score = code, name, score
        if best_score >= threshold:
            return best_code, best_name, best_score
        return None, None, best_score

    # ---------------------- LBPH training (fallback recognizer) ----------------------
    def train_lbph(self, images_by_label: dict[str, list[np.ndarray]]):
        if self._lbph is None:
            raise RuntimeError(
                "OpenCV LBPH is not available (cv2.face missing). "
                "Install opencv-contrib-python."
            )
        label_ids: dict[str, int] = {}
        faces = []
        labels = []
        for label, imgs in images_by_label.items():
            if label not in label_ids:
                label_ids[label] = len(label_ids)
            lid = label_ids[label]
            for img in imgs:
                gray = (
                    cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    if len(img.shape) == 3
                    else img
                )
                gray = cv2.resize(gray, (200, 200))
                faces.append(gray)
                labels.append(lid)
        if not faces:
            raise RuntimeError("No training faces provided for LBPH.")
        self._lbph.train(faces, np.array(labels))
        self._lbph_label_map = {v: k for k, v in label_ids.items()}
        self._lbph_trained = True

    def predict_lbph(self, face_bgr: np.ndarray) -> tuple[Optional[str], float]:
        if not self._lbph_trained or self._lbph is None:
            return None, 0.0
        gray = (
            cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
            if len(face_bgr.shape) == 3
            else face_bgr
        )
        gray = cv2.resize(gray, (200, 200))
        label_id, distance = self._lbph.predict(gray)
        # Lower distance is better for LBPH; convert to a rough confidence-like score.
        score = max(0.0, min(1.0, 1.0 - (distance / 300.0)))
        code = self._lbph_label_map.get(label_id)
        return code, score


face_engine = FaceEngine()
