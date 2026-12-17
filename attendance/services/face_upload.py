"""Helpers for storing uploaded face images and extracting embeddings."""
import json
import time
from pathlib import Path

import cv2
import numpy as np
from django.conf import settings

from attendance.models import FaceEmbedding, Student
from attendance.services.face_engine import face_engine
from attendance.services.image_quality import analyse_image

ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png"}


def _unique_path(student_dir: Path, filename: str) -> Path:
    safe_name = (filename or "image.jpg").replace("/", "_").replace("\\", "_")
    save_path = student_dir / safe_name
    i = 1
    while save_path.exists():
        stem = Path(safe_name).stem
        suffix = Path(safe_name).suffix or ".jpg"
        save_path = student_dir / f"{stem}_{i}{suffix}"
        i += 1
    return save_path


def store_face_image(uploaded_file, student: Student) -> dict:
    """Validate, save and embed a single uploaded face image.

    Returns a dict with ``image``, ``save_path``, ``embedding``, ``record`` and
    ``embedding_saved`` keys. Raises ``ValueError`` for invalid uploads.
    """
    if not uploaded_file:
        raise ValueError("No file uploaded")
    if uploaded_file.content_type not in ALLOWED_IMAGE_TYPES:
        raise ValueError("Only JPEG and PNG images are accepted")

    data = uploaded_file.read()
    if not data:
        raise ValueError("Empty file")

    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Invalid image file")

    student_dir = Path(settings.DATA_DIR) / "students" / student.student_id
    student_dir.mkdir(parents=True, exist_ok=True)
    save_path = _unique_path(student_dir, uploaded_file.name)

    with open(save_path, "wb") as fh:
        fh.write(data)

    started = time.perf_counter()
    faces = face_engine.detect_and_extract(image)
    faces.sort(key=lambda d: d.box[2] * d.box[3], reverse=True)
    face = faces[0] if faces else None
    inference_ms = (time.perf_counter() - started) * 1000.0
    embedding = face.embedding if face is not None else None
    quality = analyse_image(image, box=face.box if face is not None else None)

    record = None
    if embedding is not None:
        record = FaceEmbedding.objects.create(
            student=student,
            model_version=settings.RECOGNITION_MODEL,
            embedding=face_engine.embedding_to_json(embedding),
            image_path=str(save_path),
            detection_score=float(face.score) if face is not None else None,
            face_box=json.dumps([int(v) for v in face.box]) if face is not None else None,
            quality_score=quality.get("quality_score"),
            blur_score=quality.get("blur_variance"),
            brightness=quality.get("brightness"),
            contrast=quality.get("contrast"),
            image_width=quality.get("width"),
            image_height=quality.get("height"),
            inference_ms=round(inference_ms, 2),
        )

    return {
        "image": image,
        "save_path": save_path,
        "embedding": embedding,
        "record": record,
        "embedding_saved": embedding is not None,
        "quality": quality,
        "inference_ms": round(inference_ms, 2),
    }
