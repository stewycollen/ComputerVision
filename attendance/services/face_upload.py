"""Helpers for storing uploaded face images and extracting embeddings."""
from pathlib import Path

import cv2
import numpy as np
from django.conf import settings

from attendance.models import FaceEmbedding, Student
from attendance.services.face_engine import face_engine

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

    embedding = face_engine.extract_embedding(image)
    record = None
    if embedding is not None:
        record = FaceEmbedding.objects.create(
            student=student,
            model_version=settings.RECOGNITION_MODEL,
            embedding=face_engine.embedding_to_json(embedding),
            image_path=str(save_path),
        )

    return {
        "image": image,
        "save_path": save_path,
        "embedding": embedding,
        "record": record,
        "embedding_saved": embedding is not None,
    }
