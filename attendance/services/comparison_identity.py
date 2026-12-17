"""Second-identity photos used only for impostor metric calculations.

These uploads deliberately live outside ``data/students``: they must never
become the student's own reference template, appear in the student gallery, or
be usable for attendance.  They are stored as ``EvaluationFace`` rows linked to
the uploading student and are loaded by the metrics service as different-
identity comparisons.
"""

import json
import re
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
from django.conf import settings
from django.db.models import Q

from attendance.models import EvaluationFace, FaceEmbedding, Student
from attendance.services.face_engine import face_engine
from attendance.services.image_quality import analyse_image

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".jpe", ".jfif", ".png"}
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
SOURCE = "portal_comparison"


def comparison_root() -> Path:
    return (Path(settings.DATA_DIR) / "evaluation" / "portal").resolve()


def student_comparison_root(student: Student) -> Path:
    safe_id = re.sub(r"[^A-Za-z0-9._-]+", "_", student.student_id or "")
    safe_id = safe_id.strip("._") or "student"
    return comparison_root() / safe_id


def _safe_text(value: str, limit: int = 80) -> str:
    cleaned = re.sub(r"[\x00-\x1f<>\"'`]", "", (value or "").strip())
    return cleaned[:limit].strip()


def _label_slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
    return slug[:40] or uuid.uuid4().hex[:8]


def _unique_path(folder: Path, filename: str, suffix: str) -> Path:
    stem = _label_slug(Path(filename or "second_identity").stem) or "second_identity"
    candidate = folder / f"{stem}{suffix}"
    index = 1
    while candidate.exists():
        candidate = folder / f"{stem}_{index}{suffix}"
        index += 1
    return candidate


def _delete_file(path: Path) -> None:
    try:
        resolved = path.resolve()
        if resolved.is_file() and resolved.is_relative_to(comparison_root()):
            resolved.unlink()
    except (OSError, RuntimeError, ValueError):
        pass


def _enrolled_match(embedding: np.ndarray) -> tuple[float, Student] | None:
    """Find the closest enrolled student to a candidate comparison face.

    A second identity must not be the uploader or another enrolled student:
    either case would duplicate an identity that is already part of the
    verification trial set and distort the false-acceptance rates.
    """
    best_score = -1.0
    best_student = None
    for row in FaceEmbedding.objects.select_related("student").all():
        try:
            reference = face_engine.embedding_from_json(row.embedding)
            score = face_engine.cosine_similarity(
                np.asarray(embedding, dtype=np.float32), reference
            )
        except Exception:
            continue
        if score > best_score:
            best_score = score
            best_student = row.student
    if best_student is None:
        return None
    return float(best_score), best_student


def _existing_identity_match(
    embedding: np.ndarray, student: Student
) -> tuple[float, EvaluationFace] | None:
    """Find an evaluation identity this face is already part of.

    Adding the same person under a new label would create a fake extra
    identity: comparisons between two photos of that person would then be
    counted as impostor trials.  Matching uploads are grouped under the
    existing identity instead.
    """
    rows = EvaluationFace.objects.filter(
        Q(student__isnull=True) | Q(student=student)
    )
    best_score = -1.0
    best_record = None
    for row in rows:
        try:
            reference = face_engine.embedding_from_json(row.embedding)
            score = face_engine.cosine_similarity(
                np.asarray(embedding, dtype=np.float32), reference
            )
        except Exception:
            continue
        if score > best_score:
            best_score = score
            best_record = row
    if best_record is None:
        return None
    return float(best_score), best_record


def comparison_identity_item(record: EvaluationFace, image_url: str) -> dict:
    return {
        "id": record.id,
        "label": record.label,
        "display_name": record.display_name or "Second identity",
        "source": record.source,
        "created_at": record.created_at.isoformat() if record.created_at else None,
        "image_url": image_url,
        "detection_score": (
            round(float(record.detection_score), 4)
            if record.detection_score is not None
            else None
        ),
        "quality_score": (
            round(float(record.quality_score), 1)
            if record.quality_score is not None
            else None
        ),
        "model_version": record.model_version,
    }


def list_comparison_identities(student: Student, image_url_prefix: str) -> list[dict]:
    rows = EvaluationFace.objects.filter(
        student=student, source=SOURCE
    ).order_by("-created_at", "-id")
    return [
        comparison_identity_item(
            row, f"{image_url_prefix}{row.id}/image"
        )
        for row in rows
    ]


def store_comparison_identity(uploaded_file, student: Student, label: str = "") -> dict:
    """Validate and embed a different person's face for metric calculations."""
    if not uploaded_file:
        raise ValueError("No image uploaded")

    suffix = Path(uploaded_file.name or "").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise ValueError("Only JPEG, JFIF and PNG images are accepted")

    data = uploaded_file.read(MAX_UPLOAD_BYTES + 1)
    if not data:
        raise ValueError("Empty file")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError("Image is larger than 15 MB")

    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Invalid image file")

    requested_label = _safe_text(label)
    existing_count = EvaluationFace.objects.filter(
        student=student, source=SOURCE
    ).count()
    display_name = requested_label or f"Second identity {existing_count + 1}"
    identity_key = (
        _label_slug(requested_label)
        if requested_label
        else uuid.uuid4().hex[:12]
    )
    folder = student_comparison_root(student)
    folder.mkdir(parents=True, exist_ok=True)
    save_path = _unique_path(folder, uploaded_file.name, suffix)

    with open(save_path, "wb") as handle:
        handle.write(data)

    started = time.perf_counter()
    faces = face_engine.detect_and_extract(image)
    inference_ms = (time.perf_counter() - started) * 1000.0
    faces.sort(key=lambda face: face.box[2] * face.box[3], reverse=True)
    face = faces[0] if faces else None
    if face is None or face.embedding is None:
        _delete_file(save_path)
        raise ValueError(
            "No usable face was detected. Upload a clear, front-facing photo "
            "of a different person."
        )

    enrolled = _enrolled_match(face.embedding)
    if enrolled is not None:
        similarity, matched_student = enrolled
        if similarity >= float(settings.SIMILARITY_THRESHOLD):
            _delete_file(save_path)
            if matched_student.id == student.id:
                raise ValueError(
                    "This photo matches your enrolled face. Upload a photo of "
                    "a different person."
                )
            raise ValueError(
                "This photo matches an enrolled student. Choose someone who "
                "is not enrolled."
            )

    matched_existing = False
    record_label = f"portal:{student.student_id}:{identity_key}"
    match = _existing_identity_match(face.embedding, student)
    if (
        match is not None
        and match[0] >= float(settings.SIMILARITY_THRESHOLD)
    ):
        matched_existing = True
        matched_record = match[1]
        record_label = matched_record.label
        display_name = matched_record.display_name or display_name

    quality = analyse_image(image, box=face.box)
    try:
        record = EvaluationFace.objects.create(
            student=student,
            label=record_label,
            display_name=display_name,
            source=SOURCE,
            image_path=str(save_path),
            model_version=face_engine.mode,
            embedding=face_engine.embedding_to_json(face.embedding),
            detection_score=float(face.score),
            face_box=json.dumps([int(value) for value in face.box]),
            quality_score=quality.get("quality_score"),
            blur_score=quality.get("blur_variance"),
            brightness=quality.get("brightness"),
            contrast=quality.get("contrast"),
            image_width=quality.get("width"),
            image_height=quality.get("height"),
            inference_ms=round(inference_ms, 2),
        )
    except Exception:
        _delete_file(save_path)
        raise

    return {
        "record": record,
        "save_path": save_path,
        "quality": quality,
        "inference_ms": round(inference_ms, 2),
        "matched_existing": matched_existing,
    }


def delete_comparison_identity(record: EvaluationFace) -> None:
    path = Path(record.image_path)
    record.delete()
    _delete_file(path)
