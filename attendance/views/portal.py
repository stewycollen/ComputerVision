import json
import logging
import mimetypes
import time
from pathlib import Path

import cv2
import numpy as np
from django.conf import settings
from django.db.models import Q
from django.http import FileResponse
from django.views.decorators.csrf import csrf_exempt

from attendance.models import (
    Attendance,
    ClassSession,
    Course,
    Enrollment,
    EvaluationFace,
    FaceEmbedding,
    RecognitionAttempt,
    Student,
)
from attendance.services.attendance_service import AttendanceService
from attendance.services.comparison_identity import (
    SOURCE as COMPARISON_SOURCE,
    comparison_identity_item,
    comparison_root,
    delete_comparison_identity,
    list_comparison_identities,
    store_comparison_identity,
)
from attendance.services.face_engine import face_engine
from attendance.services.face_upload import store_face_image
from attendance.services.image_quality import analyse_image
from attendance.views.common import (
    error,
    json_response,
    require_student,
)

logger = logging.getLogger(__name__)


def _current_student(request):
    return Student.objects.filter(pk=request.auth.get("student_db_id")).first()


def _load_enrolled_embeddings():
    enrolled = []
    rows = FaceEmbedding.objects.select_related("student").all()
    for emb_row in rows:
        try:
            vec = face_engine.embedding_from_json(emb_row.embedding)
        except Exception:
            continue
        student = emb_row.student
        enrolled.append(
            (student.student_id, student.full_name, student.id, vec)
        )
    return enrolled


def _match_all_students(probe_embedding, enrolled):
    """Return the best score per student plus the overall best candidate.

    Keeping the best score for *every* enrolled student (not just the winner)
    lets the admin compute genuine and impostor trial scores for this exact
    recognition event without guessing.
    """
    scores_by_student = {}
    names_by_student = {}
    ids_by_student = {}
    best_code = None
    best_name = None
    best_score = -1.0
    for code, name, db_id, embedding in enrolled:
        score = float(face_engine.cosine_similarity(probe_embedding, embedding))
        names_by_student[code] = name
        ids_by_student[code] = db_id
        if code not in scores_by_student or score > scores_by_student[code]:
            scores_by_student[code] = score
        if score > best_score:
            best_code, best_name, best_score = code, name, score
    return {
        "scores": scores_by_student,
        "names": names_by_student,
        "ids": ids_by_student,
        "best_code": best_code,
        "best_name": best_name,
        "best_score": best_score,
    }


def _record_recognition_attempt(
    *,
    student,
    session,
    status,
    detected_faces,
    threshold,
    match=None,
    accepted_as_self=None,
    attendance_marked=False,
    face=None,
    quality=None,
    inference_ms=None,
    note=None,
):
    """Persist a portal recognition attempt without ever breaking check-in."""
    match = match or {}
    quality = quality or {}
    scores = match.get("scores") or {}
    own_similarity = scores.get(student.student_id)
    other_scores = [
        score for code, score in scores.items() if code != student.student_id
    ]
    impostor_similarity = max(other_scores) if other_scores else None
    best_code = match.get("best_code")
    best_db_id = (match.get("ids") or {}).get(best_code)

    try:
        RecognitionAttempt.objects.create(
            student=student,
            session=session,
            source="portal",
            status=status,
            detected_faces=int(detected_faces or 0),
            threshold=round(float(threshold), 6) if threshold is not None else None,
            best_student_id=best_db_id,
            best_similarity=(
                round(float(match["best_score"]), 6)
                if match.get("best_score") is not None
                and float(match["best_score"]) > -1
                else None
            ),
            own_similarity=(
                round(float(own_similarity), 6)
                if own_similarity is not None
                else None
            ),
            impostor_similarity=(
                round(float(impostor_similarity), 6)
                if impostor_similarity is not None
                else None
            ),
            scores_by_student=(
                json.dumps(
                    {code: round(float(score), 6) for code, score in scores.items()},
                    sort_keys=True,
                )
                if scores
                else None
            ),
            accepted_as_self=accepted_as_self,
            attendance_marked=bool(attendance_marked),
            model_version=getattr(settings, "RECOGNITION_MODEL", ""),
            detection_score=(
                round(float(face.score), 6)
                if face is not None and face.score is not None
                else None
            ),
            face_box=(
                json.dumps([int(v) for v in face.box])
                if face is not None
                else None
            ),
            quality_score=quality.get("quality_score"),
            blur_score=quality.get("blur_variance"),
            brightness=quality.get("brightness"),
            contrast=quality.get("contrast"),
            image_width=quality.get("width"),
            image_height=quality.get("height"),
            inference_ms=(
                round(float(inference_ms), 2)
                if inference_ms is not None
                else None
            ),
            note=note,
        )
    except Exception:  # pragma: no cover - logging must never block attendance
        logger.exception("Unable to store recognition attempt for student %s", student.pk)



@require_student
def my_profile(request):
    student = _current_student(request)
    if student is None:
        return error("Student not found", 404)
    return json_response(
        {
            "student_id": student.student_id,
            "first_name": student.first_name,
            "last_name": student.last_name,
            "full_name": student.full_name,
            "email": student.email,
        }
    )


@require_student
def my_courses(request):
    student = _current_student(request)
    if student is None:
        return error("Student not found", 404)
    courses = Course.objects.filter(enrollments__student=student).order_by(
        "course_code"
    )
    return json_response(
        [
            {
                "id": c.id,
                "course_code": c.course_code,
                "course_name": c.course_name,
            }
            for c in courses
        ]
    )


@require_student
def my_sessions(request):
    student = _current_student(request)
    if student is None:
        return error("Student not found", 404)

    enrolled_course_ids = Enrollment.objects.filter(student=student).values_list(
        "course_id", flat=True
    )
    if not enrolled_course_ids:
        return json_response([])

    sessions = ClassSession.objects.filter(
        course_id__in=enrolled_course_ids
    ).select_related("course")
    course_id = request.GET.get("course_id")
    if course_id:
        sessions = sessions.filter(course_id=course_id)
    sessions = sessions.order_by("-session_date", "-id")

    return json_response(
        [
            {
                "id": sess.id,
                "course_id": sess.course.id,
                "course_code": sess.course.course_code,
                "course_name": sess.course.course_name,
                "session_date": str(sess.session_date),
                "status": sess.status,
            }
            for sess in sessions
        ]
    )


@require_student
def my_attendance(request):
    student = _current_student(request)
    if student is None:
        return error("Student not found", 404)

    rows = (
        Attendance.objects.filter(student=student)
        .select_related("session__course")
        .order_by("-timestamp")
    )
    return json_response(
        [
            {
                "id": a.id,
                "course_code": a.session.course.course_code,
                "course_name": a.session.course.course_name,
                "session_id": a.session.id,
                "session_date": str(a.session.session_date),
                "timestamp": a.timestamp.isoformat(),
                "status": a.status,
                "confidence": a.confidence,
                "source": a.source,
            }
            for a in rows
        ]
    )


@csrf_exempt
@require_student
def recognize_for_me(request):
    """Recognise the logged-in student and record the trial for evaluation."""
    if request.method != "POST":
        return error("Method not allowed", 405)

    student = _current_student(request)
    if student is None:
        return error("Student not found", 404)

    try:
        session_id = int(request.GET.get("session_id", ""))
    except (TypeError, ValueError):
        return error("session_id is required")

    session = ClassSession.objects.filter(pk=session_id).first()
    if session is None:
        return error("Session not found", 404)

    enrollment = Enrollment.objects.filter(
        student=student, course=session.course
    ).first()
    if enrollment is None:
        return error("You are not enrolled in this course", 403)

    uploaded = request.FILES.get("file")
    if uploaded is None:
        return error("No file uploaded")
    if uploaded.content_type not in {"image/jpeg", "image/png"}:
        return error("Only JPEG and PNG images are accepted")

    image = cv2.imdecode(
        np.frombuffer(uploaded.read(), np.uint8), cv2.IMREAD_COLOR
    )
    if image is None:
        return error("Invalid image")

    threshold = float(settings.SIMILARITY_THRESHOLD)

    started = time.perf_counter()
    faces = face_engine.detect_and_extract(image)
    inference_ms = (time.perf_counter() - started) * 1000.0

    if not faces:
        quality = analyse_image(image)
        _record_recognition_attempt(
            student=student,
            session=session,
            status="no_face",
            detected_faces=0,
            threshold=threshold,
            quality=quality,
            inference_ms=inference_ms,
            note="No face was detected in the portal recognition image.",
        )
        return json_response(
            {
                "message": "No face detected. Please face the camera clearly.",
                "status": "no_face",
                "results": [],
            }
        )

    # Use the largest detected face, matching the enrolment pipeline.
    faces.sort(key=lambda d: d.box[2] * d.box[3], reverse=True)
    face = faces[0]
    quality = analyse_image(image, box=face.box)

    enrolled = _load_enrolled_embeddings()
    if face.embedding is None or not enrolled:
        _record_recognition_attempt(
            student=student,
            session=session,
            status="no_embedding_model",
            detected_faces=len(faces),
            threshold=threshold,
            face=face,
            quality=quality,
            inference_ms=inference_ms,
            note="No probe embedding or no enrolled reference templates were available.",
        )
        return json_response(
            {
                "message": "Face recognition model/embeddings not available. "
                "Please contact admin to enroll your face images.",
                "status": "no_embedding_model",
                "results": [],
            }
        )

    # Compare the probe with every enrolled student, retaining all scores so the
    # admin can compute genuine and impostor rates for this exact attempt.
    match = _match_all_students(face.embedding, enrolled)
    scores = match["scores"]
    best_code = match["best_code"]
    best_name = match["best_name"]
    best_score = float(match["best_score"])
    own_similarity = scores.get(student.student_id)
    accepted_as_self = (
        own_similarity is not None and float(own_similarity) >= threshold
    )

    existing = Attendance.objects.filter(
        student=student, session_id=session_id
    ).first()

    if best_score < threshold or best_code is None:
        _record_recognition_attempt(
            student=student,
            session=session,
            status="not_recognized",
            detected_faces=len(faces),
            threshold=threshold,
            match=match,
            accepted_as_self=accepted_as_self,
            face=face,
            quality=quality,
            inference_ms=inference_ms,
            note=(
                "Best match score %.6f was below the %.6f threshold."
                % (best_score, threshold)
            ),
        )
        return json_response(
            {
                "message": "Face not recognized with sufficient confidence. "
                "Try better lighting or contact admin.",
                "status": "not_recognized",
                "confidence": round(best_score, 4),
                "threshold": threshold,
            }
        )

    # Ensure the recognised face is the logged-in student.
    if best_code != student.student_id:
        _record_recognition_attempt(
            student=student,
            session=session,
            status="identity_mismatch",
            detected_faces=len(faces),
            threshold=threshold,
            match=match,
            accepted_as_self=accepted_as_self,
            face=face,
            quality=quality,
            inference_ms=inference_ms,
            note=(
                "Best match was %s at %.6f, not the logged-in student %s."
                % (best_code, best_score, student.student_id)
            ),
        )
        return json_response(
            {
                "message": "Recognized face does not match the logged-in student.",
                "status": "identity_mismatch",
                "recognized_student_id": best_code,
                "confidence": round(best_score, 4),
            }
        )

    if existing:
        _record_recognition_attempt(
            student=student,
            session=session,
            status="already_marked",
            detected_faces=len(faces),
            threshold=threshold,
            match=match,
            accepted_as_self=accepted_as_self,
            face=face,
            quality=quality,
            inference_ms=inference_ms,
            note="The face matched, but attendance was already recorded.",
        )
        return json_response(
            {
                "message": "Attendance already recorded",
                "status": "already_marked",
                "attendance_status": existing.status,
                "confidence": existing.confidence,
                "match_confidence": round(best_score, 4),
                "timestamp": existing.timestamp.isoformat(),
            }
        )

    record, created = AttendanceService.mark_attendance(
        student_db_id=student.id,
        session_id=session_id,
        status="Present",
        confidence=float(best_score),
        source="auto",
    )

    _record_recognition_attempt(
        student=student,
        session=session,
        status="recognized",
        detected_faces=len(faces),
        threshold=threshold,
        match=match,
        accepted_as_self=accepted_as_self,
        attendance_marked=created,
        face=face,
        quality=quality,
        inference_ms=inference_ms,
        note="Face matched the logged-in student." if created else "Attendance already existed.",
    )

    return json_response(
        {
            "message": "Attendance marked successfully"
            if created
            else "Attendance already recorded",
            "status": "recognized",
            "student_id": student.student_id,
            "full_name": student.full_name,
            "confidence": round(best_score, 4),
            "attendance_marked": created,
            "attendance_id": record.id,
            "timestamp": record.timestamp.isoformat(),
        }
    )



@csrf_exempt
@require_student
def upload_my_face(request):
    """Student uploads their own face image for recognition enrollment."""
    if request.method != "POST":
        return error("Method not allowed", 405)

    student = _current_student(request)
    if student is None:
        return error("Student not found", 404)

    try:
        result = store_face_image(request.FILES.get("file"), student)
    except ValueError as exc:
        return error(str(exc))

    return json_response(
        {
            "message": "Face image uploaded",
            "embedding_saved": result["embedding_saved"],
            "note": None
            if result["embedding_saved"]
            else "Image saved, but no face embedding was extracted "
            "(no face detected or recognition model not installed). "
            "Ask admin to check model setup.",
        }
    )


@require_student
def my_face_status(request):
    student = _current_student(request)
    if student is None:
        return error("Student not found", 404)
    count = FaceEmbedding.objects.filter(student=student).count()
    return json_response({"embeddings_count": count, "ready": count > 0})


def _comparison_summary(student: Student) -> dict:
    items = list_comparison_identities(
        student, "/portal/comparison-identities/"
    )
    references = FaceEmbedding.objects.filter(student=student).count()
    external = (
        EvaluationFace.objects.filter(
            Q(student__isnull=True) | Q(student=student)
        )
        .values("label")
        .distinct()
        .count()
    )
    return {
        "count": len(items),
        "identities": len({item["label"] for item in items}),
        "reference_embeddings": references,
        "external_identities": external,
        # The portal badge reflects this student's own upload. Benchmark
        # identities already available to the admin do not make the student's
        # task complete.
        "metrics_ready": references > 0 and len(items) > 0,
        "items": items,
    }


@require_student
def my_comparison_identities(request):
    """List the second identities this student uploaded for calculations."""
    if request.method != "GET":
        return error("Method not allowed", 405)
    student = _current_student(request)
    if student is None:
        return error("Student not found", 404)
    return json_response(_comparison_summary(student))


@csrf_exempt
@require_student
def upload_comparison_identity(request):
    """Upload a different person's face; never enroll it as this student."""
    if request.method != "POST":
        return error("Method not allowed", 405)
    student = _current_student(request)
    if student is None:
        return error("Student not found", 404)

    try:
        result = store_comparison_identity(
            request.FILES.get("file"),
            student,
            label=request.POST.get("label") or "",
        )
    except ValueError as exc:
        return error(str(exc))

    item = comparison_identity_item(
        result["record"],
        f"/portal/comparison-identities/{result['record'].id}/image",
    )
    message = (
        "This photo matches a second identity already in the evaluation set, "
        "so it was added as another image of that identity. It is still not "
        "your reference photo and cannot mark attendance."
        if result.get("matched_existing")
        else (
            "Second identity uploaded. It is used only for impostor and "
            "false-acceptance calculations, not for your face profile."
        )
    )
    return json_response({"message": message, "item": item}, status=201)


@csrf_exempt
@require_student
def remove_comparison_identity(request, identity_id: int):
    if request.method not in {"DELETE", "POST"}:
        return error("Method not allowed", 405)
    student = _current_student(request)
    if student is None:
        return error("Student not found", 404)

    record = EvaluationFace.objects.filter(
        id=identity_id, student=student, source=COMPARISON_SOURCE
    ).first()
    if record is None:
        return error("Second identity not found", 404)

    delete_comparison_identity(record)
    return json_response({"message": "Second identity removed"})


@require_student
def comparison_identity_image(request, identity_id: int):
    student = _current_student(request)
    if student is None:
        return error("Student not found", 404)

    record = EvaluationFace.objects.filter(
        id=identity_id, student=student, source=COMPARISON_SOURCE
    ).first()
    if record is None:
        return error("Image not found", 404)

    path = Path(record.image_path)
    try:
        resolved = path.resolve()
        if not resolved.is_file() or not resolved.is_relative_to(
            comparison_root()
        ):
            return error("Image not found", 404)
    except (OSError, RuntimeError, ValueError):
        return error("Image not found", 404)

    content_type = (
        mimetypes.guess_type(resolved.name)[0] or "application/octet-stream"
    )
    response = FileResponse(resolved.open("rb"), content_type=content_type)
    response["Cache-Control"] = "private, max-age=300"
    response["X-Content-Type-Options"] = "nosniff"
    return response
