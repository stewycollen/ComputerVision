import cv2
import numpy as np
from django.conf import settings
from django.views.decorators.csrf import csrf_exempt

from attendance.models import (
    Attendance,
    ClassSession,
    Course,
    Enrollment,
    FaceEmbedding,
    Student,
)
from attendance.services.attendance_service import AttendanceService
from attendance.services.face_engine import face_engine
from attendance.services.face_upload import store_face_image
from attendance.views.common import (
    error,
    json_response,
    require_student,
)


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
    """Student uses camera to mark their own attendance for a session they are enrolled in."""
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

    existing = Attendance.objects.filter(
        student=student, session_id=session_id
    ).first()
    if existing:
        return json_response(
            {
                "message": "Attendance already recorded",
                "status": "already_marked",
                "attendance_status": existing.status,
                "confidence": existing.confidence,
                "timestamp": existing.timestamp.isoformat(),
            }
        )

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

    faces = face_engine.detect_and_extract(image)
    if not faces:
        return json_response(
            {
                "message": "No face detected. Please face the camera clearly.",
                "status": "no_face",
                "results": [],
            }
        )

    # pick largest face
    faces.sort(key=lambda d: d.box[2] * d.box[3], reverse=True)
    face = faces[0]

    enrolled = _load_enrolled_embeddings()
    if face.embedding is None or not enrolled:
        return json_response(
            {
                "message": "Face recognition model/embeddings not available. "
                "Please contact admin to enroll your face images.",
                "status": "no_embedding_model",
                "results": [],
            }
        )

    # match against all enrolled (so we confirm identity)
    best_code, best_name, best_score = None, None, -1.0
    for code, name, _db_id, emb in enrolled:
        score = face_engine.cosine_similarity(face.embedding, emb)
        if score > best_score:
            best_code, best_name, best_score = code, name, score

    threshold = settings.SIMILARITY_THRESHOLD
    if best_score < threshold or best_code is None:
        return json_response(
            {
                "message": "Face not recognized with sufficient confidence. "
                "Try better lighting or contact admin.",
                "status": "not_recognized",
                "confidence": round(float(best_score), 4),
                "threshold": threshold,
            }
        )

    # Ensure the recognized face is the logged-in student
    if best_code != student.student_id:
        return json_response(
            {
                "message": "Recognized face does not match the logged-in student.",
                "status": "identity_mismatch",
                "recognized_student_id": best_code,
                "confidence": round(float(best_score), 4),
            }
        )

    record, created = AttendanceService.mark_attendance(
        student_db_id=student.id,
        session_id=session_id,
        status="Present",
        confidence=float(best_score),
        source="auto",
    )

    return json_response(
        {
            "message": "Attendance marked successfully"
            if created
            else "Attendance already recorded",
            "status": "recognized",
            "student_id": student.student_id,
            "full_name": student.full_name,
            "confidence": round(float(best_score), 4),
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
