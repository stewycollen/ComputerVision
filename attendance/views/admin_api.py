import mimetypes
from pathlib import Path

from django.conf import settings
from django.db.models import Count
from django.http import FileResponse
from django.views.decorators.csrf import csrf_exempt

from attendance.models import (
    Attendance,
    ClassSession,
    Course,
    Enrollment,
    EvaluationFace,
    FaceEmbedding,
    Student,
)
from attendance.services.comparison_identity import (
    SOURCE as COMPARISON_SOURCE,
    comparison_identity_item,
    comparison_root,
    delete_comparison_identity,
    list_comparison_identities,
    store_comparison_identity,
)
from attendance.services.recognition_metrics import (
    IMAGE_EXTENSIONS,
    build_student_face_metrics,
    build_student_roster,
)
from attendance.views.common import (
    error,
    json_response,
    parse_json,
    require_admin,
)


@require_admin
def admin_list_students(request):
    if request.method != "GET":
        return error("Method not allowed", 405)

    # Students are hard-deleted when removed, so only real registered students exist.
    qs = Student.objects.filter(is_active=True).order_by("-created_at")

    result = []
    for s in qs:
        courses = Course.objects.filter(enrollments__student=s).distinct()
        result.append(
            {
                "id": s.id,
                "student_id": s.student_id,
                "first_name": s.first_name,
                "last_name": s.last_name,
                "full_name": s.full_name,
                "created_at": s.created_at.isoformat() if s.created_at else None,
                "is_active": s.is_active,
                "embeddings_count": s.embeddings.count(),
                "courses": [
                    {
                        "id": c.id,
                        "course_code": c.course_code,
                        "course_name": c.course_name,
                    }
                    for c in courses
                ],
            }
        )
    return json_response(result)


@csrf_exempt
@require_admin
def admin_student_create(request):
    if request.method != "POST":
        return error("Method not allowed", 405)
    import json
    data = json.loads(request.body or "{}")
    student_id = (data.get("student_id") or "").strip()
    full_name = (data.get("full_name") or "").strip()
    if not student_id or not full_name:
        return error("student_id and full_name are required", 400)
    if Student.objects.filter(student_id=student_id).exists():
        return error(f"Student {student_id} already exists", 409)
    student = Student.objects.create(
        student_id=student_id, full_name=full_name
    )
    return json_response(
        {
            "id": student.id,
            "student_id": student.student_id,
            "first_name": student.first_name,
            "last_name": student.last_name,
            "full_name": student.full_name,
            "created_at": student.created_at.isoformat() if student.created_at else None,
        },
        status=201,
    )


@csrf_exempt
@require_admin
def admin_student_detail(request, student_code: str):
    try:
        student = Student.objects.get(student_id=student_code)
    except Student.DoesNotExist:
        return error("Student not found", 404)

    if request.method == "DELETE":
        from attendance.models import AuditLog, User
        user = User.objects.filter(username=request.auth.get("username", "admin")).first()
        details = f"Student {student.student_id} ({student.full_name}) permanently deleted"
        student_code_deleted = student.student_id
        student.delete()
        AuditLog.objects.create(
            user=user,
            action="student_delete",
            details=details,
        )
        return json_response({"deleted": student_code_deleted})

    if request.method in ("PUT", "PATCH", "POST"):
        data = json.loads(request.body or "{}")
        full_name = (data.get("full_name") or "").strip()
        first_name = (data.get("first_name") or "").strip()
        last_name = (data.get("last_name") or "").strip()
        email = (data.get("email") or "").strip()
        if full_name:
            student.full_name = full_name
        if first_name or "first_name" in data:
            student.first_name = first_name
        if last_name or "last_name" in data:
            student.last_name = last_name
        if "email" in data:
            student.email = email or None
        # allow changing student_id only if not conflicting
        new_student_id = (data.get("student_id") or "").strip()
        if new_student_id and new_student_id != student.student_id:
            if Student.objects.filter(student_id=new_student_id).exclude(id=student.id).exists():
                return error(f"Student {new_student_id} already exists", 409)
            student.student_id = new_student_id
        student.save()
        return json_response({
            "id": student.id,
            "student_id": student.student_id,
            "first_name": student.first_name,
            "last_name": student.last_name,
            "full_name": student.full_name,
            "email": student.email,
            "is_active": student.is_active,
        })

    return error("Method not allowed", 405)



@csrf_exempt
@require_admin
def admin_courses(request):
    if request.method == "GET":
        courses = Course.objects.annotate(
            enrolled_students=Count("enrollments")
        ).order_by("course_code")
        return json_response(
            [
                {
                    "id": c.id,
                    "course_code": c.course_code,
                    "course_name": c.course_name,
                    "enrolled_students": c.enrolled_students,
                }
                for c in courses
            ]
        )

    if request.method == "POST":
        payload = parse_json(request)
        if payload is None:
            return error("Invalid JSON body")

        course_code = (payload.get("course_code") or "").strip()
        course_name = (payload.get("course_name") or "").strip()
        if not course_code or not course_name:
            return error("Course code and course name are required")
        if Course.objects.filter(course_code=course_code).exists():
            return error("Course code already exists")

        course = Course.objects.create(
            course_code=course_code, course_name=course_name
        )
        return json_response(
            {
                "message": "Course created",
                "id": course.id,
                "course_code": course.course_code,
                "course_name": course.course_name,
            }
        )

    return error("Method not allowed", 405)


@csrf_exempt
@require_admin
def admin_course_detail(request, course_id: int):
    if request.method != "DELETE":
        return error("Method not allowed", 405)

    course = Course.objects.filter(pk=course_id).first()
    if course is None:
        return error("Course not found", 404)

    course.delete()
    return json_response({"message": "Course deleted"})


@csrf_exempt
@require_admin
def admin_enrollments(request):
    if request.method == "POST":
        payload = parse_json(request)
        if payload is None:
            return error("Invalid JSON body")

        student = Student.objects.filter(
            student_id=payload.get("student_code")
        ).first()
        if student is None:
            return error("Student not found", 404)
        course = Course.objects.filter(pk=payload.get("course_id")).first()
        if course is None:
            return error("Course not found", 404)

        enrollment, created = Enrollment.objects.get_or_create(
            student=student, course=course
        )
        if not created:
            return json_response(
                {
                    "message": "Student already enrolled in this course",
                    "enrollment_id": enrollment.id,
                }
            )
        return json_response(
            {"message": "Course assigned", "enrollment_id": enrollment.id}
        )

    if request.method == "DELETE":
        student_code = request.GET.get("student_code")
        course_id = request.GET.get("course_id")
        student = Student.objects.filter(student_id=student_code).first()
        if student is None:
            return error("Student not found", 404)
        enrollment = Enrollment.objects.filter(
            student=student, course_id=course_id
        ).first()
        if enrollment is None:
            return error("Enrollment not found", 404)
        enrollment.delete()
        return json_response({"message": "Enrollment removed"})

    return error("Method not allowed", 405)


@require_admin
def admin_metrics(request):
    if request.method != "GET":
        return error("Method not allowed", 405)

    total_students = Student.objects.filter(is_active=True).count()
    total_courses = Course.objects.count()
    total_sessions = ClassSession.objects.count()
    total_embeddings = FaceEmbedding.objects.count()
    total_attendance = Attendance.objects.count()
    total_present = Attendance.objects.filter(status="Present").count()

    # Recognition quality metrics (from stored attendance confidences)
    confidences = [
        float(c)
        for c in Attendance.objects.exclude(confidence__isnull=True).values_list(
            "confidence", flat=True
        )
    ]
    avg_conf = round(sum(confidences) / len(confidences), 4) if confidences else 0.0
    min_conf = round(min(confidences), 4) if confidences else 0.0
    max_conf = round(max(confidences), 4) if confidences else 0.0

    # Simple proxy "recognition success rate": present auto records / total auto records
    auto_total = Attendance.objects.filter(source="auto").count()
    auto_present = Attendance.objects.filter(
        source="auto", status="Present"
    ).count()
    recognition_success_rate = (
        round((auto_present / auto_total * 100), 2) if auto_total else 0.0
    )

    # Students with at least one embedding (enrolled for face recognition)
    students_with_embeddings = (
        FaceEmbedding.objects.values("student_id").distinct().count()
    )
    enrollment_coverage = (
        round((students_with_embeddings / total_students * 100), 2)
        if total_students
        else 0.0
    )

    # Recent recognitions
    recent = (
        Attendance.objects.select_related("student", "session__course")
        .order_by("-timestamp")[:10]
    )
    recent_rows = [
        {
            "timestamp": a.timestamp.isoformat() if a.timestamp else None,
            "student_id": a.student.student_id,
            "student_name": a.student.full_name,
            "course_code": a.session.course.course_code,
            "status": a.status,
            "confidence": a.confidence,
            "source": a.source,
        }
        for a in recent
    ]

    # Attendance by course
    by_course = (
        Course.objects.annotate(
            attendance_count=Count("sessions__attendance_records")
        )
        .filter(attendance_count__gt=0)
        .order_by("-attendance_count")
        .values("course_code", "course_name", "attendance_count")
    )
    course_stats = [
        {
            "course_code": row["course_code"],
            "course_name": row["course_name"],
            "attendance_count": row["attendance_count"],
        }
        for row in by_course
    ]

    # Confidence distribution buckets (for quick CV monitoring)
    buckets = {"0.0-0.4": 0, "0.4-0.6": 0, "0.6-0.8": 0, "0.8-1.0": 0}
    for c in confidences:
        if c < 0.4:
            buckets["0.0-0.4"] += 1
        elif c < 0.6:
            buckets["0.4-0.6"] += 1
        elif c < 0.8:
            buckets["0.6-0.8"] += 1
        else:
            buckets["0.8-1.0"] += 1

    return json_response(
        {
            "total_students": total_students,
            "total_courses": total_courses,
            "total_sessions": total_sessions,
            "total_embeddings": total_embeddings,
            "total_attendance_records": total_attendance,
            "total_present_records": total_present,
            "recognition_success_rate": recognition_success_rate,
            "avg_confidence": avg_conf,
            "min_confidence": min_conf,
            "max_confidence": max_conf,
            "confidence_records": len(confidences),
            "auto_recognition_records": auto_total,
            "students_with_face_enrolled": students_with_embeddings,
            "face_enrollment_coverage": enrollment_coverage,
            "recent_recognitions": recent_rows,
            "course_attendance": course_stats,
            "confidence_distribution": buckets,
            "model_config": {
                "recognition_model": settings.RECOGNITION_MODEL,
                "detection_model": settings.DETECTION_MODEL,
                "similarity_threshold": settings.SIMILARITY_THRESHOLD,
                "min_face_size": settings.MIN_FACE_SIZE,
                "duplicate_window_minutes": settings.DUPLICATE_WINDOW_MINUTES,
            },
        }
    )


@require_admin
def admin_face_metrics(request):
    """Return the per-student recognition roster.

    Global verification numbers are deliberately not returned here: every
    performance result in the admin console belongs to one student profile.
    """
    if request.method != "GET":
        return error("Method not allowed", 405)

    return json_response(build_student_roster())


@require_admin
def admin_face_metrics_student(request, student_code: str):
    """Return metrics, attempts and uploaded photos for one student."""
    if request.method != "GET":
        return error("Method not allowed", 405)

    try:
        limit = int(request.GET.get("limit", "120"))
    except (TypeError, ValueError):
        limit = 120
    payload = build_student_face_metrics(
        student_code, display_limit=limit
    )
    if payload is None:
        return error("Student not found", 404)
    return json_response(payload)


@require_admin
def admin_face_image(request):
    """Securely serve an uploaded student image to an authenticated admin."""
    if request.method != "GET":
        return error("Method not allowed", 405)

    raw_path = (request.GET.get("path") or "").strip()
    if not raw_path:
        return error("Image path is required", 404)

    students_root = (Path(settings.DATA_DIR) / "students").resolve()
    try:
        candidate = (Path(settings.DATA_DIR) / raw_path).resolve()
    except (OSError, RuntimeError, ValueError):
        return error("Invalid image path", 400)

    if (
        not candidate.is_file()
        or not candidate.is_relative_to(students_root)
        or candidate.suffix.lower() not in IMAGE_EXTENSIONS
    ):
        return error("Image not found", 404)

    content_type = mimetypes.guess_type(candidate.name)[0] or "application/octet-stream"
    response = FileResponse(candidate.open("rb"), content_type=content_type)
    response["Cache-Control"] = "private, max-age=300"
    response["X-Content-Type-Options"] = "nosniff"
    return response


@csrf_exempt
@require_admin
def admin_student_comparison_identities(request, student_code: str):
    """List or upload second-identity photos that are never student references."""
    student = Student.objects.filter(student_id=student_code).first()
    if student is None:
        return error("Student not found", 404)

    if request.method == "GET":
        items = list_comparison_identities(
            student, "/admin/comparison-identities/"
        )
        return json_response(
            {
                "count": len(items),
                "identities": len({item["label"] for item in items}),
                "items": items,
            }
        )

    if request.method != "POST":
        return error("Method not allowed", 405)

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
        f"/admin/comparison-identities/{result['record'].id}/image",
    )
    message = (
        "This photo matches an identity already in the evaluation set, so it "
        "was added as another image of that identity. It was not added to the "
        "student's reference photos."
        if result.get("matched_existing")
        else (
            "Second identity uploaded for calculations only. It was not added "
            "to the student's reference photos."
        )
    )
    return json_response({"message": message, "item": item}, status=201)


@csrf_exempt
@require_admin
def admin_comparison_identity(request, identity_id: int):
    if request.method not in {"DELETE", "POST"}:
        return error("Method not allowed", 405)
    record = EvaluationFace.objects.filter(
        id=identity_id, source=COMPARISON_SOURCE
    ).first()
    if record is None:
        return error("Second identity not found", 404)
    delete_comparison_identity(record)
    return json_response({"message": "Second identity removed"})


@require_admin
def admin_comparison_image(request, identity_id: int):
    record = EvaluationFace.objects.filter(
        id=identity_id, source=COMPARISON_SOURCE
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
