from django.conf import settings
from django.db.models import Count
from django.views.decorators.csrf import csrf_exempt

from attendance.models import (
    Attendance,
    ClassSession,
    Course,
    Enrollment,
    FaceEmbedding,
    Student,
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

    result = []
    for s in Student.objects.order_by("-created_at"):
        courses = Course.objects.filter(enrollments__student=s).distinct()
        result.append(
            {
                "id": s.id,
                "student_id": s.student_id,
                "first_name": s.first_name,
                "last_name": s.last_name,
                "full_name": s.full_name,
                "created_at": s.created_at.isoformat() if s.created_at else None,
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

    total_students = Student.objects.count()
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
