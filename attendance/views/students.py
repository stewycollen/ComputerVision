from pathlib import Path

from django.conf import settings
from django.views.decorators.csrf import csrf_exempt

from attendance.models import FaceEmbedding, Student
from attendance.services.face_upload import store_face_image
from attendance.views.common import error, json_response, parse_json


def student_to_dict(student: Student) -> dict:
    return {
        "id": student.id,
        "student_id": student.student_id,
        "first_name": student.first_name,
        "last_name": student.last_name,
        "full_name": student.full_name,
        "email": student.email,
        "registration_number": student.registration_number,
        "created_at": student.created_at,
    }


@csrf_exempt
def students_collection(request):
    if request.method == "GET":
        students = Student.objects.filter(is_active=True).order_by("-created_at")
        return json_response([student_to_dict(s) for s in students])

    if request.method == "POST":
        payload = parse_json(request)
        if payload is None:
            return error("Invalid JSON body")

        student_id = (payload.get("student_id") or "").strip()
        full_name = (payload.get("full_name") or "").strip()
        if not student_id or not full_name:
            return error("Student ID and full name are required")
        if Student.objects.filter(student_id=student_id).exists():
            return error("Student ID already exists")

        student = Student.objects.create(
            student_id=student_id,
            full_name=full_name,
            email=(payload.get("email") or None),
            registration_number=(payload.get("registration_number") or None),
        )
        Path(settings.DATA_DIR, "students", student.student_id).mkdir(
            parents=True, exist_ok=True
        )
        return json_response(student_to_dict(student))

    return error("Method not allowed", 405)


@csrf_exempt
def student_detail(request, student_code: str):
    student = Student.objects.filter(student_id=student_code).first()
    if student is None:
        return error("Student not found", 404)

    if request.method == "GET":
        return json_response(student_to_dict(student))

    if request.method == "DELETE":
        student.delete()
        return json_response({"message": "Student deleted"})

    return error("Method not allowed", 405)


@csrf_exempt
def upload_student_image(request, student_code: str):
    if request.method != "POST":
        return error("Method not allowed", 405)

    student = Student.objects.filter(student_id=student_code).first()
    if student is None:
        return error("Student not found", 404)

    try:
        result = store_face_image(request.FILES.get("file"), student)
    except ValueError as exc:
        return error(str(exc))

    record = result["record"]
    return json_response(
        {
            "message": "Image uploaded",
            "student_id": student_code,
            "image_path": str(result["save_path"]),
            "embedding_saved": result["embedding_saved"],
            "embedding_id": record.id if record else None,
            "note": None
            if result["embedding_saved"]
            else "No embedding extracted (face not detected or insightface not installed). "
            "Image saved for training/fallback.",
        }
    )


def embedding_count(request, student_code: str):
    if request.method != "GET":
        return error("Method not allowed", 405)

    student = Student.objects.filter(student_id=student_code).first()
    if student is None:
        return error("Student not found", 404)

    count = FaceEmbedding.objects.filter(student=student).count()
    return json_response({"student_id": student_code, "embeddings": count})
