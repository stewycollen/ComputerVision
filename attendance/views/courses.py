from datetime import date, time

from django.views.decorators.csrf import csrf_exempt

from attendance.models import (
    ClassSession,
    Classroom,
    Course,
    Enrollment,
    Student,
)
from attendance.views.common import error, json_response, parse_json


def course_to_dict(course: Course) -> dict:
    return {
        "id": course.id,
        "course_code": course.course_code,
        "course_name": course.course_name,
    }


def classroom_to_dict(room: Classroom) -> dict:
    return {"id": room.id, "room_name": room.room_name, "location": room.location}


def session_to_dict(session: ClassSession) -> dict:
    return {
        "id": session.id,
        "course_id": session.course_id,
        "classroom_id": session.classroom_id,
        "session_date": session.session_date,
        "start_time": session.start_time,
        "end_time": session.end_time,
        "status": session.status,
    }


def _parse_date(value):
    if not value:
        return date.today()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value))


def _parse_time(value):
    if not value:
        return None
    if isinstance(value, time):
        return value
    return time.fromisoformat(str(value))


@csrf_exempt
def courses_collection(request):
    if request.method == "GET":
        courses = Course.objects.order_by("course_code")
        return json_response([course_to_dict(c) for c in courses])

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
        return json_response(course_to_dict(course))

    return error("Method not allowed", 405)


@csrf_exempt
def classrooms_collection(request):
    if request.method == "GET":
        rooms = Classroom.objects.order_by("room_name")
        return json_response([classroom_to_dict(r) for r in rooms])

    if request.method == "POST":
        payload = parse_json(request)
        if payload is None:
            return error("Invalid JSON body")
        room_name = (payload.get("room_name") or "").strip()
        if not room_name:
            return error("Room name is required")
        if Classroom.objects.filter(room_name=room_name).exists():
            return error("Classroom already exists")
        room = Classroom.objects.create(
            room_name=room_name, location=(payload.get("location") or None)
        )
        return json_response(classroom_to_dict(room))

    return error("Method not allowed", 405)


@csrf_exempt
def enrollments_collection(request):
    if request.method != "POST":
        return error("Method not allowed", 405)

    payload = parse_json(request)
    if payload is None:
        return error("Invalid JSON body")

    student = Student.objects.filter(pk=payload.get("student_id")).first()
    course = Course.objects.filter(pk=payload.get("course_id")).first()
    if student is None or course is None:
        return error("Student or course not found", 404)

    enrollment, created = Enrollment.objects.get_or_create(
        student=student, course=course
    )
    if not created:
        return json_response(
            {"message": "Student already enrolled", "enrollment_id": enrollment.id}
        )
    return json_response(
        {"message": "Student enrolled", "enrollment_id": enrollment.id}
    )


@csrf_exempt
def sessions_collection(request):
    if request.method == "GET":
        sessions = ClassSession.objects.order_by("-session_date", "-id")
        return json_response([session_to_dict(s) for s in sessions])

    if request.method == "POST":
        payload = parse_json(request)
        if payload is None:
            return error("Invalid JSON body")

        course = Course.objects.filter(pk=payload.get("course_id")).first()
        if course is None:
            return error("Course not found", 404)

        classroom = None
        classroom_id = payload.get("classroom_id")
        if classroom_id:
            classroom = Classroom.objects.filter(pk=classroom_id).first()
            if classroom is None:
                return error("Classroom not found", 404)

        try:
            session_date = _parse_date(payload.get("session_date"))
            start_time = _parse_time(payload.get("start_time"))
            end_time = _parse_time(payload.get("end_time"))
        except ValueError:
            return error("Invalid date or time format")

        session = ClassSession.objects.create(
            course=course,
            classroom=classroom,
            session_date=session_date,
            start_time=start_time,
            end_time=end_time,
        )
        return json_response(session_to_dict(session))

    return error("Method not allowed", 405)


@csrf_exempt
def close_session(request, session_id: int):
    if request.method != "POST":
        return error("Method not allowed", 405)

    session = ClassSession.objects.filter(pk=session_id).first()
    if session is None:
        return error("Session not found", 404)

    session.status = "closed"
    session.save(update_fields=["status"])
    return json_response({"message": "Session closed", "session_id": session_id})
