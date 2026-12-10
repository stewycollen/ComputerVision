from pathlib import Path

from django.conf import settings
from django.views.decorators.csrf import csrf_exempt

from attendance.models import Student, User
from attendance.security import hash_password, verify_password
from attendance.views.common import error, get_auth, json_response, parse_json


@csrf_exempt
def register_student(request):
    if request.method != "POST":
        return error("Method not allowed", 405)

    payload = parse_json(request)
    if payload is None:
        return error("Invalid JSON body")

    student_id = (payload.get("student_id") or "").strip()
    first_name = (payload.get("first_name") or "").strip()
    last_name = (payload.get("last_name") or "").strip()
    password = payload.get("password") or ""

    if not student_id or not first_name or not last_name:
        return error("Student ID, first name and last name are required")
    if len(student_id) > 50:
        return error("Student ID is too long")
    if len(first_name) > 100 or len(last_name) > 100:
        return error("Name is too long")
    if len(password) < 4:
        return error("Password must be at least 4 characters")

    if Student.objects.filter(student_id=student_id).exists():
        return error("Student ID already registered")

    full_name = f"{first_name} {last_name}".strip()
    student = Student.objects.create(
        student_id=student_id,
        first_name=first_name,
        last_name=last_name,
        full_name=full_name,
        password_hash=hash_password(password),
    )
    Path(settings.DATA_DIR, "students", student.student_id).mkdir(
        parents=True, exist_ok=True
    )
    return json_response(
        {
            "message": "Registration successful",
            "student_id": student.student_id,
            "full_name": student.full_name,
        }
    )


def _ensure_admin() -> User:
    admin = User.objects.filter(username="admin").first()
    if admin is None:
        admin = User.objects.create(
            username="admin",
            password_hash=hash_password("1234"),
            role="admin",
            full_name="Administrator",
            is_active=True,
        )
    return admin


@csrf_exempt
def login_student(request):
    """Sign in a student, or an administrator using the same form.

    Students sign in with their student ID. Administrators sign in with their
    username (``admin``), and only valid admin credentials grant the admin
    role -- a student login never produces an admin session.
    """
    if request.method != "POST":
        return error("Method not allowed", 405)

    payload = parse_json(request)
    if payload is None:
        return error("Invalid JSON body")

    student_id = (payload.get("student_id") or "").strip()
    password = payload.get("password") or ""

    student = Student.objects.filter(student_id=student_id).first()
    if (
        student
        and student.password_hash
        and verify_password(password, student.password_hash)
    ):
        auth = {
            "role": "student",
            "student_db_id": student.id,
            "student_id": student.student_id,
            "full_name": student.full_name,
            "first_name": student.first_name,
            "last_name": student.last_name,
        }
        request.session["auth"] = auth
        return json_response({"message": "Login successful", **auth})

    # Fall back to administrator credentials. This keeps a single, student
    # facing sign-in form while still allowing admins to reach the dashboard.
    admin = _ensure_admin()
    if (
        admin.is_active
        and admin.password_hash
        and verify_password(password, admin.password_hash)
        and student_id == admin.username
    ):
        auth = {
            "role": "admin",
            "username": admin.username,
            "full_name": admin.full_name or "Administrator",
        }
        request.session["auth"] = auth
        return json_response({"message": "Login successful", **auth})

    return error("Invalid student ID or password", 401)


@csrf_exempt
def login_admin(request):
    if request.method != "POST":
        return error("Method not allowed", 405)

    payload = parse_json(request)
    if payload is None:
        return error("Invalid JSON body")

    username = (payload.get("username") or "").strip()
    password = payload.get("password") or ""

    admin = _ensure_admin()
    if (
        not admin.is_active
        or not admin.password_hash
        or username != admin.username
        or not verify_password(password, admin.password_hash)
    ):
        return error("Invalid admin username or password", 401)

    auth = {
        "role": "admin",
        "username": admin.username,
        "full_name": admin.full_name or "Administrator",
    }
    request.session["auth"] = auth
    return json_response({"message": "Admin login successful", **auth})


def me(request):
    auth = get_auth(request)
    if not auth:
        return json_response({"authenticated": False})
    return json_response({"authenticated": True, **auth})


@csrf_exempt
def logout(request):
    if request.method != "POST":
        return error("Method not allowed", 405)
    request.session.flush()
    return json_response({"message": "Logged out"})
