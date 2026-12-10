from django.shortcuts import redirect, render

from attendance.views.common import get_auth


def _student_context(auth: dict) -> dict:
    first = (auth.get("first_name") or "").strip()
    full_name = auth.get("full_name") or ""
    return {
        "user": auth,
        "avatar_letter": (first or full_name or "S")[:1].upper(),
    }


def home(request):
    auth = get_auth(request)
    if auth and auth.get("role") == "admin":
        return redirect("/admin-page")
    if auth and auth.get("role") == "student":
        return redirect("/student-page")
    return redirect("/login")


def login_page(request):
    auth = get_auth(request)
    # Only a signed-in student is bounced straight to their portal. An admin
    # session deliberately still sees the sign-in form, so switching accounts
    # or signing in as a student never lands on the admin dashboard.
    if auth and auth.get("role") == "student":
        return redirect("/student-page")
    return render(request, "login.html")


def register_page(request):
    return render(request, "register.html")


def student_page(request):
    auth = get_auth(request)
    if not auth or auth.get("role") != "student":
        return redirect("/login")
    return render(request, "student_portal.html", _student_context(auth))


def face_attendance_page(request):
    auth = get_auth(request)
    if not auth or auth.get("role") != "student":
        return redirect("/login")
    return render(request, "face_attendance.html", _student_context(auth))


def admin_page(request):
    auth = get_auth(request)
    if not auth or auth.get("role") != "admin":
        return redirect("/login")
    return render(request, "admin.html", {"user": auth})


# Legacy/internal pages (kept accessible for development)
def dashboard(request):
    return render(request, "index.html")


def students_page(request):
    return render(request, "students.html")


def attendance_page(request):
    return render(request, "attendance.html")


def live_page(request):
    return render(request, "live.html")
