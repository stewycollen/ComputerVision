from django.urls import path, re_path

from attendance.views import admin_api, attendance, auth, courses, pages, portal, students
from attendance.views.common import json_response


def health(request):
    from django.conf import settings

    return json_response({"status": "ok", "app": settings.APP_NAME})


urlpatterns = [
    path("health", health),
    path("health/", health),
    # Pages
    path("", pages.home),
    path("login", pages.login_page),
    path("login/", pages.login_page),
    path("register", pages.register_page),
    path("register/", pages.register_page),
    path("dashboard", pages.dashboard),
    path("dashboard/", pages.dashboard),
    path("students-page", pages.students_page),
    path("students-page/", pages.students_page),
    path("attendance-page", pages.attendance_page),
    path("attendance-page/", pages.attendance_page),
    path("student-page", pages.student_page),
    path("student-page/", pages.student_page),
    path("face-attendance", pages.face_attendance_page),
    path("face-attendance/", pages.face_attendance_page),
    path("admin-page", pages.admin_page),
    path("admin-page/", pages.admin_page),
    # Auth API
    re_path(r"^auth/register/?$", auth.register_student),
    re_path(r"^auth/login/?$", auth.login_student),
    re_path(r"^auth/admin/login/?$", auth.login_admin),
    re_path(r"^auth/me/?$", auth.me),
    re_path(r"^auth/logout/?$", auth.logout),
    # Students API
    re_path(r"^students/?$", students.students_collection),
    re_path(
        r"^students/(?P<student_code>[^/]+)/images/?$",
        students.upload_student_image,
    ),
    re_path(
        r"^students/(?P<student_code>[^/]+)/embeddings/count/?$",
        students.embedding_count,
    ),
    re_path(
        r"^students/(?P<student_code>[^/]+)/?$", students.student_detail
    ),
    # Courses, classrooms, enrollments, sessions
    re_path(r"^courses/?$", courses.courses_collection),
    re_path(r"^classrooms/?$", courses.classrooms_collection),
    re_path(r"^enrollments/?$", courses.enrollments_collection),
    re_path(r"^sessions/?$", courses.sessions_collection),
    re_path(
        r"^sessions/(?P<session_id>\d+)/close/?$", courses.close_session
    ),
    # Attendance API
    re_path(r"^attendance/recognize/?$", attendance.recognize_and_mark),
    re_path(r"^attendance/mark/?$", attendance.mark_attendance_manual),
    re_path(r"^attendance/stats/?$", attendance.stats),
    re_path(r"^attendance/report\.csv/?$", attendance.export_report_csv),
    re_path(r"^attendance/report\.xlsx/?$", attendance.export_report_xlsx),
    re_path(r"^attendance/?$", attendance.list_attendance),
    re_path(
        r"^attendance/(?P<attendance_id>\d+)/?$",
        attendance.correct_attendance,
    ),
    # Admin API (custom endpoints; Django admin lives at /django-admin/)
    re_path(r"^admin/students/?$", admin_api.admin_list_students),
    re_path(
        r"^admin/students/create/?$",
        admin_api.admin_student_create,
    ),
    re_path(
        r"^admin/students/(?P<student_code>[^/]+)/?$",
        admin_api.admin_student_detail,
    ),

    re_path(r"^admin/courses/?$", admin_api.admin_courses),
    re_path(
        r"^admin/courses/(?P<course_id>\d+)/?$",
        admin_api.admin_course_detail,
    ),
    re_path(r"^admin/enrollments/?$", admin_api.admin_enrollments),
    re_path(r"^admin/metrics/?$", admin_api.admin_metrics),
    re_path(r"^admin/face-metrics/?$", admin_api.admin_face_metrics),
    re_path(
        r"^admin/face-metrics/(?P<student_code>[^/]+)/?$",
        admin_api.admin_face_metrics_student,
    ),
    re_path(r"^admin/face-image/?$", admin_api.admin_face_image),
    re_path(
        r"^admin/students/(?P<student_code>[^/]+)/comparison-identities/?$",
        admin_api.admin_student_comparison_identities,
    ),
    re_path(
        r"^admin/comparison-identities/(?P<identity_id>\d+)/image/?$",
        admin_api.admin_comparison_image,
    ),
    re_path(
        r"^admin/comparison-identities/(?P<identity_id>\d+)/?$",
        admin_api.admin_comparison_identity,
    ),
    # Student portal API
    re_path(r"^portal/me/?$", portal.my_profile),
    re_path(r"^portal/courses/?$", portal.my_courses),
    re_path(r"^portal/sessions/?$", portal.my_sessions),
    re_path(
        r"^portal/attendance/recognize/?$", portal.recognize_for_me
    ),
    re_path(r"^portal/attendance/?$", portal.my_attendance),
    re_path(r"^portal/face-image/?$", portal.upload_my_face),
    re_path(r"^portal/face-status/?$", portal.my_face_status),
    re_path(
        r"^portal/comparison-identities/?$",
        portal.my_comparison_identities,
    ),
    re_path(
        r"^portal/comparison-identities/upload/?$",
        portal.upload_comparison_identity,
    ),
    re_path(
        r"^portal/comparison-identities/(?P<identity_id>\d+)/image/?$",
        portal.comparison_identity_image,
    ),
    re_path(
        r"^portal/comparison-identities/(?P<identity_id>\d+)/?$",
        portal.remove_comparison_identity,
    ),
]
