from django.contrib import admin

from attendance.models import (
    Attendance,
    AuditLog,
    ClassSession,
    Classroom,
    Course,
    Enrollment,
    FaceEmbedding,
    Lecturer,
    Student,
    User,
)


@admin.register(Student)
class StudentAdmin(admin.ModelAdmin):
    list_display = ("student_id", "full_name", "email", "created_at")
    search_fields = ("student_id", "full_name", "email")


@admin.register(FaceEmbedding)
class FaceEmbeddingAdmin(admin.ModelAdmin):
    list_display = ("id", "student", "model_version", "created_at")
    search_fields = ("student__student_id",)


@admin.register(Course)
class CourseAdmin(admin.ModelAdmin):
    list_display = ("course_code", "course_name")
    search_fields = ("course_code", "course_name")


@admin.register(Classroom)
class ClassroomAdmin(admin.ModelAdmin):
    list_display = ("room_name", "location")


@admin.register(Lecturer)
class LecturerAdmin(admin.ModelAdmin):
    list_display = ("full_name", "email")


@admin.register(Enrollment)
class EnrollmentAdmin(admin.ModelAdmin):
    list_display = ("student", "course")
    search_fields = ("student__student_id", "course__course_code")


@admin.register(ClassSession)
class ClassSessionAdmin(admin.ModelAdmin):
    list_display = ("id", "course", "classroom", "session_date", "status")
    list_filter = ("status", "course")
    search_fields = ("course__course_code",)


@admin.register(Attendance)
class AttendanceAdmin(admin.ModelAdmin):
    list_display = (
        "id",
        "student",
        "session",
        "status",
        "confidence",
        "source",
        "timestamp",
    )
    list_filter = ("status", "source")
    search_fields = ("student__student_id", "student__full_name")


@admin.register(User)
class UserAdmin(admin.ModelAdmin):
    list_display = ("username", "role", "full_name", "is_active")
    list_filter = ("role", "is_active")


@admin.register(AuditLog)
class AuditLogAdmin(admin.ModelAdmin):
    list_display = ("id", "user", "action", "timestamp")
    search_fields = ("action", "details")
