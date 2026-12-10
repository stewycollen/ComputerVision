from django.db import models
from django.utils import timezone


class Student(models.Model):
    student_id = models.CharField(max_length=50, unique=True, db_index=True)
    first_name = models.CharField(max_length=100, blank=True, default="")
    last_name = models.CharField(max_length=100, blank=True, default="")
    full_name = models.CharField(max_length=200)
    email = models.CharField(max_length=200, null=True, blank=True)
    registration_number = models.CharField(max_length=100, null=True, blank=True)
    password_hash = models.CharField(max_length=255, null=True, blank=True)
    created_at = models.DateTimeField(default=timezone.now)

    class Meta:
        db_table = "students"
        ordering = ["-created_at"]

    def __str__(self):
        return f"{self.student_id} - {self.full_name}"


class FaceEmbedding(models.Model):
    student = models.ForeignKey(
        Student, on_delete=models.CASCADE, related_name="embeddings"
    )
    model_version = models.CharField(max_length=100, default="insightface_buffalo_l")
    embedding = models.TextField()  # JSON-encoded vector
    image_path = models.CharField(max_length=500, null=True, blank=True)
    created_at = models.DateTimeField(default=timezone.now)

    class Meta:
        db_table = "face_embeddings"
        ordering = ["-created_at"]

    def __str__(self):
        return f"Embedding #{self.pk} for {self.student.student_id}"


class Course(models.Model):
    course_code = models.CharField(max_length=50, unique=True, db_index=True)
    course_name = models.CharField(max_length=200)

    class Meta:
        db_table = "courses"
        ordering = ["course_code"]

    def __str__(self):
        return f"{self.course_code} - {self.course_name}"


class Classroom(models.Model):
    room_name = models.CharField(max_length=100, unique=True)
    location = models.CharField(max_length=200, null=True, blank=True)

    class Meta:
        db_table = "classrooms"
        ordering = ["room_name"]

    def __str__(self):
        return self.room_name


class Lecturer(models.Model):
    full_name = models.CharField(max_length=200)
    email = models.CharField(max_length=200, null=True, blank=True)

    class Meta:
        db_table = "lecturers"

    def __str__(self):
        return self.full_name


class Enrollment(models.Model):
    student = models.ForeignKey(
        Student, on_delete=models.CASCADE, related_name="enrollments"
    )
    course = models.ForeignKey(
        Course, on_delete=models.CASCADE, related_name="enrollments"
    )

    class Meta:
        db_table = "enrollments"
        constraints = [
            models.UniqueConstraint(
                fields=["student", "course"], name="uq_student_course"
            )
        ]

    def __str__(self):
        return f"{self.student.student_id} -> {self.course.course_code}"


class ClassSession(models.Model):
    course = models.ForeignKey(
        Course, on_delete=models.CASCADE, related_name="sessions"
    )
    classroom = models.ForeignKey(
        Classroom,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="sessions",
    )
    session_date = models.DateField(default=timezone.localdate)
    start_time = models.TimeField(null=True, blank=True)
    end_time = models.TimeField(null=True, blank=True)
    status = models.CharField(max_length=30, default="open")  # open/closed

    class Meta:
        db_table = "class_sessions"
        ordering = ["-session_date", "-id"]

    def __str__(self):
        return f"Session #{self.pk} ({self.course.course_code}, {self.session_date})"


class Attendance(models.Model):
    student = models.ForeignKey(
        Student, on_delete=models.CASCADE, related_name="attendance_records"
    )
    session = models.ForeignKey(
        ClassSession, on_delete=models.CASCADE, related_name="attendance_records"
    )
    timestamp = models.DateTimeField(default=timezone.now)
    status = models.CharField(max_length=30, default="Present")
    confidence = models.FloatField(null=True, blank=True)
    source = models.CharField(max_length=50, default="auto")  # auto/manual
    note = models.CharField(max_length=500, null=True, blank=True)

    class Meta:
        db_table = "attendance"
        constraints = [
            models.UniqueConstraint(
                fields=["student", "session"], name="uq_attendance_student_session"
            )
        ]
        ordering = ["-timestamp"]

    def __str__(self):
        return f"{self.student.student_id} @ {self.session_id}: {self.status}"


class User(models.Model):
    username = models.CharField(max_length=100, unique=True, db_index=True)
    password_hash = models.CharField(max_length=255)
    role = models.CharField(max_length=30, default="lecturer")  # admin/lecturer
    full_name = models.CharField(max_length=200, null=True, blank=True)
    is_active = models.BooleanField(default=True)

    class Meta:
        db_table = "users"

    def __str__(self):
        return self.username


class AuditLog(models.Model):
    user = models.ForeignKey(
        User, on_delete=models.SET_NULL, null=True, blank=True, related_name="audit_logs"
    )
    action = models.CharField(max_length=200)
    details = models.TextField(null=True, blank=True)
    timestamp = models.DateTimeField(default=timezone.now)

    class Meta:
        db_table = "audit_logs"
        ordering = ["-timestamp"]

    def __str__(self):
        return self.action
