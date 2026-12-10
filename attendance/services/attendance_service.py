from django.db import transaction
from django.utils import timezone

from attendance.models import Attendance, ClassSession, Enrollment, Student


class AttendanceService:
    @staticmethod
    def is_enrolled(student_db_id: int, course_id: int) -> bool:
        return Enrollment.objects.filter(
            student_id=student_db_id, course_id=course_id
        ).exists()

    @staticmethod
    def has_recent_attendance(student_db_id: int, session_id: int):
        return Attendance.objects.filter(
            student_id=student_db_id, session_id=session_id
        ).first()

    @staticmethod
    @transaction.atomic
    def mark_attendance(
        *,
        student_db_id: int,
        session_id: int,
        status: str = "Present",
        confidence: float | None = None,
        source: str = "auto",
        note: str | None = None,
    ) -> tuple[Attendance, bool]:
        existing = AttendanceService.has_recent_attendance(
            student_db_id, session_id
        )
        if existing:
            return existing, False

        session = ClassSession.objects.filter(pk=session_id).first()
        if session is None:
            raise ValueError("Session not found")
        if session.status == "closed":
            raise ValueError("Session is closed")

        # Optional: ensure student is enrolled in the session's course
        # (skip if no enrollments exist for the course).
        enrolled_count = Enrollment.objects.filter(course_id=session.course_id).count()
        if enrolled_count > 0 and not AttendanceService.is_enrolled(
            student_db_id, session.course_id
        ):
            raise ValueError("Student is not enrolled in this course")

        record = Attendance.objects.create(
            student_id=student_db_id,
            session_id=session_id,
            status=status,
            confidence=confidence,
            source=source,
            note=note,
            timestamp=timezone.now(),
        )
        return record, True

    @staticmethod
    def get_session_attendance(session_id: int):
        return (
            Attendance.objects.filter(session_id=session_id)
            .select_related("student")
            .order_by("-timestamp")
        )

    @staticmethod
    def get_today_stats() -> dict:
        today = timezone.localdate()
        session_ids = list(
            ClassSession.objects.filter(session_date=today).values_list(
                "id", flat=True
            )
        )
        total_students = Student.objects.count()
        present_today = 0
        if session_ids:
            present_today = (
                Attendance.objects.filter(session_id__in=session_ids)
                .values("student_id")
                .distinct()
                .count()
            )
        absent_today = max(0, total_students - present_today)
        rate = (present_today / total_students * 100.0) if total_students else 0.0
        return {
            "total_students": total_students,
            "present_today": present_today,
            "absent_today": absent_today,
            "attendance_rate": round(rate, 2),
            "sessions_today": len(session_ids),
        }
