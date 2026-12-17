"""Bring historical attendance confidences into the per-student attempt log.

The old portal endpoint stored the accepted match score on the attendance row
but did not persist the recognition trial itself.  This migration imports those
real scores so per-student metrics can include recognition events that happened
before the attempt log existed.  It does not invent impostor scores.
"""
import json

from django.db import migrations


def backfill(apps, schema_editor):
    Attendance = apps.get_model("attendance", "Attendance")
    RecognitionAttempt = apps.get_model("attendance", "RecognitionAttempt")

    rows = (
        Attendance.objects.filter(source="auto", confidence__isnull=False)
        .select_related("student", "session")
        .order_by("timestamp", "id")
    )
    for attendance in rows:
        student = attendance.student
        confidence = float(attendance.confidence)
        RecognitionAttempt.objects.create(
            student=student,
            session=attendance.session,
            timestamp=attendance.timestamp,
            source="backfill",
            status="recognized",
            detected_faces=1,
            best_student=student,
            best_similarity=confidence,
            own_similarity=confidence,
            impostor_similarity=None,
            scores_by_student=json.dumps({student.student_id: confidence}),
            accepted_as_self=True,
            attendance_marked=True,
            note=(
                "Imported from attendance record #%s. The stored attendance "
                "confidence is the genuine similarity recorded at check-in."
                % attendance.pk
            ),
        )


def unbackfill(apps, schema_editor):
    RecognitionAttempt = apps.get_model("attendance", "RecognitionAttempt")
    RecognitionAttempt.objects.filter(source="backfill").delete()


class Migration(migrations.Migration):

    dependencies = [
        ("attendance", "0004_recognitionattempt"),
    ]

    operations = [
        migrations.RunPython(backfill, unbackfill),
    ]
