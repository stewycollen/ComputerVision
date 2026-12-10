import io
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
from django.conf import settings
from django.http import HttpResponse
from django.views.decorators.csrf import csrf_exempt

from attendance.models import Attendance, ClassSession, FaceEmbedding, Student
from attendance.services.attendance_service import AttendanceService
from attendance.services.face_engine import face_engine
from attendance.views.common import error, json_response, parse_json

REPORT_COLUMNS = [
    "id",
    "student_code",
    "student_name",
    "course_code",
    "course_name",
    "session_id",
    "session_date",
    "timestamp",
    "status",
    "confidence",
    "source",
    "note",
]


def _load_enrolled_embeddings():
    enrolled = []
    rows = FaceEmbedding.objects.select_related("student").all()
    for emb_row in rows:
        try:
            vec = face_engine.embedding_from_json(emb_row.embedding)
        except Exception:
            continue
        student = emb_row.student
        enrolled.append((student.student_id, student.full_name, vec))
    return enrolled


def _attendance_rows(session_id=None):
    queryset = Attendance.objects.select_related(
        "student", "session__course"
    ).order_by("-timestamp")
    if session_id:
        queryset = queryset.filter(session_id=session_id)

    rows = []
    for a in queryset:
        sess = a.session
        course = sess.course
        rows.append(
            {
                "id": a.id,
                "student_code": a.student.student_id,
                "student_name": a.student.full_name,
                "course_code": course.course_code,
                "course_name": course.course_name,
                "session_id": sess.id,
                "session_date": str(sess.session_date),
                "timestamp": a.timestamp.isoformat() if a.timestamp else None,
                "status": a.status,
                "confidence": a.confidence,
                "source": a.source,
                "note": a.note,
            }
        )
    return rows


@csrf_exempt
def recognize_and_mark(request):
    if request.method != "POST":
        return error("Method not allowed", 405)

    try:
        session_id = int(request.GET.get("session_id", ""))
    except (TypeError, ValueError):
        return error("session_id is required")

    session = ClassSession.objects.filter(pk=session_id).first()
    if session is None:
        return error("Session not found", 404)

    uploaded = request.FILES.get("file")
    if uploaded is None:
        return error("No file uploaded")
    if uploaded.content_type not in {"image/jpeg", "image/png"}:
        return error("Only JPEG and PNG images are accepted")

    image = cv2.imdecode(
        np.frombuffer(uploaded.read(), np.uint8), cv2.IMREAD_COLOR
    )
    if image is None:
        return error("Invalid image")

    faces = face_engine.detect_and_extract(image)
    if not faces:
        return json_response({"message": "No faces detected", "results": []})

    enrolled = _load_enrolled_embeddings()
    results = []

    for face in faces:
        result = {
            "box": [int(v) for v in face.box],
            "status": "unknown",
            "student_id": None,
            "full_name": None,
            "confidence": 0.0,
            "attendance_marked": False,
        }

        # Preferred path: embedding similarity (InsightFace/ArcFace)
        if face.embedding is not None and enrolled:
            code, name, score = face_engine.match_embedding(
                face.embedding, enrolled, settings.SIMILARITY_THRESHOLD
            )
            result["confidence"] = round(float(score), 4)
            if code:
                student = Student.objects.filter(student_id=code).first()
                if student:
                    try:
                        record, created = AttendanceService.mark_attendance(
                            student_db_id=student.id,
                            session_id=session_id,
                            status="Present",
                            confidence=float(score),
                            source="auto",
                        )
                        result.update(
                            {
                                "status": "recognized",
                                "student_id": code,
                                "full_name": name,
                                "attendance_marked": created,
                                "attendance_id": record.id,
                                "timestamp": record.timestamp.isoformat()
                                if record.timestamp
                                else None,
                            }
                        )
                    except ValueError as exc:
                        result.update(
                            {
                                "status": "error",
                                "student_id": code,
                                "full_name": name,
                                "error": str(exc),
                            }
                        )
            else:
                result["status"] = "low_confidence_or_unknown"
        else:
            # Fallback path: no embeddings available
            result["status"] = "no_embedding_model"
            result["note"] = (
                "No embedding model available. Install insightface+onnxruntime "
                "and register student embeddings."
            )

        results.append(result)

    return json_response(
        {
            "message": "Recognition completed",
            "session_id": session_id,
            "faces_detected": len(faces),
            "results": results,
        }
    )


@csrf_exempt
def mark_attendance_manual(request):
    if request.method != "POST":
        return error("Method not allowed", 405)

    payload = parse_json(request)
    if payload is None:
        return error("Invalid JSON body")

    student = Student.objects.filter(
        student_id=payload.get("student_code")
    ).first()
    if student is None:
        return error("Student not found", 404)

    try:
        record, created = AttendanceService.mark_attendance(
            student_db_id=student.id,
            session_id=payload.get("session_id"),
            status=payload.get("status", "Present"),
            confidence=payload.get("confidence"),
            source=payload.get("source", "auto"),
        )
    except ValueError as exc:
        return error(str(exc))

    return json_response(
        {
            "message": "Attendance marked" if created else "Attendance already exists",
            "attendance_id": record.id,
            "created": created,
        }
    )


def list_attendance(request):
    if request.method != "GET":
        return error("Method not allowed", 405)
    session_id = request.GET.get("session_id")
    return json_response(_attendance_rows(session_id=session_id))


@csrf_exempt
def correct_attendance(request, attendance_id: int):
    if request.method not in {"PUT", "PATCH"}:
        return error("Method not allowed", 405)

    payload = parse_json(request)
    if payload is None:
        return error("Invalid JSON body")

    record = Attendance.objects.filter(pk=attendance_id).first()
    if record is None:
        return error("Attendance record not found", 404)

    record.status = payload.get("status", record.status)
    record.note = payload.get("note")
    record.source = "manual"
    record.save(update_fields=["status", "note", "source"])
    return json_response(
        {"message": "Attendance updated", "id": record.id, "status": record.status}
    )


def stats(request):
    if request.method != "GET":
        return error("Method not allowed", 405)
    return json_response(AttendanceService.get_today_stats())


def _report_response(rows, export_format: str) -> HttpResponse:
    df = pd.DataFrame(rows)
    if df.empty:
        df = pd.DataFrame(columns=REPORT_COLUMNS)

    stamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    if export_format == "csv":
        buf = io.StringIO()
        df.to_csv(buf, index=False)
        response = HttpResponse(buf.getvalue(), content_type="text/csv")
        filename = f"attendance_report_{stamp}.csv"
    else:
        out = io.BytesIO()
        with pd.ExcelWriter(out, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name="Attendance")
        response = HttpResponse(
            out.getvalue(),
            content_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
        filename = f"attendance_report_{stamp}.xlsx"

    response["Content-Disposition"] = f"attachment; filename={filename}"
    return response


def export_report_csv(request):
    if request.method != "GET":
        return error("Method not allowed", 405)
    return _report_response(
        _attendance_rows(request.GET.get("session_id")), "csv"
    )


def export_report_xlsx(request):
    if request.method != "GET":
        return error("Method not allowed", 405)
    return _report_response(
        _attendance_rows(request.GET.get("session_id")), "xlsx"
    )
