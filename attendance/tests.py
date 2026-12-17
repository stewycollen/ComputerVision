import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import Client, TestCase, override_settings

from attendance.models import (
    Attendance,
    ClassSession,
    Course,
    Enrollment,
    EvaluationFace,
    FaceEmbedding,
    RecognitionAttempt,
    Student,
)
from attendance.services.face_engine import DetectedFace
from attendance.services.face_upload import store_face_image
from attendance.services.image_quality import analyse_image
from attendance.services.recognition_metrics import (
    build_face_metrics,
    build_student_face_metrics,
    build_student_roster,
)


class ImageQualityTests(TestCase):
    def test_quality_analysis_returns_bounded_scores(self):
        import cv2
        import numpy as np

        image = np.full((480, 640, 3), 127, dtype=np.uint8)
        cv2.circle(image, (320, 240), 110, (210, 180, 160), -1)
        result = analyse_image(image, box=(210, 130, 220, 220))

        self.assertIsNotNone(result["quality_score"])
        self.assertGreaterEqual(result["quality_score"], 0)
        self.assertLessEqual(result["quality_score"], 100)
        self.assertEqual(result["width"], 640)
        self.assertEqual(result["height"], 480)
        self.assertIsNotNone(result["face_ratio"])


class RecognitionMetricsTests(TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)
        self.override = override_settings(DATA_DIR=Path(self.tempdir.name))
        self.override.enable()
        self.addCleanup(self.override.disable)

        alice = Student.objects.create(student_id="A001", full_name="Alice Example")
        bob = Student.objects.create(student_id="B002", full_name="Bob Example")

        vectors = {
            alice: ([1.0, 0.0, 0.0], [0.98, 0.2, 0.0]),
            bob: ([0.0, 1.0, 0.0], [0.1, 0.98, 0.0]),
        }
        for student, embeddings in vectors.items():
            for vector in embeddings:
                FaceEmbedding.objects.create(
                    student=student,
                    embedding=json.dumps(vector),
                    model_version="test_model",
                )

    def test_pairwise_metrics_are_computed_from_enrolled_embeddings(self):
        metrics = build_face_metrics()

        self.assertEqual(metrics["verification"]["genuine_pairs"], 2)
        self.assertEqual(metrics["verification"]["impostor_pairs"], 4)
        self.assertEqual(metrics["verification"]["accuracy"], 100.0)
        self.assertEqual(metrics["verification"]["far"], 0.0)
        self.assertEqual(metrics["verification"]["frr"], 0.0)
        self.assertEqual(metrics["verification"]["roc_auc"], 100.0)
        self.assertEqual(metrics["identification"]["probes"], 4)
        self.assertEqual(metrics["identification"]["rank1"], 100.0)
        self.assertEqual(metrics["identification"]["rank5"], 100.0)
        self.assertEqual(metrics["data_status"]["state"], "limited")
        self.assertGreater(metrics["verification"]["avg_genuine_similarity"], 0.9)
        self.assertLess(metrics["verification"]["avg_impostor_similarity"], 0.45)

    def test_pairwise_metrics_do_not_invent_values_without_pairs(self):
        FaceEmbedding.objects.filter(student__student_id="B002").delete()
        keep = FaceEmbedding.objects.filter(student__student_id="A001").order_by("id").first()
        FaceEmbedding.objects.filter(student__student_id="A001").exclude(pk=keep.pk).delete()

        metrics = build_face_metrics()

        self.assertEqual(metrics["verification"]["genuine_pairs"], 0)
        self.assertEqual(metrics["verification"]["impostor_pairs"], 0)
        self.assertIsNone(metrics["verification"]["accuracy"])
        self.assertIsNone(metrics["verification"]["eer"])
        self.assertIsNone(metrics["verification"]["roc_auc"])
        self.assertIsNone(metrics["identification"]["rank1"])
        self.assertEqual(metrics["data_status"]["state"], "needs_genuine_pairs")


class PerStudentMetricsTests(TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)
        self.override = override_settings(DATA_DIR=Path(self.tempdir.name))
        self.override.enable()
        self.addCleanup(self.override.disable)

        self.alice = Student.objects.create(student_id="A001", full_name="Alice Example")
        self.bob = Student.objects.create(student_id="B002", full_name="Bob Example")

        vectors = {
            self.alice: ([1.0, 0.0, 0.0], [0.98, 0.2, 0.0]),
            self.bob: ([0.0, 1.0, 0.0], [0.1, 0.98, 0.0]),
        }
        for student, embeddings in vectors.items():
            for vector in embeddings:
                FaceEmbedding.objects.create(
                    student=student,
                    embedding=json.dumps(vector),
                    model_version="test_model",
                )

    def test_student_roster_lists_each_student_with_their_own_evidence(self):
        roster = build_student_roster()
        by_code = {item["student_id"]: item for item in roster["students"]}

        self.assertEqual(roster["counts"]["students"], 2)
        self.assertEqual(roster["counts"]["with_face"], 2)
        self.assertEqual(by_code["A001"]["reference_embeddings"], 2)
        self.assertEqual(by_code["A001"]["portal_attempts"], 0)
        self.assertEqual(by_code["A001"]["genuine_trials"], 1)
        self.assertEqual(by_code["A001"]["impostor_trials"], 4)
        self.assertEqual(by_code["A001"]["readiness"]["state"], "limited")
        self.assertNotIn("verification", roster)

    def test_student_detail_combines_reference_pairs_with_portal_trials(self):
        RecognitionAttempt.objects.create(
            student=self.alice,
            status="recognized",
            detected_faces=1,
            threshold=0.45,
            best_student=self.alice,
            best_similarity=0.97,
            own_similarity=0.97,
            impostor_similarity=0.08,
            scores_by_student=json.dumps({"A001": 0.97, "B002": 0.08}),
            accepted_as_self=True,
            attendance_marked=True,
        )

        metrics = build_student_face_metrics("A001")

        self.assertIsNotNone(metrics)
        self.assertEqual(metrics["student"]["student_id"], "A001")
        self.assertEqual(metrics["summary"]["reference_embeddings"], 2)
        self.assertEqual(metrics["summary"]["portal_attempts"], 1)
        self.assertEqual(metrics["verification"]["reference_genuine_pairs"], 1)
        self.assertEqual(metrics["verification"]["reference_impostor_pairs"], 4)
        self.assertEqual(metrics["verification"]["portal_genuine_trials"], 1)
        self.assertEqual(metrics["verification"]["portal_impostor_trials"], 1)
        self.assertEqual(metrics["verification"]["genuine_trials"], 2)
        self.assertEqual(metrics["verification"]["impostor_trials"], 5)
        self.assertEqual(metrics["verification"]["accuracy"], 100.0)
        self.assertEqual(metrics["verification"]["far"], 0.0)
        self.assertEqual(metrics["verification"]["frr"], 0.0)
        self.assertEqual(metrics["verification"]["roc_auc"], 100.0)
        self.assertEqual(metrics["identification"]["rank1"], 100.0)
        self.assertEqual(metrics["identification"]["probes"], 3)
        self.assertEqual(metrics["attempts"][0]["evaluation_role"], "genuine")
        self.assertEqual(metrics["readiness"]["state"], "limited")

    def test_identity_mismatch_attempt_is_counted_as_impostor_evidence(self):
        RecognitionAttempt.objects.create(
            student=self.alice,
            status="identity_mismatch",
            detected_faces=1,
            threshold=0.45,
            best_student=self.bob,
            best_similarity=0.81,
            own_similarity=0.19,
            impostor_similarity=0.81,
            scores_by_student=json.dumps({"A001": 0.19, "B002": 0.81}),
            accepted_as_self=False,
        )

        metrics = build_student_face_metrics("A001")

        self.assertEqual(metrics["verification"]["portal_genuine_trials"], 0)
        self.assertEqual(metrics["verification"]["portal_impostor_trials"], 1)
        self.assertEqual(metrics["verification"]["genuine_trials"], 1)
        self.assertEqual(metrics["verification"]["impostor_trials"], 5)
        self.assertEqual(metrics["attempts"][0]["evaluation_role"], "impostor")
        self.assertEqual(metrics["identification"]["portal_probes"], 0)


class EvaluationCohortMetricsTests(TestCase):
    """A single student can still be benchmarked against external identities."""

    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)
        self.override = override_settings(DATA_DIR=Path(self.tempdir.name))
        self.override.enable()
        self.addCleanup(self.override.disable)

        self.alice = Student.objects.create(student_id="A001", full_name="Alice Example")
        for vector in ([1.0, 0.0, 0.0], [0.98, 0.2, 0.0]):
            FaceEmbedding.objects.create(
                student=self.alice,
                embedding=json.dumps(vector),
                model_version="test_model",
            )

        cohort = {
            "obama": ([0.0, 1.0, 0.0], [0.1, 0.9, 0.0]),
            "biden": ([0.0, 0.0, 1.0], [0.05, 0.0, 0.95]),
        }
        for label, vectors in cohort.items():
            for index, vector in enumerate(vectors):
                EvaluationFace.objects.create(
                    label=label,
                    display_name=label.title(),
                    source="evaluation_cohort",
                    image_path=str(
                        Path(self.tempdir.name) / "evaluation" / f"{label}_{index}.jpg"
                    ),
                    embedding=json.dumps(vector),
                    model_version="test_model",
                )

    def test_external_cohort_supplies_impostor_trials_and_rank_gallery(self):
        metrics = build_student_face_metrics("A001")

        self.assertEqual(metrics["verification"]["genuine_trials"], 1)
        self.assertEqual(metrics["verification"]["impostor_trials"], 8)
        self.assertIsNotNone(metrics["verification"]["accuracy"])
        self.assertIsNotNone(metrics["verification"]["roc_auc"])
        self.assertIsNotNone(metrics["verification"]["similarity_margin"])
        self.assertGreater(metrics["verification"]["similarity_margin"], 0)
        self.assertEqual(metrics["identification"]["identity_count"], 3)
        self.assertEqual(metrics["identification"]["rank1"], 100.0)
        self.assertEqual(metrics["evaluation_cohort"]["identities"], 2)
        self.assertEqual(metrics["evaluation_cohort"]["images"], 4)
        self.assertEqual(metrics["readiness"]["evaluation_identities"], 2)
        self.assertEqual(metrics["readiness"]["state"], "limited")

        roster = build_student_roster()
        self.assertEqual(roster["counts"]["evaluation_identities"], 2)
        self.assertEqual(roster["counts"]["evaluation_images"], 4)

    def test_evaluation_faces_never_appear_as_students(self):
        roster = build_student_roster()

        self.assertEqual(roster["counts"]["students"], 1)
        self.assertEqual(
            [item["student_id"] for item in roster["students"]], ["A001"]
        )


class AttemptCaptureMetadataTests(TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)
        self.override = override_settings(DATA_DIR=Path(self.tempdir.name))
        self.override.enable()
        self.addCleanup(self.override.disable)

        self.student = Student.objects.create(
            student_id="A001", full_name="Alice Example"
        )
        FaceEmbedding.objects.create(
            student=self.student,
            embedding=json.dumps([1.0, 0.0, 0.0]),
            model_version="test_model",
        )
        RecognitionAttempt.objects.create(
            student=self.student,
            status="recognized",
            detected_faces=1,
            threshold=0.45,
            best_student=self.student,
            best_similarity=0.97,
            own_similarity=0.97,
            impostor_similarity=None,
            scores_by_student=json.dumps({"A001": 0.97}),
            accepted_as_self=True,
            detection_score=0.91,
            face_box=json.dumps([10, 20, 100, 50]),
            quality_score=88.5,
            blur_score=410.2,
            brightness=129.4,
            contrast=61.3,
            image_width=200,
            image_height=100,
            inference_ms=44.2,
        )

    def test_attempt_exposes_threshold_margin_face_area_and_capture_quality(self):
        metrics = build_student_face_metrics("A001")
        attempt = metrics["attempts"][0]

        self.assertAlmostEqual(attempt["threshold_margin"], 0.52)
        self.assertAlmostEqual(attempt["face_area"], 25.0)
        self.assertTrue(attempt["capture_metadata"])
        capture = metrics["detection"]["attempt_capture"]
        self.assertEqual(capture["scored_attempts"], 1)
        self.assertEqual(capture["capture_basis"], "stored portal capture frames")
        self.assertAlmostEqual(capture["avg_quality_score"], 88.5)
        self.assertAlmostEqual(capture["avg_face_area"], 25.0)
        self.assertAlmostEqual(capture["avg_blur_variance"], 410.2)
        self.assertAlmostEqual(capture["avg_brightness"], 129.4)
        self.assertAlmostEqual(capture["avg_contrast"], 61.3)


class AdminFaceEndpointsTests(TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)
        self.override = override_settings(DATA_DIR=Path(self.tempdir.name))
        self.override.enable()
        self.addCleanup(self.override.disable)

        import cv2
        import numpy as np

        student_dir = Path(self.tempdir.name) / "students" / "A001"
        student_dir.mkdir(parents=True)
        photo_path = student_dir / "photo.png"
        cv2.imwrite(str(photo_path), np.full((64, 64, 3), 127, dtype=np.uint8))
        student = Student.objects.create(student_id="A001", full_name="Alice Example")
        FaceEmbedding.objects.create(
            student=student,
            embedding=json.dumps([1.0, 0.0, 0.0]),
            image_path=str(photo_path),
        )

        self.client = Client()
        session = self.client.session
        session["auth"] = {
            "role": "admin",
            "username": "admin",
            "full_name": "Administrator",
        }
        session.save()

    def test_face_metrics_require_an_admin_session(self):
        anonymous = Client()
        response = anonymous.get("/admin/face-metrics")
        self.assertEqual(response.status_code, 401)

    def test_face_metrics_payload_is_complete(self):
        response = self.client.get("/admin/face-metrics")
        self.assertEqual(response.status_code, 200)
        payload = response.json()

        for key in (
            "threshold",
            "students",
            "counts",
            "latest_upload",
            "model_config",
        ):
            self.assertIn(key, payload)
        self.assertNotIn("verification", payload)
        self.assertEqual(payload["counts"]["students"], 1)
        self.assertEqual(payload["students"][0]["student_id"], "A001")
        self.assertEqual(payload["students"][0]["reference_embeddings"], 1)
        self.assertIn("readiness", payload["students"][0])
        self.assertIn(
            "metrics_computable", payload["students"][0]["readiness"]
        )

    def test_student_face_metrics_detail_is_complete(self):
        response = self.client.get("/admin/face-metrics/A001")
        self.assertEqual(response.status_code, 200)
        payload = response.json()

        for key in (
            "student",
            "summary",
            "readiness",
            "verification",
            "identification",
            "detection",
            "system",
            "gallery",
            "attempts",
            "comparison_identities",
            "model_config",
        ):
            self.assertIn(key, payload)
        self.assertEqual(payload["student"]["student_id"], "A001")
        self.assertEqual(payload["summary"]["uploaded_images"], 1)
        self.assertEqual(payload["summary"]["reference_embeddings"], 1)
        self.assertEqual(payload["gallery"][0]["student_id"], "A001")
        self.assertTrue(payload["gallery"][0]["embedded"])
        self.assertEqual(payload["attempts"], [])

    def test_student_face_metrics_detail_returns_404_for_unknown_student(self):
        response = self.client.get("/admin/face-metrics/UNKNOWN")
        self.assertEqual(response.status_code, 404)

    def test_face_image_is_served_only_from_the_students_root(self):
        response = self.client.get(
            "/admin/face-image", {"path": "students/A001/photo.png"}
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response["Content-Type"], "image/png")
        self.assertEqual(response["X-Content-Type-Options"], "nosniff")

    def test_jfif_uploads_are_listed_and_served(self):
        import cv2
        import numpy as np

        ok, buffer = cv2.imencode(".jpg", np.full((48, 48, 3), 90, dtype=np.uint8))
        self.assertTrue(ok)
        portrait = Path(self.tempdir.name) / "students" / "A001" / "portrait.jfif"
        portrait.write_bytes(buffer.tobytes())

        detail = self.client.get("/admin/face-metrics/A001")
        names = [item["file_name"] for item in detail.json()["gallery"]]
        self.assertIn("portrait.jfif", names)

        response = self.client.get(
            "/admin/face-image", {"path": "students/A001/portrait.jfif"}
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response["Content-Type"], "image/jpeg")

    def test_face_image_rejects_path_traversal_and_non_images(self):
        for path in (
            "students/../.env",
            "/etc/passwd",
            "students/A001/not-an-image.txt",
        ):
            response = self.client.get("/admin/face-image", {"path": path})
            self.assertEqual(response.status_code, 404, path)

    def test_face_image_requires_an_admin_session(self):
        response = Client().get(
            "/admin/face-image", {"path": "students/A001/photo.png"}
        )
        self.assertEqual(response.status_code, 401)

    def test_admin_page_renders_face_workspace(self):
        response = self.client.get("/admin-page")
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'id="studentsBody"')
        self.assertContains(response, 'id="studentProfileView"')
        self.assertContains(response, 'id="faceGallery"')
        self.assertContains(response, 'id="verificationMetricGrid"')
        self.assertContains(response, 'id="metricCatalogue"')
        self.assertNotContains(response, "Live attendance")
        self.assertNotContains(response, 'href="/live-page"')

    def test_live_attendance_page_is_removed(self):
        response = self.client.get("/live-page")
        self.assertEqual(response.status_code, 404)


class FaceUploadMetadataTests(TestCase):
    def setUp(self):
        import cv2

        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)
        self.override = override_settings(DATA_DIR=Path(self.tempdir.name))
        self.override.enable()
        self.addCleanup(self.override.disable)

        self.student = Student.objects.create(
            student_id="A001", full_name="Alice Example"
        )
        image = np.full((240, 320, 3), 127, dtype=np.uint8)
        image[60:180, 80:240] = (190, 160, 140)
        self.png = cv2.imencode(".png", image)[1].tobytes()

    def test_upload_stores_face_and_quality_metadata(self):
        face = DetectedFace(
            box=(80, 60, 160, 120),
            embedding=np.array([1.0, 0.0, 0.0], dtype=np.float32),
            crop=np.zeros((120, 160, 3), dtype=np.uint8),
            score=0.97,
        )
        upload = SimpleUploadedFile(
            "alice.png", self.png, content_type="image/png"
        )
        with patch(
            "attendance.services.face_upload.face_engine.detect_and_extract",
            return_value=[face],
        ):
            result = store_face_image(upload, self.student)

        self.assertTrue(result["embedding_saved"])
        record = result["record"]
        self.assertIsNotNone(record)
        self.assertEqual(record.student, self.student)
        self.assertAlmostEqual(record.detection_score, 0.97)
        self.assertEqual(json.loads(record.face_box), [80, 60, 160, 120])
        self.assertIsNotNone(record.quality_score)
        self.assertEqual(record.image_width, 320)
        self.assertEqual(record.image_height, 240)
        self.assertIsNotNone(record.inference_ms)
        self.assertTrue(Path(record.image_path).is_file())

    def test_upload_without_a_face_keeps_the_photo_but_creates_no_embedding(self):
        upload = SimpleUploadedFile(
            "alice.png", self.png, content_type="image/png"
        )
        with patch(
            "attendance.services.face_upload.face_engine.detect_and_extract",
            return_value=[],
        ):
            result = store_face_image(upload, self.student)

        self.assertFalse(result["embedding_saved"])
        self.assertIsNone(result["record"])
        self.assertEqual(FaceEmbedding.objects.count(), 0)
        self.assertTrue(Path(result["save_path"]).is_file())


class PortalRecognitionAttemptTests(TestCase):
    def setUp(self):
        import cv2

        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)
        self.override = override_settings(DATA_DIR=Path(self.tempdir.name))
        self.override.enable()
        self.addCleanup(self.override.disable)

        self.alice = Student.objects.create(student_id="A001", full_name="Alice Example")
        self.bob = Student.objects.create(student_id="B002", full_name="Bob Example")
        FaceEmbedding.objects.create(
            student=self.alice, embedding=json.dumps([1.0, 0.0, 0.0])
        )
        FaceEmbedding.objects.create(
            student=self.bob, embedding=json.dumps([0.0, 1.0, 0.0])
        )

        self.course = Course.objects.create(
            course_code="CS101", course_name="Computer Vision"
        )
        self.session = ClassSession.objects.create(course=self.course)
        Enrollment.objects.create(student=self.alice, course=self.course)

        image = np.full((120, 160, 3), 127, dtype=np.uint8)
        image[20:100, 40:120] = (200, 170, 150)
        self.jpeg = cv2.imencode(".jpg", image)[1].tobytes()

        self.client = Client()
        session = self.client.session
        session["auth"] = {
            "role": "student",
            "student_id": "A001",
            "student_db_id": self.alice.id,
            "full_name": "Alice Example",
        }
        session.save()

    def _post(self):
        upload = SimpleUploadedFile(
            "probe.jpg", self.jpeg, content_type="image/jpeg"
        )
        return self.client.post(
            f"/portal/attendance/recognize?session_id={self.session.id}",
            {"file": upload},
        )

    def test_recognized_attempt_is_logged_with_scores_and_quality_metadata(self):
        face = DetectedFace(
            box=(20, 20, 80, 80),
            embedding=np.array([1.0, 0.0, 0.0], dtype=np.float32),
            crop=np.zeros((80, 80, 3), dtype=np.uint8),
            score=0.96,
        )
        with patch(
            "attendance.views.portal.face_engine.detect_and_extract",
            return_value=[face],
        ):
            response = self._post()

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "recognized")
        attempt = RecognitionAttempt.objects.get(student=self.alice)
        self.assertEqual(attempt.status, "recognized")
        self.assertEqual(attempt.source, "portal")
        self.assertEqual(attempt.best_student, self.alice)
        self.assertAlmostEqual(attempt.own_similarity, 1.0, places=5)
        self.assertAlmostEqual(attempt.impostor_similarity, 0.0, places=5)
        scores = json.loads(attempt.scores_by_student)
        self.assertAlmostEqual(scores["A001"], 1.0, places=5)
        self.assertAlmostEqual(scores["B002"], 0.0, places=5)
        self.assertTrue(attempt.accepted_as_self)
        self.assertTrue(attempt.attendance_marked)
        self.assertEqual(attempt.detected_faces, 1)
        self.assertAlmostEqual(attempt.detection_score, 0.96, places=5)
        self.assertEqual(json.loads(attempt.face_box), [20, 20, 80, 80])
        self.assertEqual(attempt.image_width, 160)
        self.assertEqual(attempt.image_height, 120)
        self.assertIsNotNone(attempt.quality_score)
        self.assertIsNotNone(attempt.inference_ms)
        self.assertTrue(
            Attendance.objects.filter(student=self.alice, session=self.session).exists()
        )

    def test_failed_detection_is_logged_without_inventing_scores(self):
        with patch(
            "attendance.views.portal.face_engine.detect_and_extract",
            return_value=[],
        ):
            response = self._post()

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "no_face")
        attempt = RecognitionAttempt.objects.get(student=self.alice)
        self.assertEqual(attempt.status, "no_face")
        self.assertEqual(attempt.detected_faces, 0)
        self.assertIsNone(attempt.own_similarity)
        self.assertIsNone(attempt.impostor_similarity)
        self.assertIsNone(attempt.best_student)
        self.assertFalse(attempt.attendance_marked)
        self.assertEqual(attempt.image_width, 160)
        self.assertEqual(attempt.image_height, 120)


class PortalComparisonIdentityTests(TestCase):
    """A second identity is calculation evidence, never a student reference."""

    def setUp(self):
        import cv2

        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)
        self.override = override_settings(DATA_DIR=Path(self.tempdir.name))
        self.override.enable()
        self.addCleanup(self.override.disable)

        self.alice = Student.objects.create(
            student_id="A001", full_name="Alice Example"
        )
        self.bob = Student.objects.create(student_id="B002", full_name="Bob Example")
        FaceEmbedding.objects.create(
            student=self.alice,
            embedding=json.dumps([1.0, 0.0, 0.0]),
            model_version="test_model",
        )
        FaceEmbedding.objects.create(
            student=self.bob,
            embedding=json.dumps([0.0, 1.0, 0.0]),
            model_version="test_model",
        )

        image = np.full((120, 160, 3), 127, dtype=np.uint8)
        image[20:100, 40:120] = (200, 170, 150)
        self.png = cv2.imencode(".png", image)[1].tobytes()

        self.alice_client = self._student_client(self.alice)
        self.bob_client = self._student_client(self.bob)
        self.admin_client = Client()
        session = self.admin_client.session
        session["auth"] = {
            "role": "admin",
            "username": "admin",
            "full_name": "Administrator",
        }
        session.save()

    def _student_client(self, student):
        client = Client()
        session = client.session
        session["auth"] = {
            "role": "student",
            "student_id": student.student_id,
            "student_db_id": student.id,
            "full_name": student.full_name,
        }
        session.save()
        return client

    def _upload(self, client, *, label="", vector=None, name="second.png"):
        face = DetectedFace(
            box=(30, 20, 60, 60),
            embedding=np.array(
                [0.0, 0.0, 1.0] if vector is None else vector,
                dtype=np.float32,
            ),
            crop=np.zeros((60, 60, 3), dtype=np.uint8),
            score=0.95,
        )
        payload = {
            "file": SimpleUploadedFile(name, self.png, content_type="image/png")
        }
        if label:
            payload["label"] = label
        with patch(
            "attendance.services.comparison_identity.face_engine.detect_and_extract",
            return_value=[face],
        ):
            return client.post(
                "/portal/comparison-identities/upload", payload
            )

    def test_second_identity_is_evaluation_only_and_adds_impostor_trials(self):
        before_alice = build_student_face_metrics("A001")
        before_bob = build_student_face_metrics("B002")
        embedding_count = FaceEmbedding.objects.count()
        student_count = Student.objects.count()

        response = self._upload(self.alice_client, label="Classmate")

        self.assertEqual(response.status_code, 201)
        self.assertEqual(EvaluationFace.objects.count(), 1)
        record = EvaluationFace.objects.get()
        self.assertEqual(record.student_id, self.alice.id)
        self.assertEqual(record.source, "portal_comparison")
        self.assertEqual(record.display_name, "Classmate")
        self.assertTrue(Path(record.image_path).is_file())
        expected_root = (
            Path(self.tempdir.name) / "evaluation" / "portal" / "A001"
        ).resolve()
        self.assertTrue(Path(record.image_path).resolve().is_relative_to(expected_root))

        # The upload is evidence for calculations only.
        self.assertEqual(FaceEmbedding.objects.count(), embedding_count)
        self.assertEqual(
            FaceEmbedding.objects.filter(student=self.alice).count(), 1
        )
        self.assertEqual(Student.objects.count(), student_count)
        self.assertEqual(Attendance.objects.count(), 0)
        self.assertEqual(RecognitionAttempt.objects.count(), 0)

        portal = self.alice_client.get("/portal/comparison-identities").json()
        self.assertEqual(portal["count"], 1)
        self.assertEqual(portal["identities"], 1)
        self.assertEqual(portal["items"][0]["id"], record.id)
        self.assertTrue(portal["metrics_ready"])

        detail = self.admin_client.get("/admin/face-metrics/A001").json()
        listed = [item["id"] for item in detail["comparison_identities"]]
        self.assertIn(record.id, listed)
        self.assertEqual(detail["evaluation_cohort"]["portal_identities"], 1)
        self.assertEqual(detail["summary"]["portal_comparison_identities"], 1)

        after_alice = build_student_face_metrics("A001")
        after_bob = build_student_face_metrics("B002")
        self.assertEqual(
            after_alice["verification"]["impostor_trials"],
            before_alice["verification"]["impostor_trials"] + 1,
        )
        # A second identity uploaded for Alice is not Bob's evidence.
        self.assertEqual(
            after_bob["verification"]["impostor_trials"],
            before_bob["verification"]["impostor_trials"],
        )

    def test_portal_is_not_marked_ready_without_an_own_second_identity(self):
        EvaluationFace.objects.create(
            label="benchmark",
            display_name="Benchmark identity",
            source="evaluation_cohort",
            image_path=str(
                Path(self.tempdir.name) / "evaluation" / "benchmark.jpg"
            ),
            embedding=json.dumps([0.0, 0.0, 1.0]),
        )
        portal = self.alice_client.get("/portal/comparison-identities").json()

        self.assertEqual(portal["count"], 0)
        self.assertFalse(portal["metrics_ready"])
        self.assertGreater(portal["external_identities"], 0)

    def test_student_cannot_upload_their_own_enrolled_face(self):
        response = self._upload(self.alice_client, vector=[1.0, 0.0, 0.0])

        self.assertEqual(response.status_code, 400)
        self.assertIn("different person", response.json()["detail"])
        self.assertEqual(EvaluationFace.objects.count(), 0)
        folder = Path(self.tempdir.name) / "evaluation" / "portal" / "A001"
        self.assertEqual(list(folder.glob("*")) if folder.exists() else [], [])

    def test_second_identity_endpoints_are_role_and_owner_scoped(self):
        upload = SimpleUploadedFile(
            "second.png", self.png, content_type="image/png"
        )
        self.assertEqual(
            Client()
            .post("/portal/comparison-identities/upload", {"file": upload})
            .status_code,
            401,
        )
        self.assertEqual(
            self.admin_client.post(
                "/portal/comparison-identities/upload", {"file": upload}
            ).status_code,
            401,
        )
        self.assertEqual(
            self.alice_client.get(
                "/admin/students/A001/comparison-identities"
            ).status_code,
            401,
        )

        response = self._upload(self.bob_client, label="Bob friend")
        self.assertEqual(response.status_code, 201)
        record = EvaluationFace.objects.get()

        self.assertEqual(
            self.alice_client.delete(
                f"/portal/comparison-identities/{record.id}"
            ).status_code,
            404,
        )
        self.assertTrue(EvaluationFace.objects.filter(id=record.id).exists())
        self.assertEqual(
            self.alice_client.get(
                f"/portal/comparison-identities/{record.id}/image"
            ).status_code,
            404,
        )
        self.assertEqual(
            Client()
            .get(f"/portal/comparison-identities/{record.id}/image")
            .status_code,
            401,
        )
        self.assertEqual(
            self.admin_client.get(
                f"/admin/comparison-identities/{record.id}/image"
            ).status_code,
            200,
        )
        self.assertEqual(
            self.admin_client.delete(
                f"/admin/comparison-identities/{record.id}"
            ).status_code,
            200,
        )
        self.assertFalse(EvaluationFace.objects.filter(id=record.id).exists())

    def test_labels_group_photos_of_one_person_and_unlabelled_faces_stay_distinct(self):
        first = self._upload(self.alice_client, vector=[0.0, 0.2, -0.98])
        second = self._upload(self.alice_client, vector=[0.0, -0.2, 0.98])
        third = self._upload(
            self.alice_client, label="friend", vector=[0.2, -0.98, 0.0]
        )
        fourth = self._upload(
            self.alice_client, label="friend", vector=[0.2, -0.98, 0.01]
        )
        for response in (first, second, third, fourth):
            self.assertEqual(response.status_code, 201)

        first_item = first.json()["item"]
        second_item = second.json()["item"]
        third_item = third.json()["item"]
        fourth_item = fourth.json()["item"]
        self.assertEqual(first_item["display_name"], "Second identity 1")
        self.assertEqual(second_item["display_name"], "Second identity 2")
        self.assertNotEqual(first_item["label"], second_item["label"])
        self.assertEqual(third_item["label"], fourth_item["label"])

        portal = self.alice_client.get("/portal/comparison-identities").json()
        self.assertEqual(portal["count"], 4)
        self.assertEqual(portal["identities"], 3)
        metrics = build_student_face_metrics("A001")
        self.assertEqual(metrics["evaluation_cohort"]["portal_identities"], 3)
        self.assertEqual(metrics["evaluation_cohort"]["portal_images"], 4)

    def test_duplicate_face_joins_the_existing_identity(self):
        first = self._upload(
            self.alice_client, label="Person A", vector=[0.2, -0.98, 0.0]
        )
        second = self._upload(
            self.alice_client, label="Another label", vector=[0.2, -0.98, 0.0]
        )

        self.assertEqual(first.status_code, 201)
        self.assertEqual(second.status_code, 201)
        self.assertEqual(
            first.json()["item"]["label"], second.json()["item"]["label"]
        )
        self.assertIn("matches", second.json()["message"])
        portal = self.alice_client.get("/portal/comparison-identities").json()
        self.assertEqual(portal["count"], 2)
        self.assertEqual(portal["identities"], 1)
        metrics = build_student_face_metrics("A001")
        self.assertEqual(metrics["evaluation_cohort"]["portal_identities"], 1)
        self.assertEqual(metrics["evaluation_cohort"]["portal_images"], 2)

    def test_admin_can_add_a_second_identity_without_touching_references(self):
        upload = SimpleUploadedFile(
            "second.png", self.png, content_type="image/png"
        )
        face = DetectedFace(
            box=(30, 20, 60, 60),
            embedding=np.array([0.0, 0.0, 1.0], dtype=np.float32),
            crop=np.zeros((60, 60, 3), dtype=np.uint8),
            score=0.95,
        )
        with patch(
            "attendance.services.comparison_identity.face_engine.detect_and_extract",
            return_value=[face],
        ):
            response = self.admin_client.post(
                "/admin/students/A001/comparison-identities",
                {"file": upload, "label": "Admin friend"},
            )

        self.assertEqual(response.status_code, 201)
        record = EvaluationFace.objects.get()
        self.assertEqual(record.student_id, self.alice.id)
        self.assertEqual(record.source, "portal_comparison")
        self.assertEqual(
            FaceEmbedding.objects.filter(student=self.alice).count(), 1
        )
        listing = self.admin_client.get(
            "/admin/students/A001/comparison-identities"
        ).json()
        self.assertEqual(listing["count"], 1)
        self.assertEqual(listing["items"][0]["id"], record.id)
