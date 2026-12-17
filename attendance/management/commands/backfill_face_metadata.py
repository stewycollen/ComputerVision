import json
import time
from pathlib import Path

import cv2
import numpy as np
from django.core.management.base import BaseCommand

from attendance.models import FaceEmbedding
from attendance.services.face_engine import face_engine
from attendance.services.image_quality import analyse_image


class Command(BaseCommand):
    help = (
        "Re-measure detection score, face box, quality and inference time for "
        "stored FaceEmbedding rows. Existing vectors are kept unchanged."
    )

    def add_arguments(self, parser):
        parser.add_argument(
            "--refresh",
            action="store_true",
            help="Refresh rows that already contain detection metadata.",
        )

    def handle(self, *args, **options):
        face_engine.detect_and_extract(np.zeros((640, 640, 3), dtype=np.uint8))
        queryset = FaceEmbedding.objects.select_related("student").order_by("id")
        updated = skipped = failed = 0
        for record in queryset:
            if (
                not options["refresh"]
                and record.detection_score is not None
                and record.face_box
                and record.inference_ms is not None
            ):
                skipped += 1
                continue
            if not record.image_path:
                skipped += 1
                continue
            path = Path(record.image_path)
            if not path.is_file():
                failed += 1
                self.stderr.write(f"missing image: {path}")
                continue
            image = cv2.imread(str(path))
            if image is None:
                failed += 1
                self.stderr.write(f"unreadable image: {path}")
                continue

            started = time.perf_counter()
            faces = face_engine.detect_and_extract(image)
            inference_ms = (time.perf_counter() - started) * 1000.0
            faces.sort(key=lambda face: face.box[2] * face.box[3], reverse=True)
            face = faces[0] if faces else None
            quality = analyse_image(image, box=face.box if face else None)

            record.detection_score = float(face.score) if face else None
            record.face_box = (
                json.dumps([int(value) for value in face.box]) if face else None
            )
            record.quality_score = quality.get("quality_score")
            record.blur_score = quality.get("blur_variance")
            record.brightness = quality.get("brightness")
            record.contrast = quality.get("contrast")
            record.image_width = quality.get("width")
            record.image_height = quality.get("height")
            record.inference_ms = round(inference_ms, 2)
            record.save(
                update_fields=[
                    "detection_score",
                    "face_box",
                    "quality_score",
                    "blur_score",
                    "brightness",
                    "contrast",
                    "image_width",
                    "image_height",
                    "inference_ms",
                ]
            )
            updated += 1
            self.stdout.write(
                f"{record.student.student_id}: {path.name} "
                f"detection {record.detection_score} · {record.inference_ms} ms"
            )

        self.stdout.write(
            self.style.SUCCESS(
                f"Face metadata: {updated} refreshed, {skipped} skipped, "
                f"{failed} failed."
            )
        )
