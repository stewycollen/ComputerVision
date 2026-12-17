import json
import time
from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand

from attendance.models import EvaluationFace
from attendance.services.face_engine import face_engine
from attendance.services.image_quality import analyse_image

DISPLAY_NAMES = {
    "alex_lacamoire": "Alex Lacamoire",
    "barack_obama": "Barack Obama",
    "joe_biden": "Joe Biden",
    "kit_harington": "Kit Harington",
    "rose_leslie": "Rose Leslie",
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".jpe", ".jfif", ".png"}


class Command(BaseCommand):
    help = (
        "Embed the external evaluation cohort used for impostor and rank "
        "metrics. Images are read from data/evaluation/cohort/<label>/*."
    )

    def add_arguments(self, parser):
        parser.add_argument(
            "--root",
            default=None,
            help="Override the cohort folder (default: data/evaluation/cohort).",
        )

    def handle(self, *args, **options):
        root = (
            Path(options["root"]).expanduser().resolve()
            if options["root"]
            else (Path(settings.DATA_DIR) / "evaluation" / "cohort").resolve()
        )
        if not root.is_dir():
            raise SystemExit(f"Cohort folder not found: {root}")

        # Load the model before timing so the first image does not absorb the
        # one-off model initialisation cost.
        import numpy as np

        face_engine.detect_and_extract(np.zeros((640, 640, 3), dtype=np.uint8))

        seen_paths: set[str] = set()
        created = updated = skipped = 0
        for folder in sorted(p for p in root.iterdir() if p.is_dir()):
            label = folder.name
            display_name = DISPLAY_NAMES.get(label, label.replace("_", " ").title())
            for path in sorted(folder.iterdir()):
                if path.suffix.lower() not in IMAGE_EXTENSIONS or not path.is_file():
                    continue
                import cv2

                image = cv2.imread(str(path))
                if image is None:
                    skipped += 1
                    self.stderr.write(f"skip unreadable: {path}")
                    continue
                started = time.perf_counter()
                faces = face_engine.detect_and_extract(image)
                inference_ms = (time.perf_counter() - started) * 1000.0
                faces.sort(key=lambda face: face.box[2] * face.box[3], reverse=True)
                face = faces[0] if faces else None
                if face is None or face.embedding is None:
                    skipped += 1
                    self.stderr.write(f"skip no face: {path}")
                    continue

                quality = analyse_image(image, box=face.box)
                record, was_created = EvaluationFace.objects.update_or_create(
                    image_path=str(path.resolve()),
                    defaults={
                        "label": label,
                        "display_name": display_name,
                        "source": "evaluation_cohort",
                        "model_version": face_engine.mode,
                        "embedding": face_engine.embedding_to_json(face.embedding),
                        "detection_score": float(face.score),
                        "face_box": json.dumps([int(value) for value in face.box]),
                        "quality_score": quality.get("quality_score"),
                        "blur_score": quality.get("blur_variance"),
                        "brightness": quality.get("brightness"),
                        "contrast": quality.get("contrast"),
                        "image_width": quality.get("width"),
                        "image_height": quality.get("height"),
                        "inference_ms": round(inference_ms, 2),
                    },
                )
                seen_paths.add(record.image_path)
                if was_created:
                    created += 1
                else:
                    updated += 1
                self.stdout.write(
                    f"{display_name}: {path.name} "
                    f"(detection {float(face.score):.4f}, "
                    f"quality {quality.get('quality_score')})"
                )

        stale = EvaluationFace.objects.exclude(image_path__in=seen_paths)
        removed = stale.count()
        stale.delete()
        self.stdout.write(
            self.style.SUCCESS(
                f"Evaluation cohort: {created} created, {updated} updated, "
                f"{removed} removed, {skipped} skipped."
            )
        )
