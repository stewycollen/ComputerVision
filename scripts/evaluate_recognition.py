"""
Simple evaluation scaffold for the classroom attendance recognition pipeline.

This script compares enrolled images against test images using the project's FaceEngine.
It is intended for research reporting (accuracy / confusion / timing), not as a full benchmark.

Folder layout:
  data/students/<STUDENT_ID>/*.jpg   (enrolment images)
  data/test/<STUDENT_ID>/*.jpg       (test images, different capture session)

Usage:
  python scripts/evaluate_recognition.py --enrol data/students --test data/test --threshold 0.45

Notes:
- Requires insightface+onnxruntime for embedding-based evaluation.
- Include "unknown" test folders (IDs not enrolled) to estimate false accepts.
"""

import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# Allow running as: python scripts/evaluate_recognition.py (from project root)
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Load project configuration before importing the face engine (it reads env vars).
try:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except ImportError:
    pass

from attendance.services.face_engine import face_engine


IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def iter_images(folder: Path):
    for p in sorted(folder.rglob("*")):
        if p.suffix.lower() in IMAGE_EXTS:
            yield p


def load_embeddings_from_dir(person_dir: Path):
    embeddings = []
    for img_path in iter_images(person_dir):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        emb = face_engine.extract_embedding(img)
        if emb is not None:
            embeddings.append(emb)
    return embeddings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--enrol", default="data/students", help="Enrolment directory")
    parser.add_argument("--test", default="data/test", help="Test directory")
    parser.add_argument(
        "--threshold",
        type=float,
        default=float(os.getenv("SIMILARITY_THRESHOLD", "0.45")),
    )
    args = parser.parse_args()

    enrol_dir = Path(args.enrol)
    test_dir = Path(args.test)
    if not enrol_dir.exists() or not test_dir.exists():
        raise SystemExit("Enrolment or test directory not found. See docs/dataset_collection.md")

    # Build enrolled templates (mean embedding per student)
    enrolled = []
    print("Loading enrolment embeddings...")
    for person_dir in sorted([p for p in enrol_dir.iterdir() if p.is_dir()]):
        embs = load_embeddings_from_dir(person_dir)
        if not embs:
            print(f"  [WARN] No embeddings for {person_dir.name}")
            continue
        mean_emb = np.mean(np.stack(embs, axis=0), axis=0)
        mean_emb = mean_emb / (np.linalg.norm(mean_emb) + 1e-9)
        enrolled.append((person_dir.name, person_dir.name, mean_emb.astype(np.float32)))
        print(f"  [OK] {person_dir.name}: {len(embs)} images")

    if not enrolled:
        raise SystemExit("No enrolled embeddings found. Install insightface and add enrolment images.")

    total = 0
    correct = 0
    unknown_tests = 0
    false_accepts = 0
    false_rejects = 0
    genuine = 0
    times = []

    print("\nEvaluating...")
    for person_dir in sorted([p for p in test_dir.iterdir() if p.is_dir()]):
        true_id = person_dir.name
        is_enrolled = any(code == true_id for code, _, _ in enrolled)
        for img_path in iter_images(person_dir):
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            t0 = time.time()
            emb = face_engine.extract_embedding(img)
            times.append((time.time() - t0) * 1000)

            total += 1
            pred_id = None
            score = -1.0
            if emb is not None:
                pred_id, _, score = face_engine.match_embedding(emb, enrolled, args.threshold)

            if is_enrolled:
                genuine += 1
                if pred_id == true_id:
                    correct += 1
                else:
                    false_rejects += 1
                    print(f"  [MISS] {true_id} <- predicted {pred_id} score={score:.3f} file={img_path.name}")
            else:
                unknown_tests += 1
                if pred_id is not None:
                    false_accepts += 1
                    print(f"  [FALSE ACCEPT] unknown {true_id} predicted as {pred_id} score={score:.3f} file={img_path.name}")

    accuracy = (correct / genuine * 100.0) if genuine else 0.0
    far = (false_accepts / unknown_tests * 100.0) if unknown_tests else 0.0
    frr = (false_rejects / genuine * 100.0) if genuine else 0.0
    avg_ms = float(np.mean(times)) if times else 0.0

    print("\n=== Evaluation Summary ===")
    print(f"Threshold:           {args.threshold}")
    print(f"Total test images:   {total}")
    print(f"Genuine tests:       {genuine}")
    print(f"Unknown tests:       {unknown_tests}")
    print(f"Correct matches:     {correct}")
    print(f"Accuracy (genuine):  {accuracy:.2f}%")
    print(f"FAR (unknown->accept): {far:.2f}%")
    print(f"FRR (genuine->reject): {frr:.2f}%")
    print(f"Avg embedding+match time: {avg_ms:.1f} ms/image")


if __name__ == "__main__":
    main()
