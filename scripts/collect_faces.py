"""
Webcam face image collection helper for the classroom attendance project.

Usage:
  python scripts/collect_faces.py --student-id STU001 --name "Jane Doe" --out data/students/STU001

Controls:
  SPACE  - save current frame (and a cropped face if detected)
  q      - quit

Collect 10-20 images per student with varied pose/lighting/distance.
Obtain informed consent before collecting any face images.
"""

import argparse
from pathlib import Path
import time

import cv2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--student-id", required=True, help="Student ID (e.g. STU001)")
    parser.add_argument("--name", default="", help="Student name (for display only)")
    parser.add_argument("--out", default=None, help="Output folder (default: data/students/<student-id>)")
    parser.add_argument("--camera", type=int, default=0, help="Camera index")
    args = parser.parse_args()

    out_dir = Path(args.out) if args.out else Path("data/students") / args.student_id
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera index {args.camera}")

    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    count = 0
    print(f"Collecting images for {args.student_id} {args.name}".strip())
    print(f"Saving to: {out_dir.resolve()}")
    print("Press SPACE to capture, q to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to read frame.")
            break

        display = frame.copy()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80))
        for (x, y, w, h) in faces:
            cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 0), 2)

        cv2.putText(display, f"ID: {args.student_id}  Captured: {count}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(display, "SPACE=capture  q=quit", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow("Face Data Collection", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        if key == 32:  # SPACE
            ts = time.strftime("%Y%m%d_%H%M%S")
            filename = out_dir / f"{args.student_id}_{ts}_{count:02d}.jpg"
            cv2.imwrite(str(filename), frame)
            print(f"Saved: {filename}")

            # also save largest detected face crop for convenience
            if len(faces) > 0:
                x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
                pad = int(0.15 * w)
                x1, y1 = max(0, x - pad), max(0, y - pad)
                x2, y2 = min(frame.shape[1], x + w + pad), min(frame.shape[0], y + h + pad)
                crop = frame[y1:y2, x1:x2]
                crop_name = out_dir / f"{args.student_id}_{ts}_{count:02d}_face.jpg"
                cv2.imwrite(str(crop_name), crop)
                print(f"Saved crop: {crop_name}")
            count += 1

    cap.release()
    cv2.destroyAllWindows()
    print(f"Done. Total images captured: {count}")


if __name__ == "__main__":
    main()
