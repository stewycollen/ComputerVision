# Image Data Collection & Preparation

This document describes how to collect and prepare face image data for the classroom attendance system, as required by the project brief.

## 1. Data Categories

### A. Public datasets (for benchmarking / experiments)
Use public datasets to evaluate algorithms before/alongside classroom data:

| Dataset | Use | Link |
|---|---|---|
| LFW (Labeled Faces in the Wild) | Face verification/recognition benchmarking | http://vis-www.cs.umass.edu/lfw/ |
| WIDER FACE | Face detection benchmarking (hard cases) | http://shuoyang1213.me/WIDERFACE/ |
| CFP-FP / AgeDB / IJB-C (via InsightFace model zoo context) | Recognition evaluation | https://github.com/deepinsight/insightface |

> Only download datasets you are permitted to use and follow their licenses/terms.

### B. Project/classroom dataset (consent-based)
Collect a small pilot dataset from consenting participants (e.g., 30-50 adults) for prototype evaluation. **Do not collect without informed consent and institutional approval.**

## 2. Consent & Ethics Checklist (must do before collection)

- [ ] Obtain informed consent (purpose, storage, retention, who has access, deletion rights).
- [ ] Obtain institutional/ethics approval if required.
- [ ] Confirm participants are adults (or obtain appropriate guardian/authority approval where legally required).
- [ ] Explain that participation is voluntary and manual attendance alternative exists.
- [ ] Define retention period and deletion procedure.
- [ ] Store data securely (restricted access, encrypted disk if possible).

## 3. Capture Guidelines (per student)

Collect **10-20 images** per participant, across at least 2 sessions (for enrol/test split).

Recommended variations:
- Front-facing (neutral)
- Slight left turn (~15-30 degrees)
- Slight right turn
- Slight up/down
- Smile/neutral expression
- With glasses (if worn) / without (if applicable)
- Normal indoor lighting
- Dimmer lighting
- Near distance (1-2 m) and far distance (3-5 m)
- Multiple faces in frame (for detection testing only; store crops per identity)

**Quality rules:**
- Face clearly visible, not blurry
- Minimum face size ~60px (larger preferred)
- Avoid heavy occlusion (masks/sunglasses) for enrolment images
- Use consistent naming

## 4. Folder Structure

```text
data/
  students/
    STU001/
      STU001_2026-05-01_front_01.jpg
      STU001_2026-05-01_left_01.jpg
      STU001_2026-05-01_right_01.jpg
      ...
    STU002/
      ...
  test/
    STU001/
      STU001_2026-05-08_front_01.jpg   # different session than enrolment
    STU002/
      ...
```

The app stores uploaded images under `data/students/<STUDENT_ID>/`. For experiments, keep a separate `data/test/` set.

## 5. Enrolment vs Test Split (important)

To avoid data leakage:
- **Enrolment images:** session/day A (used to create embeddings / register student)
- **Test images:** session/day B (used only for evaluation)
- Never use the same image for both.

Example split:
- 70% images from session A -> enrolment
- 30% images from session B -> test
- Also include "unknown" persons (not enrolled) in test to measure false accept rate.

## 6. Preprocessing Pipeline (implemented/expected)

For each image/frame:
1. Detect face (RetinaFace preferred; Haar fallback)
2. Crop face region
3. 5-point landmark alignment (RetinaFace/InsightFace)
4. Resize/normalize as required by model
5. Quality check (blur/size)
6. Extract embedding (ArcFace)
7. Store embedding vector + metadata (model version)

## 7. Using the Webcam Collection Script

A helper script is provided:

```bash
python scripts/collect_faces.py --student-id STU001 --name "Student Name" --out data/students/STU001
```

Controls:
- `SPACE` - capture image
- `q` - quit

Capture 10-20 images per student following the variation guidelines above.

## 8. Manual Upload via Web UI

1. Start the app: `python manage.py runserver`
2. Go to `/students-page`
3. Register the student
4. Upload images one by one (the system saves the image and extracts an embedding when InsightFace is installed)

## 9. Privacy Handling

- Store only needed images/embeddings.
- Do not commit real face data to git (`.gitignore` excludes `data/students/*`).
- Use access controls and audit logs in deployment.
- Delete data on request or after study period.
