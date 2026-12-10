# Classroom Attendance Recording System (Face Detection + Recognition)

An automated classroom attendance prototype built with **Django**. It detects faces from camera captures, recognizes registered students using facial embeddings, and records attendance in a database with a simple web dashboard.

This project is designed to match the research brief in `file.docx`: investigate detection/recognition methods, collect/prepare image data, select an appropriate pipeline, implement attendance recording, and provide a display interface.

## 1. Research Investigation (Summary)

A detailed method review is in [`docs/research_methods_review.md`](docs/research_methods_review.md).

**Selected pipeline (recommended):**
- **Face detection + alignment:** RetinaFace (via InsightFace `buffalo_l`) — strong multi-face detection and 5-point landmarks.
- **Face recognition:** ArcFace embeddings (via InsightFace `buffalo_l`) — cosine-similarity matching with a configurable threshold.
- **Comparison candidate:** AdaFace (evaluate on same dataset; better for mixed-quality images).

**Why:** Classroom images contain multiple faces at different distances/poses and variable lighting. RetinaFace handles multi-scale detection; ArcFace provides discriminative embeddings for open-set identification (recognize vs unknown). NIST FRVT/FRTE guidance motivates threshold calibration and reporting FAR/FRR, not only accuracy.

## 2. Project Features

- Student registration + face image upload (embedding extraction)
- Course/class session management
- Live attendance page (browser webcam -> capture frame -> recognize -> mark attendance)
- Student face-attendance page with a dedicated check-in flow and photo fallback
- Automatic attendance date/time stamped by the server (no manual entry)
- Duplicate attendance prevention (DB unique constraint per student/session)
- Manual attendance correction (audit-friendly `source=manual`)
- Attendance reports with CSV/Excel export
- Dashboard stats (total/present/absent/rate)
- Django admin site at `/django-admin/` for direct database management

## 3. Tech Stack

- **Backend:** Python, Django
- **Computer Vision:** OpenCV, InsightFace (RetinaFace + ArcFace), ONNX Runtime
- **Database:** SQLite by default (easy local run), PostgreSQL supported via `DATABASE_URL`
- **Frontend:** Django templates + HTML/CSS/Bootstrap + vanilla JS

## 4. Project Structure

```text
manage.py
attendance_project/  # Django project (settings, URLs, WSGI/ASGI)
attendance/
  models.py          # Student, FaceEmbedding, Course, Attendance, ...
  urls.py            # page + JSON API routes
  views/             # auth, students, courses, attendance, admin, portal
  services/          # face engine + attendance logic
  migrations/
templates/           # dashboard, students, live, reports, login, portals
static/              # css/js
data/
  students/          # enrolled face images (per student ID)
  embeddings/        # (optional) exported embeddings
docs/
  research_methods_review.md
  dataset_collection.md
scripts/
  collect_faces.py  # webcam data-collection helper
  evaluate_recognition.py # simple evaluation scaffold
reports/
```

## 5. Setup & Run

### 5.1 Create environment and install dependencies

```bash
python -m venv .venv
source .venv/bin/activate   # Linux/macOS
pip install -r requirements.txt
```

For the **recommended research-grade recognition** (RetinaFace + ArcFace):

```bash
pip install insightface onnxruntime
```

> Note: InsightFace model packs may download on first use. Check model/dataset licenses before distribution.

### 5.2 Configure (optional)

Copy `.env.example` to `.env` and adjust:

```bash
cp .env.example .env
```

Key settings:
- `DATABASE_URL=sqlite:///./db.sqlite3` (default)
- `RECOGNITION_MODEL=insightface_buffalo_l` (recommended)
- `SIMILARITY_THRESHOLD=0.45` (calibrate on your data)
- `CONFIRMATION_FRAMES=3` (for future multi-frame confirmation logic)

> **Shared-folder note:** SQLite can fail with `disk I/O error` when the project
> lives on a VirtualBox/VMware shared folder. Point `DATABASE_URL` at a local
> disk path, e.g. `sqlite:////home/<user>/.local/share/classroom_attendance/django.sqlite3`.

### 5.3 Run the app

From the project root:

```bash
python manage.py migrate
python manage.py runserver
```

Migrations create the database and seed the default admin account
(`admin` / `1234`). Change that password before any real deployment.

**Signing in:**
- Students sign in on the normal login form with their **student ID** and password.
- Administrators use the same form, entering the username `admin` and the admin
  password. Only valid admin credentials open the admin dashboard; a student
  login can never reach it.

Open:
- Dashboard: http://127.0.0.1:8000/
- Students: http://127.0.0.1:8000/students-page
- Live attendance: http://127.0.0.1:8000/live-page
- Reports: http://127.0.0.1:8000/attendance-page
- Student face attendance: http://127.0.0.1:8000/face-attendance
- Django admin: http://127.0.0.1:8000/django-admin/ (create a login with `python manage.py createsuperuser`)

### 5.4 Camera requirements

Live capture uses the **browser** camera (the server never opens the webcam):

- Open the app at `http://localhost:8000` or `http://127.0.0.1:8000`, or serve
  it over HTTPS. Browsers block `getUserMedia` on plain HTTP pages served from
  a network IP.
- Allow camera access when the browser prompts.
- **VirtualBox/VMware:** the VM does not see the host webcam by default. In
  VirtualBox use **Devices → Webcams → select your camera**, then restart the
  browser. On Linux, `ls /dev/video0` should succeed once it is passed through.
- If no camera is available, use the **Use Photo** button on the Live
  Attendance or Face Attendance page to upload a picture and recognize it.

## 6. Usage Workflow

1. **Create a course** (Students page or `POST /courses/`).
2. **Create a class session** (Students page or `POST /sessions/`).
3. **Register students** (student ID, name).
4. **Upload face images** per student (5-10 images, varied angle/lighting/distance).
5. Open **Live Attendance**, select session, start camera, click *Capture & Recognize* (or Auto Mode).
6. Students can also sign in and use **Face Attendance** from the portal to check themselves in; the server records the exact date and time automatically.
7. Review records in **Reports**; export CSV/Excel; manually correct if needed.

## 7. Data Collection

See [`docs/dataset_collection.md`](docs/dataset_collection.md). Includes:
- consent/ethics checklist
- capture conditions (front/left/right, lighting, distance)
- folder structure
- train/enrol vs test split by capture session (avoid leakage)
- webcam capture script (`scripts/collect_faces.py`)

## 8. Evaluation (Research Component)

Use `scripts/evaluate_recognition.py` as a starting point to compute:
- recognition accuracy
- confusion/unknown handling
- FAR / FRR (when you define genuine/impostor splits)
- processing time

Recommended experiments (from the brief):
1. MTCNN vs RetinaFace detection
2. FaceNet vs ArcFace vs AdaFace recognition
3. lighting/distance/angle/occlusion robustness
4. end-to-end attendance latency

## 9. Privacy & Ethics (Important)

This system processes biometric data. Before real deployment:
- obtain informed consent and institutional approval
- store minimum necessary data; secure embeddings/images
- use HTTPS, authentication, role-based access, audit logs
- define retention/deletion policy
- provide manual attendance alternative
- evaluate demographic/per-condition performance (see NIST FRVT/FRTE)

## 10. Limitations / Next Improvements

- Add multi-frame confirmation/tracking before marking present (reduces false positives)
- Add liveness detection (anti photo/video spoofing)
- Replace the legacy custom user table with Django's auth user model
- Add proper evaluation harness with session-separated test set
- Add face quality checks and automatic threshold calibration
