"""
Django settings for the Classroom Attendance System.

Configuration values are read from environment variables / a local .env file.
"""
import os
from pathlib import Path
from urllib.parse import unquote, urlparse

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent

# Load .env from the project root (if present).
load_dotenv(BASE_DIR / ".env")


def env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _sqlite_path(raw: str) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        path = BASE_DIR / path
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _database_from_url() -> dict:
    """Translate the project's DATABASE_URL into a Django DATABASES entry."""
    default_path = _sqlite_path("db.sqlite3")
    url = os.getenv("DATABASE_URL", f"sqlite:///{default_path}").strip()

    if url.startswith("sqlite:///"):
        raw_path = url[len("sqlite:///"):]
        return {
            "ENGINE": "django.db.backends.sqlite3",
            "NAME": str(_sqlite_path(raw_path)),
            "OPTIONS": {"timeout": 20},
        }

    if url.startswith(("postgres://", "postgresql://")):
        parsed = urlparse(url)
        return {
            "ENGINE": "django.db.backends.postgresql",
            "NAME": parsed.path.lstrip("/"),
            "USER": unquote(parsed.username or ""),
            "PASSWORD": unquote(parsed.password or ""),
            "HOST": parsed.hostname or "",
            "PORT": str(parsed.port or ""),
        }

    raise ValueError(f"Unsupported DATABASE_URL: {url!r}")


SECRET_KEY = os.getenv("SECRET_KEY", "change-this-in-production")
DEBUG = env_bool("DEBUG", True)
ALLOWED_HOSTS = [
    host.strip()
    for host in os.getenv("ALLOWED_HOSTS", "*").split(",")
    if host.strip()
]

INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    "attendance",
]

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]

ROOT_URLCONF = "attendance_project.urls"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [BASE_DIR / "templates"],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
                "attendance.context_processors.app_context",
            ],
        },
    },
]

WSGI_APPLICATION = "attendance_project.wsgi.application"
ASGI_APPLICATION = "attendance_project.asgi.application"

DATABASES = {"default": _database_from_url()}

AUTH_PASSWORD_VALIDATORS = []

LANGUAGE_CODE = "en-us"
TIME_ZONE = "UTC"
USE_I18N = True
USE_TZ = True

STATIC_URL = "/static/"
STATICFILES_DIRS = [BASE_DIR / "static"]
STATIC_ROOT = BASE_DIR / "staticfiles"

DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"

SESSION_COOKIE_NAME = "cqupt_session"
SESSION_COOKIE_HTTPONLY = True
SESSION_COOKIE_SAMESITE = "Lax"
SESSION_COOKIE_AGE = 60 * 60 * 12
CSRF_COOKIE_SAMESITE = "Lax"

# ---------------------------------------------------------------------------
# Application / computer-vision settings
# ---------------------------------------------------------------------------
APP_NAME = os.getenv("APP_NAME", "Classroom Attendance System")

RECOGNITION_MODEL = os.getenv("RECOGNITION_MODEL", "insightface_buffalo_l")
DETECTION_MODEL = os.getenv("DETECTION_MODEL", "retinaface")
SIMILARITY_THRESHOLD = env_float("SIMILARITY_THRESHOLD", 0.45)
MIN_FACE_SIZE = env_int("MIN_FACE_SIZE", 60)
CONFIRMATION_FRAMES = env_int("CONFIRMATION_FRAMES", 3)
DUPLICATE_WINDOW_MINUTES = env_int("DUPLICATE_WINDOW_MINUTES", 30)

_data_dir = Path(os.getenv("DATA_DIR", "data"))
DATA_DIR = _data_dir if _data_dir.is_absolute() else BASE_DIR / _data_dir
DATA_DIR.mkdir(parents=True, exist_ok=True)
