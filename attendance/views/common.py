import json
from functools import wraps

from django.core.serializers.json import DjangoJSONEncoder
from django.http import JsonResponse


def json_response(data, status: int = 200) -> JsonResponse:
    return JsonResponse(data, status=status, safe=False, encoder=DjangoJSONEncoder)


def error(detail: str, status: int = 400) -> JsonResponse:
    return json_response({"detail": detail}, status=status)


def parse_json(request):
    try:
        return json.loads(request.body.decode("utf-8") or "{}")
    except (ValueError, UnicodeDecodeError):
        return None


def get_auth(request) -> dict | None:
    return request.session.get("auth")


def role_required(role: str):
    def decorator(view):
        @wraps(view)
        def wrapper(request, *args, **kwargs):
            auth = get_auth(request)
            if not auth or auth.get("role") != role:
                return error(f"{role.title()} login required", 401)
            request.auth = auth
            return view(request, *args, **kwargs)

        return wrapper

    return decorator


require_admin = role_required("admin")
require_student = role_required("student")
