from django.conf import settings


def app_context(request):
    return {"app_name": settings.APP_NAME}
