from django.apps import AppConfig
from django.db.models.signals import post_migrate


class AttendanceConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "attendance"
    verbose_name = "Classroom Attendance"

    def ready(self):
        from attendance.seed import seed_default_admin

        post_migrate.connect(seed_default_admin, sender=self)
