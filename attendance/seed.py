"""Database seeding helpers run after migrations."""
from attendance.models import User
from attendance.security import hash_password


def seed_default_admin(sender, **kwargs):
    """Create the default administrator account if it is missing."""
    if User.objects.filter(username="admin").exists():
        return
    User.objects.create(
        username="admin",
        password_hash=hash_password("1234"),
        role="admin",
        full_name="Administrator",
        is_active=True,
    )
