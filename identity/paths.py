"""Shared local paths for enrollment, monitoring and report review."""
from dataclasses import dataclass
from pathlib import Path

from utils import get_module_config, resolve_path
from .model import MODELS


def memory_path(database, override=None):
    database = resolve_path(database)
    return resolve_path(override) if override else database.with_name(database.name + ".memory.sqlite3")


@dataclass(frozen=True)
class DriverPaths:
    database: Path
    models: Path
    memory: Path
    reports: Path

    @property
    def photos(self) -> Path:
        return self.database.parent / "photos"

    @property
    def avatars(self) -> Path:
        return self.database.parent / "avatars"

    def photo_path(self, user_id: str, filename: str | None = None) -> Path:
        name = Path(filename).name if filename else f"{user_id}.jpg"
        return self.photos / name

    def avatar_path(self, user_id: str, filename: str | None = None) -> Path:
        name = Path(filename).name if filename else f"{user_id}.png"
        return self.avatars / name

    def resolve_photo(self, profile) -> Path | None:
        extra = (profile.get("extra_params") if isinstance(profile, dict)
                 else getattr(profile, "extra_params", None)) or {}
        user_id = profile.get("user_id") if isinstance(profile, dict) else getattr(profile, "user_id", None)
        filename = extra.get("photo")
        if not user_id and not filename:
            return None
        path = self.photo_path(str(user_id or ""), filename)
        return path if path.is_file() else None

    def resolve_avatar(self, profile) -> Path | None:
        extra = (profile.get("extra_params") if isinstance(profile, dict)
                 else getattr(profile, "extra_params", None)) or {}
        user_id = profile.get("user_id") if isinstance(profile, dict) else getattr(profile, "user_id", None)
        filename = extra.get("avatar")
        if not filename:
            return None
        path = self.avatar_path(str(user_id or ""), filename)
        return path if path.is_file() else None

    @classmethod
    def from_config(cls, params):
        identity = get_module_config("identity", params)
        storage = get_module_config("storage", params)
        database = resolve_path(identity.get("database_path", "storage/drivers.sqlite3"))
        models = resolve_path(identity.get("model_dir", "weights"))
        # The driver branch distributes both ONNX files directly under weights/.
        # Existing installations can keep their separate weights/identity/ directory.
        if models == resolve_path("weights") and not any((models / name).exists() for name in MODELS):
            if all((models / "identity" / name).is_file() for name in MODELS):
                models = models / "identity"
        return cls(database, models, memory_path(database, storage.get("memory_db")),
                   resolve_path(storage.get("report_dir", "storage/trips")))
