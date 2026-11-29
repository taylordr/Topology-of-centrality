"""Runtime settings, read once from the environment."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    fake_mode: bool = field(default_factory=lambda: _flag("FAKE_MODE"))
    # When set, the app asks for this code once per device before it works.
    # Use it whenever the server is on a public URL so others can't spend your API credits.
    access_code: str = field(default_factory=lambda: os.environ.get("ACCESS_CODE", "").strip())
    director_model: str = field(default_factory=lambda: os.environ.get("DIRECTOR_MODEL", "claude-opus-5-5"))
    transcribe_model: str = field(
        default_factory=lambda: os.environ.get("TRANSCRIBE_MODEL", "gpt-4o-mini-transcribe")
    )
    image_model: str = field(default_factory=lambda: os.environ.get("IMAGE_MODEL", "gpt-image-1-mini"))
    image_quality: str = field(default_factory=lambda: os.environ.get("IMAGE_QUALITY", "low"))
    image_size: str = field(default_factory=lambda: os.environ.get("IMAGE_SIZE", "1024x1024"))
    min_seconds_between_images: float = field(
        default_factory=lambda: float(os.environ.get("MIN_SECONDS_BETWEEN_IMAGES", "8"))
    )
    data_dir: Path = field(
        default_factory=lambda: Path(os.environ.get("DATA_DIR", Path(__file__).resolve().parent.parent / "data"))
    )


settings = Settings()
