"""Small JPEG copies of saved photos for the LINE cards (r107).

A card shows a photo by URL, and LINE fetches it when the card is shown --
possibly again much later (another phone, a cleared cache, scrolling back
days afterwards). The 10-minute download links cannot serve that, so a card
thumbnail has its own signed link:

- It lasts about a year. It is signed with its own salt, so a thumbnail
  link cannot open /download (the original file) and a download link
  cannot be used here.
- It only ever returns this small copy, never the original.
- It stops working when the photo is deleted: the note lookup excludes
  deleted notes. Since r108 the copy on the Pi is removed at the same time.

Copies are kept on the Pi, so a card with several photos does not wait on
Telegram each time. A copy is made when the photo is saved (the file is
still on disk then) or on the first request otherwise.
"""

from __future__ import annotations

import io
import uuid
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from app.security import DownloadSigner

THUMBNAIL_MAX_SIDE = 640
THUMBNAIL_TTL_SECONDS = 400 * 24 * 60 * 60
THUMBNAIL_SALT = "nota-card-thumbnail"


def thumbnail_signer(settings: Any) -> DownloadSigner:
    return DownloadSigner(
        settings.download_signing_key, THUMBNAIL_TTL_SECONDS, salt=THUMBNAIL_SALT
    )


def thumbnail_url(settings: Any, note_id: int, owner_id: str) -> str:
    base = str(getattr(settings, "public_base_url", "") or "").rstrip("/")
    if not base:
        return ""
    return f"{base}/thumb/{thumbnail_signer(settings).create(note_id, owner_id)}"


def thumbnail_dir(settings: Any) -> Path:
    return Path(settings.download_cache_dir).parent / "card-thumbnails"


def make_thumbnail(data: bytes) -> tuple[bytes, int, int]:
    """A JPEG no larger than 640 px on its long side, upright as the phone
    showed it, with any transparency on white. Returns it with its size."""

    image = Image.open(io.BytesIO(data))
    image = ImageOps.exif_transpose(image)
    image.thumbnail((THUMBNAIL_MAX_SIDE, THUMBNAIL_MAX_SIDE))
    if image.mode != "RGB":
        background = Image.new("RGB", image.size, "white")
        if "A" in image.getbands():
            background.paste(image, mask=image.getchannel("A"))
        else:
            background.paste(image.convert("RGB"))
        image = background
    output = io.BytesIO()
    image.save(output, format="JPEG", quality=82, optimize=True)
    return output.getvalue(), image.width, image.height


def thumbnail_size(data: bytes) -> tuple[int, int]:
    with Image.open(io.BytesIO(data)) as image:
        return image.width, image.height


def _path(folder: Path, note_id: int) -> Path:
    return folder / f"{int(note_id)}.jpg"


def read_thumbnail(folder: Path, note_id: int) -> bytes | None:
    path = _path(folder, note_id)
    return path.read_bytes() if path.is_file() else None


def remove_thumbnail(folder: Path, note_id: int) -> bool:
    """r108: drop a deleted photo's copy; True when there was one."""

    path = _path(folder, note_id)
    for staging in folder.glob(f"{int(note_id)}.*tmp"):
        staging.unlink(missing_ok=True)
    if not path.is_file():
        return False
    path.unlink(missing_ok=True)
    return True


def write_thumbnail(folder: Path, note_id: int, data: bytes) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    path = _path(folder, note_id)
    # r112: a name of its own, so two copies made at once (the photo card and
    # LINE fetching /thumb) never write into the same staging file.
    staging = folder / f"{int(note_id)}.{uuid.uuid4().hex}.tmp"
    staging.write_bytes(data)
    staging.replace(path)
