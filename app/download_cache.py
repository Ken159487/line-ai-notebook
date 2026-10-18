from __future__ import annotations

import time
from pathlib import Path


class DownloadCache:
    """Short-lived local disk cache for outbound file downloads.

    A file that was just delivered to the user as a signed link is very
    likely to be opened within the next few minutes, so prefetching it here
    (fire-and-forget, right after the link is sent) lets /download serve it
    from local disk instead of re-fetching it from Telegram on click,
    without adding any latency to the chat reply itself. Entries expire on
    the same schedule as the signed link itself, since a cached file is
    useless once its link can no longer be opened.
    """

    def __init__(self, directory: Path, ttl_seconds: int):
        self.directory = directory
        self.ttl_seconds = ttl_seconds
        self.directory.mkdir(parents=True, exist_ok=True)

    def _path(self, note_id: int) -> Path:
        return self.directory / f"{note_id}.bin"

    def get(self, note_id: int) -> Path | None:
        path = self._path(note_id)
        try:
            mtime = path.stat().st_mtime
        except OSError:
            return None
        if time.time() - mtime > self.ttl_seconds:
            path.unlink(missing_ok=True)
            return None
        return path

    def write(self, note_id: int, content: bytes) -> None:
        path = self._path(note_id)
        tmp_path = path.with_suffix(".tmp")
        tmp_path.write_bytes(content)
        tmp_path.replace(path)

    def purge_expired(self) -> None:
        cutoff = time.time() - self.ttl_seconds
        for path in self.directory.glob("*.bin"):
            try:
                if path.stat().st_mtime < cutoff:
                    path.unlink(missing_ok=True)
            except OSError:
                continue
