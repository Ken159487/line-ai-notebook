from __future__ import annotations

import argparse
import asyncio
from typing import Any

from app.config import Settings
from app.database import Database
from app.index_maintenance import reindex_note
from app.services.cloudflare import CloudflareService


async def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rebuild all active note chunks in one Cloudflare embedding space."
    )
    parser.add_argument("--user-id", action="append", default=[])
    parser.add_argument("--concurrency", type=int, default=2)
    args = parser.parse_args()
    if args.concurrency < 1 or args.concurrency > 8:
        raise SystemExit("--concurrency must be between 1 and 8")

    settings = Settings()
    database = Database(settings.database_path)
    database.initialize()
    cloudflare = CloudflareService(
        settings.cloudflare_account_id,
        settings.resolved_cloudflare_api_token,
        settings.cloudflare_model,
        settings.cloudflare_embedding_model,
        vision_model=settings.cloudflare_vision_model,
    )
    user_ids = list(dict.fromkeys(args.user_id or database.list_user_ids()))
    notes = [
        note
        for user_id in user_ids
        for note in database.list_active_notes(user_id)
        if note.get("status") == "ready"
    ]
    semaphore = asyncio.Semaphore(args.concurrency)
    failures: list[tuple[int, str]] = []

    async def run_one(note: dict[str, Any]) -> None:
        async with semaphore:
            try:
                await reindex_note(database, cloudflare, note)
            except Exception as error:
                failures.append((int(note["id"]), str(error)))
            else:
                print(f"reindexed note {int(note['id'])}")

    try:
        await asyncio.gather(*(run_one(note) for note in notes))
    finally:
        await cloudflare.close()

    if failures:
        for note_id, error in failures:
            print(f"failed note {note_id}: {error}")
        raise SystemExit(f"reindex failed for {len(failures)} of {len(notes)} notes")
    print(f"reindexed {len(notes)} notes for {len(user_ids)} users")


if __name__ == "__main__":
    asyncio.run(main())
