"""Durable cache of excerpts fetched from exact public NHS medicine pages."""

import json
import logging
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from time import time
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)
MAX_AGE_SECONDS = 24 * 60 * 60
MAX_PAGES = 2000


def is_nhs_medicine_page(url: str) -> bool:
    parsed = urlsplit(url)
    parts = parsed.path.strip("/").split("/")
    return (
        parsed.scheme == "https"
        and parsed.netloc == "www.nhs.uk"
        and not parsed.query
        and not parsed.fragment
        and len(parts) == 3
        and parts[0] == "medicines"
        and parts[1].isascii()
        and parts[1].replace("-", "").isalnum()
        and parts[2] in {
            f"side-effects-of-{parts[1]}",
            f"about-{parts[1]}",
            f"how-and-when-to-take-{parts[1]}",
            f"common-questions-about-{parts[1]}",
            f"who-can-and-cannot-take-{parts[1]}",
        }
    )


class PublicMedicineCache:
    def __init__(self, path: Path | None = None) -> None:
        default = Path(__file__).resolve().parents[1] / "data" / "public_medicine_cache.sqlite3"
        self.path = path if path is not None else Path(os.getenv("PUBLIC_MEDICINE_CACHE_PATH") or default)

    def read(self, url: str) -> tuple[str, list[str], float] | None:
        if not is_nhs_medicine_page(url) or not self.path.is_file():
            return None
        try:
            with closing(sqlite3.connect(self.path, timeout=0.2)) as db:
                row = db.execute(
                    "SELECT title, paragraphs, fetched_at FROM pages WHERE url = ? AND fetched_at >= ?",
                    (url, time() - MAX_AGE_SECONDS),
                ).fetchone()
            if row and row[2] <= time():
                paragraphs = json.loads(row[1])
                if row[0] and isinstance(paragraphs, list) and all(isinstance(item, str) for item in paragraphs):
                    return row[0], paragraphs, row[2]
        except (OSError, sqlite3.Error, ValueError):
            logger.debug("Public medicine cache could not be read", exc_info=True)
        return None

    def write(self, url: str, title: str, paragraphs: list[str], fetched_at: float) -> None:
        if not is_nhs_medicine_page(url) or not title or not paragraphs:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.path, timeout=0.2)) as db, db:
                db.execute(
                    "CREATE TABLE IF NOT EXISTS pages "
                    "(url TEXT PRIMARY KEY, title TEXT NOT NULL, paragraphs TEXT NOT NULL, fetched_at REAL NOT NULL)"
                )
                db.execute(
                    "INSERT INTO pages VALUES (?, ?, ?, ?) ON CONFLICT(url) DO UPDATE SET "
                    "title = excluded.title, paragraphs = excluded.paragraphs, fetched_at = excluded.fetched_at "
                    "WHERE excluded.fetched_at >= pages.fetched_at",
                    (url, title, json.dumps(paragraphs), fetched_at),
                )
                db.execute("DELETE FROM pages WHERE fetched_at < ?", (time() - MAX_AGE_SECONDS,))
                db.execute(
                    "DELETE FROM pages WHERE url IN "
                    "(SELECT url FROM pages ORDER BY fetched_at DESC, url LIMIT -1 OFFSET ?)",
                    (MAX_PAGES,),
                )
        except (OSError, sqlite3.Error):
            logger.debug("Public medicine cache could not be written", exc_info=True)

    def discard(self, url: str, *, fetched_before: float) -> None:
        if not is_nhs_medicine_page(url) or not self.path.is_file():
            return
        try:
            with closing(sqlite3.connect(self.path, timeout=0.2)) as db, db:
                db.execute("DELETE FROM pages WHERE url = ? AND fetched_at <= ?", (url, fetched_before))
        except (OSError, sqlite3.Error):
            logger.debug("Public medicine cache entry could not be removed", exc_info=True)
