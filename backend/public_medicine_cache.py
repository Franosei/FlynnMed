"""Durable cache of excerpts fetched from public NHS medicine and official
guidance pages. Used only as a fallback when a live fetch is late or fails."""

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


_OFFICIAL_GUIDANCE_HOSTS = frozenset({
    "www.nice.org.uk", "www.nhs.uk", "medlineplus.gov", "www.cdc.gov", "odphp.health.gov",
    "health.gov", "www.healthquality.va.gov", "b-s-h.org.uk", "www.who.int",
})


def is_official_guidance_page(url: str) -> bool:
    parsed = urlsplit(url)
    return (
        parsed.scheme == "https"
        and parsed.netloc in _OFFICIAL_GUIDANCE_HOSTS
        and not parsed.query
        and not parsed.fragment
    )


class PublicMedicineCache:
    def __init__(
        self,
        path: Path | None = None,
        *,
        url_allowed=is_nhs_medicine_page,
        max_age_seconds: float = MAX_AGE_SECONDS,
        env_var: str = "PUBLIC_MEDICINE_CACHE_PATH",
        default_name: str = "public_medicine_cache.sqlite3",
    ) -> None:
        default = Path(__file__).resolve().parents[1] / "data" / default_name
        self.path = path if path is not None else Path(os.getenv(env_var) or default)
        self._url_allowed = url_allowed
        self._max_age_seconds = max_age_seconds

    def read(self, url: str) -> tuple[str, list[str], float] | None:
        if not self._url_allowed(url) or not self.path.is_file():
            return None
        try:
            with closing(sqlite3.connect(self.path, timeout=0.2)) as db:
                row = db.execute(
                    "SELECT title, paragraphs, fetched_at FROM pages WHERE url = ? AND fetched_at >= ?",
                    (url, time() - self._max_age_seconds),
                ).fetchone()
            if row and row[2] <= time():
                paragraphs = json.loads(row[1])
                if row[0] and isinstance(paragraphs, list) and all(isinstance(item, str) for item in paragraphs):
                    return row[0], paragraphs, row[2]
        except (OSError, sqlite3.Error, ValueError):
            logger.debug("Public medicine cache could not be read", exc_info=True)
        return None

    def write(self, url: str, title: str, paragraphs: list[str], fetched_at: float) -> None:
        if not self._url_allowed(url) or not title or not paragraphs:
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
                db.execute("DELETE FROM pages WHERE fetched_at < ?", (time() - self._max_age_seconds,))
                db.execute(
                    "DELETE FROM pages WHERE url IN "
                    "(SELECT url FROM pages ORDER BY fetched_at DESC, url LIMIT -1 OFFSET ?)",
                    (MAX_PAGES,),
                )
        except (OSError, sqlite3.Error):
            logger.debug("Public medicine cache could not be written", exc_info=True)

    def discard(self, url: str, *, fetched_before: float) -> None:
        if not self._url_allowed(url) or not self.path.is_file():
            return
        try:
            with closing(sqlite3.connect(self.path, timeout=0.2)) as db, db:
                db.execute("DELETE FROM pages WHERE url = ? AND fetched_at <= ?", (url, fetched_before))
        except (OSError, sqlite3.Error):
            logger.debug("Public medicine cache entry could not be removed", exc_info=True)
