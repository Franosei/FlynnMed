"""Fetch current public NHS medicine extracts ahead of chat traffic."""

import argparse
from pathlib import Path

from backend.official_guidance import OfficialGuidanceEngine


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("medicines", nargs="+", help="Generic NHS medicine names")
    parser.add_argument("--cache-path", type=Path, help="SQLite destination used by the chat API")
    options = parser.parse_args()
    guidance = OfficialGuidanceEngine(medicine_cache_path=options.cache_path)
    failed = False
    for name in dict.fromkeys(options.medicines):
        try:
            guidance.search_medicine(name, limit=4, refresh=True)
            count = len(guidance.search_medicine(name, limit=4, cached_only=True))
        except (ValueError, OSError):
            count = 0
        print(f"{name}: {count} eligible public NHS pages in cache")
        failed |= count == 0
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
