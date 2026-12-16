"""CLI entrypoint for PhotoGrouper."""

from __future__ import annotations

import argparse
from pathlib import Path

from .app import run_app


def main() -> int:
    parser = argparse.ArgumentParser(description="Group similar photos sorted by size descending.")
    parser.add_argument("folder", nargs="?", help="Optional photo folder to open immediately")
    args = parser.parse_args()

    initial = Path(args.folder).expanduser().resolve() if args.folder else None
    return run_app(initial_folder=initial)


if __name__ == "__main__":
    raise SystemExit(main())
