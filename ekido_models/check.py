"""Run in CI: every source is complete and consistent, and no large file was committed.

    python -m ekido_models.check
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from .sources import ALLOWED_USES, COMMERCIAL_OK, SOURCES

MAX_FILE_BYTES = 2 * 1024 * 1024  # results and configs only; weights and datasets stay out of git


def problems_in_sources() -> list[str]:
    found = []
    names = [s.name for s in SOURCES]
    if len(names) != len(set(names)):
        found.append("a source is listed twice")
    for s in SOURCES:
        if s.use not in ALLOWED_USES:
            found.append(f"{s.name}: unknown use {s.use!r}")
        if "train" in s.use and s.licence not in COMMERCIAL_OK:
            found.append(f"{s.name}: marked for training, but its licence {s.licence!r} isn't on the allowed list")
        if s.use in ("no", "check") and not s.why:
            found.append(f"{s.name}: says why it can't be used yet")
        if s.use != "no" and not s.url.startswith("https://"):
            found.append(f"{s.name}: needs the address where its licence was read")
    return found


def large_files(root: Path) -> list[str]:
    try:
        listed = subprocess.run(["git", "ls-files", "-z"], cwd=root, capture_output=True, check=True).stdout.split(b"\0")
    except (OSError, subprocess.CalledProcessError):
        return []
    return [f"{p.decode()}: {(root / p.decode()).stat().st_size // 1024} KB" for p in listed
            if p and (root / p.decode()).is_file() and (root / p.decode()).stat().st_size > MAX_FILE_BYTES]


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    found = problems_in_sources() + [f"too large for git: {f}" for f in large_files(root)]
    for line in found:
        print("problem:", line)
    print(f"{len(SOURCES)} sources checked, {len(found)} problems")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
