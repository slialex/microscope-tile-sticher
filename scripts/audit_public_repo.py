#!/usr/bin/env python3
"""Reject private, generated, or oversized files from public Git history."""

from __future__ import annotations

from pathlib import Path
import re
import subprocess
import sys


MAX_TRACKED_BYTES = 5 * 1024 * 1024
FORBIDDEN_EXTENSIONS = {".nd2", ".tif", ".tiff"}
FORBIDDEN_PARTS = {
    ".pytest_cache",
    "__pycache__",
    "output",
    "outputs",
    "row_graph",
    "venv",
}
SAMPLE_IDENTIFIER = re.compile(
    r"\d{2}\.\d{2}-P\d+-T\d+-R\d+-S\d+",
    re.IGNORECASE,
)


def _tracked_paths(root: Path) -> list[Path]:
    result = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-z"],
        check=True,
        stdout=subprocess.PIPE,
    )
    names = result.stdout.decode("utf-8", errors="surrogateescape").split("\0")
    return [Path(name) for name in names if name]


def _forbidden_part(part: str) -> bool:
    lowered = part.casefold()
    return (
        lowered in FORBIDDEN_PARTS
        or lowered.startswith(".venv")
        or lowered.startswith("stitch_output")
    )


def audit_repository(root: Path) -> list[str]:
    """Return path-only findings for files that must not be published."""

    root = root.resolve()
    findings: list[str] = []
    for relative in _tracked_paths(root):
        display = relative.as_posix()
        target = root / relative
        if target.is_file() and target.stat().st_size > MAX_TRACKED_BYTES:
            findings.append(f"oversized: {display}")
        if relative.suffix.casefold() in FORBIDDEN_EXTENSIONS:
            findings.append(f"microscopy binary: {display}")
        if any(_forbidden_part(part) for part in relative.parts):
            findings.append(f"generated/private directory: {display}")
        if relative.name.casefold().startswith("system_status_"):
            findings.append(f"system status: {display}")
        if SAMPLE_IDENTIFIER.search(display):
            findings.append(f"sample identifier: {display}")
    return sorted(set(findings))


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    findings = audit_repository(root)
    if findings:
        print("Public repository audit failed:", file=sys.stderr)
        for finding in findings:
            print(f"- {finding}", file=sys.stderr)
        return 1
    print("Public repository audit passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
