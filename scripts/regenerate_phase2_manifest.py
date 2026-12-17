#!/usr/bin/env python3
"""Regenerate PHASE2_BUNDLE_MANIFEST.txt for the ReviewSense Phase 2 review bundle.

Produces a deterministic manifest (sorted by relative path) of every file
slated for inclusion in ReviewSense_Phase2_review.zip, with size and
SHA-256 checksum for each entry. The manifest file itself is excluded
from its own checksum entries.

Excluded directories (recursive):
  data/            — official dataset and generated caches
  .venv/           — virtual environment
  .git/            — Git metadata
  __pycache__/     — Python bytecode caches
  .pytest_cache/   — pytest cache
  .ipynb_checkpoints/ — Jupyter checkpoints

Non-destructive: only writes PHASE2_BUNDLE_MANIFEST.txt; never modifies,
deletes, or overwrites any other project file.

Usage:
  .venv/Scripts/python.exe scripts/regenerate_phase2_manifest.py
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = PROJECT_ROOT / "PHASE2_BUNDLE_MANIFEST.txt"

# Directories to exclude recursively. Any path that starts with one of these
# (relative to PROJECT_ROOT) is skipped entirely, including all nested files
# and subdirectories.
EXCLUDED_DIRS = {
    "data",
    ".venv",
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".ipynb_checkpoints",
}

# Files explicitly excluded by name (even if not under an excluded dir).
EXCLUDED_NAMES = {
    "PHASE2_BUNDLE_MANIFEST.txt",  # manifest does not checksum itself
    ".env",                          # secrets/configuration
}

# File name suffixes to exclude (any file ending with these is excluded).
EXCLUDED_SUFFIXES = {
    ".env",       # .env, .env.local, .env.production, etc.
    ".secret",
    ".key",
    ".pem",
}

# Included file patterns. A file is included if its name matches at least one.
# Using fnmatch-style patterns on the file name only (not full path).
INCLUDE_PATTERNS = [
    "*.md",
    "*.txt",
    "*.py",
    "*.ipynb",
    ".gitignore",
]


def _matches_include_pattern(name: str) -> bool:
    """Return True if the file name matches any include pattern."""
    for pattern in INCLUDE_PATTERNS:
        if fnmatch.fnmatch(name, pattern):
            return True
    return False


def _should_exclude(rel_path: Path) -> bool:
    """Return True if rel_path is under an excluded directory or is an
    explicitly excluded file name/suffix. Exclusions apply recursively."""
    parts = rel_path.parts
    # If any path component matches an excluded dir, skip it (recursive).
    for part in parts:
        if part in EXCLUDED_DIRS:
            return True
    # Explicitly excluded file names (e.g. the manifest itself).
    if rel_path.name in EXCLUDED_NAMES:
        return True
    # Excluded suffixes (e.g. .env, .secret, .key, .pem)
    for suffix in EXCLUDED_SUFFIXES:
        if rel_path.name.endswith(suffix):
            return True
    return False


def _collect_manifest_entries() -> list[tuple[str, int, str]]:
    """Walk the project tree and collect (relative_path, size, sha256)
    for every includable file, sorted deterministically by relative path."""
    entries: list[tuple[str, int, str]] = []

    for path in sorted(PROJECT_ROOT.rglob("*")):
        if not path.is_file():
            continue
        try:
            rel_path = path.relative_to(PROJECT_ROOT)
        except ValueError:
            continue

        if _should_exclude(rel_path):
            continue

        # Apply include patterns (allowlist)
        if not _matches_include_pattern(rel_path.name):
            continue

        # Read bytes and compute SHA-256 incrementally.
        sha256 = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                sha256.update(chunk)

        entries.append((rel_path.as_posix(), path.stat().st_size, sha256.hexdigest()))

    # Deterministic ordering: sort by relative path (POSIX form).
    entries.sort(key=lambda e: e[0])
    return entries


def _write_manifest(entries: list[tuple[str, int, str]]) -> None:
    """Write PHASE2_BUNDLE_MANIFEST.txt from the collected entries."""
    lines: list[str] = []
    lines.append("Phase 2 Review Bundle Manifest")
    lines.append("===============================")
    lines.append("")
    lines.append(f"Total files listed: {len(entries)} (excluding PHASE2_BUNDLE_MANIFEST.txt itself)")
    lines.append(f"Total files in ZIP: {len(entries) + 1} (listed + PHASE2_BUNDLE_MANIFEST.txt)")
    lines.append("")
    lines.append(f"{'Relative Path':<60} {'Size':>10}  SHA-256")
    lines.append(f"{'-'*60} {'-'*10}  {'-'*64}")
    for rel_path, size, sha in entries:
        lines.append(f"{rel_path:<60} {size:>10}  {sha}")
    lines.append("")

    MANIFEST_PATH.write_text("\n".join(lines), encoding="utf-8")


def _verify_manifest() -> int:
    """Verify the existing manifest against the actual files.

    Returns:
        0 if verification passes, 1 if any mismatch or missing file.
    """
    if not MANIFEST_PATH.exists():
        print(f"ERROR: Manifest not found at {MANIFEST_PATH}", file=sys.stderr)
        return 1

    # Parse existing manifest
    expected_entries = {}
    lines = MANIFEST_PATH.read_text(encoding="utf-8").splitlines()

    # Parse header lines to get expected counts
    listed_count = None
    total_count = None
    for line in lines:
        if line.startswith("Total files listed:"):
            try:
                listed_count = int(line.split(":")[1].split("(")[0].strip())
            except (ValueError, IndexError):
                pass
        elif line.startswith("Total files in ZIP:"):
            try:
                total_count = int(line.split(":")[1].split("(")[0].strip())
            except (ValueError, IndexError):
                pass

    # Parse entry lines
    for line in lines:
        line = line.rstrip("\n")
        if (line.startswith("Phase 2") or line.startswith("====")
                or line.startswith("Total") or line.startswith("Relative")
                or line.startswith("----") or not line.strip()):
            continue
        parts = line.split()
        if len(parts) >= 3:
            try:
                sha = parts[-1]
                size = int(parts[-2])
                path = " ".join(parts[:-2])
                expected_entries[path] = {"size": size, "sha256": sha}
            except (ValueError, IndexError):
                continue

    print(f"Manifest entries read: {len(expected_entries)}")
    if listed_count is not None:
        print(f"Header listed count: {listed_count}")
    if total_count is not None:
        print(f"Header total count: {total_count}")

    # Collect actual files
    actual_entries = _collect_manifest_entries()
    actual_dict = {path: {"size": size, "sha256": sha} for path, size, sha in actual_entries}
    print(f"Actual entries collected: {len(actual_entries)}")

    # Check header counts match
    errors = []
    if listed_count is not None and listed_count != len(expected_entries):
        errors.append(f"Header listed count ({listed_count}) != parsed entry count ({len(expected_entries)})")
    if total_count is not None and total_count != len(actual_entries) + 1:
        errors.append(f"Header total count ({total_count}) != actual entries + 1 ({len(actual_entries) + 1})")

    # Check for missing entries (in manifest but not on disk)
    for path, exp in expected_entries.items():
        if path not in actual_dict:
            errors.append(f"MISSING from disk: {path}")
        else:
            act = actual_dict[path]
            if act["size"] != exp["size"]:
                errors.append(f"SIZE MISMATCH: {path} (manifest {exp['size']}, actual {act['size']})")
            if act["sha256"] != exp["sha256"]:
                errors.append(f"SHA-256 MISMATCH: {path}")

    # Check for unlisted entries (on disk but not in manifest)
    for path in actual_dict:
        if path not in expected_entries:
            errors.append(f"UNLISTED in manifest: {path}")

    if errors:
        print("VERIFICATION FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print("VERIFICATION PASSED")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="ReviewSense Phase 2 manifest generator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/regenerate_phase2_manifest.py          # regenerate manifest
  python scripts/regenerate_phase2_manifest.py --verify-only  # verify existing manifest
        """,
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify existing manifest; do not write any file",
    )

    args = parser.parse_args()

    if args.verify_only:
        return _verify_manifest()

    entries = _collect_manifest_entries()
    _write_manifest(entries)
    print(f"Manifest written: {MANIFEST_PATH}")
    print(f"Entries: {len(entries)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
