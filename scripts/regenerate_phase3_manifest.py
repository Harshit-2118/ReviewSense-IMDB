#!/usr/bin/env python3
"""Regenerate PHASE3_BUNDLE_MANIFEST.txt for the ReviewSense Phase 3 review bundle.

Produces a deterministic manifest (sorted by relative path) of every file
slated for inclusion in ReviewSense_Phase3_review.zip, with size and
SHA-256 checksum for each entry. The manifest file itself is excluded
from its own checksum entries.

Excluded directories (recursive):
  data/            — official dataset and generated caches
  .venv/           — virtual environment
  .git/            — Git metadata
  __pycache__/     — Python bytecode caches
  .pytest_cache/   — pytest cache
  .ipynb_checkpoints/ — Jupyter checkpoints

Non-destructive: only writes PHASE3_BUNDLE_MANIFEST.txt; never modifies,
deletes, or overwrites any other project file.

Usage:
  .venv/Scripts/python.exe scripts/regenerate_phase3_manifest.py
  .venv/Scripts/python.exe scripts/regenerate_phase3_manifest.py --verify-only
  .venv/Scripts/python.exe scripts/regenerate_phase3_manifest.py --verify-zip PATH_TO_ZIP
"""

from __future__ import annotations

import argparse
import hashlib
import os
import posixpath
import sys
import zipfile
from pathlib import Path

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = PROJECT_ROOT / "PHASE3_BUNDLE_MANIFEST.txt"

# Exact 51-file allowlist from T9.0 investigation report Section F
# Phase 2 core (32 files) + Phase 3 additions (17) + T9 additions (2)
ALLOWLIST = [
    # Phase 2 core (32 files)
    ".gitignore",
    "IMPLEMENTATION_PLAN.md",
    "PHASE1_VALIDATION.txt",
    "PHASE2_VALIDATION.txt",
    "PHASE2_BUNDLE_MANIFEST.txt",
    "PRD.md",
    "README.md",
    "TECHNICAL_ARCHITECTURE.md",
    "notebooks/00_data_verification.ipynb",
    "reports/data_verification.md",
    "reports/environment_freeze.txt",
    "requirements.txt",
    "scripts/download_data.py",
    "scripts/regenerate_phase2_manifest.py",
    "src/app.py",
    "src/config.py",
    "src/data.py",
    "src/preprocess.py",
    "tests/fixtures/aclImdb/test/neg/10_2.txt",
    "tests/fixtures/aclImdb/test/neg/9_4.txt",
    "tests/fixtures/aclImdb/test/pos/7_7.txt",
    "tests/fixtures/aclImdb/test/pos/8_6.txt",
    "tests/fixtures/aclImdb/train/neg/4_2.txt",
    "tests/fixtures/aclImdb/train/neg/5_3.txt",
    "tests/fixtures/aclImdb/train/neg/6_1.txt",
    "tests/fixtures/aclImdb/train/pos/1_10.txt",
    "tests/fixtures/aclImdb/train/pos/2_9.txt",
    "tests/fixtures/aclImdb/train/pos/3_8.txt",
    "tests/fixtures/aclImdb/train/unsup/11_0.txt",
    "tests/test_data.py",
    "tests/test_preprocess.py",
    "tests/test_smoke.py",
    # Phase 3 additions T0–T8 (17 files)
    "scripts/run_eda.py",
    "src/eda.py",
    "tests/test_eda.py",
    "notebooks/01_eda.ipynb",
    "reports/eda_findings.md",
    "reports/eda_summary.json",
    "reports/figures/fig_01_class_balance.png",
    "reports/figures/fig_02_length_words_hist.png",
    "reports/figures/fig_03_length_chars_hist.png",
    "reports/figures/fig_04_length_box.png",
    "reports/figures/fig_05_top_unigrams.png",
    "reports/figures/fig_06_top_unigrams_filtered.png",
    "reports/figures/fig_07_top_bigrams.png",
    "reports/figures/fig_08_top_bigrams_filtered.png",
    "reports/figures/fig_09_cleaning_effect.png",
    "reports/figures/fig_10_duplicate_audit.png",
    "reports/figures/fig_11_rating_distribution.png",
    # T9 additions (2 files for manifest, excludes self)
    "scripts/regenerate_phase3_manifest.py",
    "PHASE3_VALIDATION.txt",
]

# Verify the allowlist has exactly 51 entries
assert len(ALLOWLIST) == 51, f"ALLOWLIST must have 51 entries, got {len(ALLOWLIST)}"
ALLOWLIST_SET = set(ALLOWLIST)

# Directories to exclude recursively (for unexpected file detection)
EXCLUDED_DIRS = {
    "data",
    ".venv",
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".ipynb_checkpoints",
}

# File names explicitly excluded (even if not under an excluded dir)
EXCLUDED_NAMES = {
    "PHASE3_BUNDLE_MANIFEST.txt",  # manifest does not checksum itself
    "nul",                          # Windows reserved-name anomaly
    ".env",
}

# File name suffixes to exclude
EXCLUDED_SUFFIXES = {
    ".env",       # .env, .env.local, .env.production, etc.
    ".secret",
    ".key",
    ".pem",
}

# Previous review ZIPs to exclude
EXCLUDED_ZIP_PREFIXES = (
    "ReviewSense_T",
    "ReviewSense_Phase2_review",
    "ReviewSense_Phase3_review",
)

# Expected manifest constants
EXPECTED_LISTED_COUNT = 51
EXPECTED_TOTAL_ZIP_COUNT = 52
EXPECTED_TITLE = "Phase 3 Review Bundle Manifest"
EXPECTED_SEPARATOR = "==============================="
EXPECTED_COLUMN_HEADER = f"{'Relative Path':<60} {'Size':>10}  SHA-256"
EXPECTED_COLUMN_SEPARATOR = f"{'-'*60} {'-'*10}  {'-'*64}"

# Exact expected header lines (for strict validation)
EXPECTED_LISTED_LINE = "Total files listed: 51 (excluding PHASE3_BUNDLE_MANIFEST.txt itself)"
EXPECTED_TOTAL_LINE = "Total files in ZIP: 52 (listed + PHASE3_BUNDLE_MANIFEST.txt)"


def _should_exclude_for_detection(rel_path: Path) -> bool:
    """Return True if rel_path should be ignored during unexpected-file detection.
    This mirrors the exclusion logic but is used to filter candidates before
    reporting unexpected files. Checks exclusions BEFORE any file operation.
    """
    parts = rel_path.parts
    for part in parts:
        if part in EXCLUDED_DIRS:
            return True
    if rel_path.name in EXCLUDED_NAMES:
        return True
    for suffix in EXCLUDED_SUFFIXES:
        if rel_path.name.endswith(suffix):
            return True
    # Exclude previous review ZIPs
    if any(rel_path.name.startswith(pfx) for pfx in EXCLUDED_ZIP_PREFIXES):
        return True
    return False


def _check_unexpected_package_candidates() -> list[str]:
    """Scan project root for unexpected package-candidate files.
    Uses pruning traversal that never descends into excluded directories.
    Returns list of error messages (empty if none).
    """
    errors = []

    def walk_pruned(root: Path, prefix_parts: tuple[str, ...]):
        """Recursively walk, pruning excluded directories before descent.
        Checks lexical names BEFORE any file operation.
        """
        try:
            with os.scandir(root) as it:
                for entry in it:
                    # Check lexical name BEFORE any file operation
                    name = entry.name

                    # Skip excluded names immediately (e.g., nul, .env)
                    if name in EXCLUDED_NAMES:
                        continue
                    # Skip excluded suffixes
                    if any(name.endswith(suffix) for suffix in EXCLUDED_SUFFIXES):
                        continue
                    # Skip excluded ZIP prefixes
                    if any(name.startswith(pfx) for pfx in EXCLUDED_ZIP_PREFIXES):
                        continue

                    # Check excluded directories BEFORE calling is_dir()
                    if name in EXCLUDED_DIRS:
                        continue

                    # Build relative path lexically
                    rel_parts = prefix_parts + (name,)
                    rel_str = "/".join(rel_parts)

                    # Now check if it's a directory (after exclusions)
                    if entry.is_dir(follow_symlinks=False):
                        # Recurse into allowed directories
                        walk_pruned(entry.path, rel_parts)
                    else:
                        # It's a file (or symlink) - check if unexpected
                        if rel_str in ALLOWLIST_SET:
                            continue
                        if _should_exclude_for_detection(Path(rel_str)):
                            continue
                        errors.append(f"UNEXPECTED package-candidate file on disk: {rel_str}")
        except OSError as e:
            # Do not silently swallow - fail closed with actionable error
            errors.append(f"SCAN ERROR: Failed to scan directory '{root}': {e}")

    walk_pruned(PROJECT_ROOT, ())
    return errors


def _compute_sha256(filepath: Path) -> str:
    """Compute SHA-256 of a file incrementally in 64 KiB chunks."""
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def _collect_manifest_entries() -> list[tuple[str, int, str]]:
    """Collect (relative_path, size, sha256) for every allowlisted file.

    Returns entries sorted deterministically by relative path (POSIX form).
    """
    entries: list[tuple[str, int, str]] = []

    for rel_str in ALLOWLIST:
        rel_path = Path(rel_str)
        abs_path = PROJECT_ROOT / rel_path

        if not abs_path.exists():
            raise FileNotFoundError(f"Required allowlisted file missing: {rel_str}")
        if not abs_path.is_file():
            raise IsADirectoryError(f"Allowlisted path is not a file: {rel_str}")

        size = abs_path.stat().st_size
        sha = _compute_sha256(abs_path)
        entries.append((rel_path.as_posix(), size, sha))

    # Deterministic ordering: sort by relative path (POSIX form)
    entries.sort(key=lambda e: e[0])
    return entries


def _write_manifest(entries: list[tuple[str, int, str]]) -> None:
    """Write PHASE3_BUNDLE_MANIFEST.txt from the collected entries."""
    lines: list[str] = []
    lines.append("Phase 3 Review Bundle Manifest")
    lines.append("===============================")
    lines.append("")
    lines.append(f"Total files listed: {len(entries)} (excluding PHASE3_BUNDLE_MANIFEST.txt itself)")
    lines.append(f"Total files in ZIP: {len(entries) + 1} (listed + PHASE3_BUNDLE_MANIFEST.txt)")
    lines.append("")
    lines.append(f"{'Relative Path':<60} {'Size':>10}  SHA-256")
    lines.append(f"{'-'*60} {'-'*10}  {'-'*64}")
    for rel_path, size, sha in entries:
        lines.append(f"{rel_path:<60} {size:>10}  {sha}")
    lines.append("")

    MANIFEST_PATH.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Strict Manifest Parser (shared by --verify-only and --verify-zip)
# ---------------------------------------------------------------------------

class ManifestParseError(Exception):
    """Raised when manifest parsing fails validation."""
    pass


def _parse_manifest_strict(content: str) -> tuple[int, int, dict[str, dict[str, int | str]]]:
    """Parse manifest with strict validation.

    Returns (listed_count, total_count, entries_dict).
    Raises ManifestParseError on any format violation.
    """
    lines = content.splitlines()

    # Must have exactly 8 header/table lines minimum + 51 entry lines + optional final newline
    # 8 header lines: title, separator, empty, listed-count, total-count, empty, column-header, column-separator
    if len(lines) < 8:
        raise ManifestParseError(f"Manifest too short: expected at least 8 header lines, got {len(lines)}")

    # 1. Title line (exact match)
    if lines[0] != EXPECTED_TITLE:
        raise ManifestParseError(f"Line 1: invalid title: expected '{EXPECTED_TITLE}', got '{lines[0]}'")

    # 2. Separator line (exact match)
    if lines[1] != EXPECTED_SEPARATOR:
        raise ManifestParseError(f"Line 2: invalid separator: expected '{EXPECTED_SEPARATOR}', got '{lines[1]}'")

    # 3. Empty line
    if lines[2] != "":
        raise ManifestParseError("Line 3: expected empty line after separator")

    # 4. Header: exact "Total files listed: 51 (excluding PHASE3_BUNDLE_MANIFEST.txt itself)"
    if lines[3] != EXPECTED_LISTED_LINE:
        raise ManifestParseError(f"Line 4: malformed 'Total files listed:' header: got '{lines[3]}'")
    listed_count = EXPECTED_LISTED_COUNT  # Known exact value

    # 5. Header: exact "Total files in ZIP: 52 (listed + PHASE3_BUNDLE_MANIFEST.txt)"
    if lines[4] != EXPECTED_TOTAL_LINE:
        raise ManifestParseError(f"Line 5: malformed 'Total files in ZIP:' header: got '{lines[4]}'")
    total_count = EXPECTED_TOTAL_ZIP_COUNT  # Known exact value

    # 6. Empty line
    if lines[5] != "":
        raise ManifestParseError("Line 6: expected empty line after header counts")

    # 7. Column header (exact match)
    if lines[6] != EXPECTED_COLUMN_HEADER:
        raise ManifestParseError(f"Line 7: invalid column header: expected '{EXPECTED_COLUMN_HEADER}', got '{lines[6]}'")

    # 8. Column separator (exact match)
    if lines[7] != EXPECTED_COLUMN_SEPARATOR:
        raise ManifestParseError(f"Line 8: invalid column separator: expected '{EXPECTED_COLUMN_SEPARATOR}', got '{lines[7]}'")

    # Parse entry lines (from line 9 onwards, i.e., lines[8:])
    entries = {}
    seen_paths = set()

    for i, line in enumerate(lines[8:], start=9):
        # Reject blank lines inside the entry table
        if not line.strip():
            raise ManifestParseError(f"Line {i}: blank line not permitted inside entry table")

        # Fixed-width parsing: path is first 60 chars, 1 space, size is 10 chars (61-71), 2 spaces, SHA is rest (73+)
        if len(line) < 73:
            raise ManifestParseError(f"Line {i}: entry line too short ({len(line)} chars, minimum 73)")

        # Validate exact column structure
        if line[60] != " " or line[71:73] != "  ":
            raise ManifestParseError(f"Line {i}: malformed column separators")

        path = line[:60].rstrip()
        size_str = line[61:71].strip()
        sha = line[73:].strip()

        if not path:
            raise ManifestParseError(f"Line {i}: empty path")

        # Check duplicate paths
        if path in seen_paths:
            raise ManifestParseError(f"Line {i}: duplicate path '{path}'")
        seen_paths.add(path)

        # Path must be in allowlist
        if path not in ALLOWLIST_SET:
            raise ManifestParseError(f"Line {i}: path '{path}' not in allowlist")

        # Parse size
        try:
            size = int(size_str)
        except ValueError:
            raise ManifestParseError(f"Line {i}: invalid size '{size_str}' for path '{path}'")
        if size < 0:
            raise ManifestParseError(f"Line {i}: negative size {size} for path '{path}'")

        # Validate SHA-256: must be 64 lowercase hex chars
        if len(sha) != 64:
            raise ManifestParseError(f"Line {i}: SHA-256 must be 64 hex chars, got {len(sha)} for '{path}'")
        if sha != sha.lower():
            raise ManifestParseError(f"Line {i}: SHA-256 must be lowercase hex, got '{sha}' for '{path}'")
        try:
            int(sha, 16)
        except ValueError:
            raise ManifestParseError(f"Line {i}: SHA-256 contains non-hex chars for '{path}'")

        # Reconstruct canonical row and verify exact byte-for-byte match
        canonical_row = f"{path:<60} {size:>10}  {sha}"
        if line != canonical_row:
            raise ManifestParseError(f"Line {i}: row formatting mismatch (expected '{canonical_row}', got '{line}')")

        entries[path] = {"size": size, "sha256": sha}

    # Validate entry counts
    if len(entries) != EXPECTED_LISTED_COUNT:
        raise ManifestParseError(f"Expected exactly {EXPECTED_LISTED_COUNT} manifest entries, got {len(entries)}")

    if listed_count != EXPECTED_LISTED_COUNT:
        raise ManifestParseError(f"Header listed count {listed_count} != expected {EXPECTED_LISTED_COUNT}")

    if total_count != EXPECTED_TOTAL_ZIP_COUNT:
        raise ManifestParseError(f"Header total count {total_count} != expected {EXPECTED_TOTAL_ZIP_COUNT}")

    # Check all allowlist entries are present
    missing = ALLOWLIST_SET - set(entries.keys())
    if missing:
        raise ManifestParseError(f"Missing allowlist entries in manifest: {sorted(missing)}")

    # Check path ordering (deterministic)
    sorted_paths = sorted(entries.keys())
    if list(entries.keys()) != sorted_paths:
        raise ManifestParseError("Manifest entries not sorted by relative path")

    return listed_count, total_count, entries


def _verify_manifest() -> int:
    """Verify the existing manifest against the actual files.

    Returns:
        0 if verification passes, 1 if any mismatch or missing file.
    """
    if not MANIFEST_PATH.exists():
        print(f"ERROR: Manifest not found at {MANIFEST_PATH}", file=sys.stderr)
        return 1

    # Parse manifest with strict validation
    try:
        content = MANIFEST_PATH.read_text(encoding="utf-8")
        listed_count, total_count, expected_entries = _parse_manifest_strict(content)
    except ManifestParseError as e:
        print(f"VERIFICATION FAILED: Manifest parse error: {e}", file=sys.stderr)
        return 1
    except Exception as e:
        print(f"VERIFICATION FAILED: Unexpected error parsing manifest: {e}", file=sys.stderr)
        return 1

    print(f"Manifest entries read: {len(expected_entries)}")
    print(f"Header listed count: {listed_count}")
    print(f"Header total count: {total_count}")

    # Collect actual files from allowlist
    try:
        actual_entries = _collect_manifest_entries()
    except (FileNotFoundError, IsADirectoryError) as e:
        print(f"VERIFICATION FAILED: {e}", file=sys.stderr)
        return 1
    actual_dict = {path: {"size": size, "sha256": sha} for path, size, sha in actual_entries}
    print(f"Actual entries collected: {len(actual_entries)}")

    # Check header counts match (already validated in parser, but double-check)
    errors = []
    if listed_count != len(expected_entries):
        errors.append(f"Header listed count ({listed_count}) != parsed entry count ({len(expected_entries)})")
    if total_count != len(actual_entries) + 1:
        errors.append(f"Header total count ({total_count}) != actual entries + 1 ({len(actual_entries) + 1})")

    # Compare each entry
    for path, exp in expected_entries.items():
        if path not in actual_dict:
            errors.append(f"MISSING from disk: {path}")
        else:
            act = actual_dict[path]
            if act["size"] != exp["size"]:
                errors.append(f"SIZE MISMATCH: {path} (manifest {exp['size']}, actual {act['size']})")
            if act["sha256"] != exp["sha256"]:
                errors.append(f"SHA-256 MISMATCH: {path} (manifest {exp['sha256']}, actual {act['sha256']})")

    # Check for unexpected package-candidate files on disk
    unexpected_errors = _check_unexpected_package_candidates()
    errors.extend(unexpected_errors)

    if errors:
        print("VERIFICATION FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print("VERIFICATION PASSED")
    return 0


def _verify_zip(zip_path: Path) -> int:
    """Verify a ZIP file directly using zipfile module without extraction.

    Returns:
        0 if verification passes, 1 if any mismatch or error.
    """
    if not zip_path.exists():
        print(f"ERROR: ZIP file not found: {zip_path}", file=sys.stderr)
        return 1

    # Parse on-disk manifest with strict validation
    if not MANIFEST_PATH.exists():
        print(f"ERROR: On-disk manifest not found at {MANIFEST_PATH}", file=sys.stderr)
        return 1

    try:
        content = MANIFEST_PATH.read_text(encoding="utf-8")
        listed_count, total_count, expected_entries = _parse_manifest_strict(content)
    except ManifestParseError as e:
        print(f"ERROR: On-disk manifest parse error: {e}", file=sys.stderr)
        return 1

    print(f"On-disk manifest entries: {len(expected_entries)}")

    # Build the exact expected ZIP member set
    expected_zip_members = set(expected_entries.keys()) | {"PHASE3_BUNDLE_MANIFEST.txt"}

    # Open ZIP once and do all checks
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zip_members = zf.infolist()

            errors = []
            zip_info = {}
            seen_names = set()
            invalid_members = set()  # Track members with structural errors

            # ===== PHASE 1: Structural validation (before ANY hashing) =====
            for info in zip_members:
                member = info.filename

                # Check for duplicate names
                if member in seen_names:
                    errors.append(f"DUPLICATE ZIP member name: {member}")
                    invalid_members.add(member)
                seen_names.add(member)

                # Check for unsafe paths (absolute, traversal, drive-qualified, backslash, noncanonical)
                if member.startswith("/"):
                    errors.append(f"UNSAFE ZIP path (absolute): {member}")
                    invalid_members.add(member)
                if "\\" in member:
                    errors.append(f"UNSAFE ZIP path (backslash): {member}")
                    invalid_members.add(member)
                elif ".." in member.split("/"):
                    errors.append(f"UNSAFE ZIP path (traversal): {member}")
                    invalid_members.add(member)
                elif len(member) >= 2 and member[1] == ":" and member[0].isalpha():
                    # Drive-qualified path like C:/path (ZIP normalizes backslashes)
                    errors.append(f"UNSAFE ZIP path (drive-qualified): {member}")
                    invalid_members.add(member)
                # Check noncanonical POSIX paths (e.g., folder/./file, folder/../file, //)
                normalized = posixpath.normpath(member)
                if normalized != member:
                    errors.append(f"UNSAFE ZIP path (noncanonical): {member}")
                    invalid_members.add(member)
                elif "" in member.split("/"):  # Empty component (e.g., //)
                    errors.append(f"UNSAFE ZIP path (empty component): {member}")
                    invalid_members.add(member)
                elif "." in member.split("/"):  # Dot component (e.g., folder/./file)
                    errors.append(f"UNSAFE ZIP path (dot component): {member}")
                    invalid_members.add(member)

                if info.is_dir():
                    errors.append(f"ZIP contains directory entry (not expected): {member}")
                    invalid_members.add(member)
                    continue

            # Check for missing expected members
            for expected in expected_zip_members:
                if expected not in seen_names:
                    errors.append(f"MISSING from ZIP: {expected}")

            # Check for unexpected members
            unexpected_members = seen_names - expected_zip_members
            for member in unexpected_members:
                if member not in invalid_members:
                    errors.append(f"UNEXPECTED ZIP member: {member}")
                    invalid_members.add(member)  # Ensure we don't hash it

            # If ANY structural error, fail immediately - do NOT hash
            if errors:
                print("ZIP VERIFICATION FAILED:", file=sys.stderr)
                for err in errors:
                    print(f"  - {err}", file=sys.stderr)
                return 1

            # ===== PHASE 2: Hash member streams (only valid entries) =====
            for info in zip_members:
                member = info.filename

                if member in invalid_members:
                    continue  # Skip hashing for entries with structural errors

                if info.is_dir():
                    continue

                # Compute SHA-256 of member stream
                sha256 = hashlib.sha256()
                try:
                    with zf.open(member, "r") as mf:
                        for chunk in iter(lambda: mf.read(65536), b""):
                            sha256.update(chunk)
                except Exception as e:
                    errors.append(f"ERROR hashing ZIP member {member}: {e}")
                    continue

                zip_info[member] = {
                    "size": info.file_size,
                    "sha256": sha256.hexdigest(),
                }

            # 5. Manifest inside ZIP is BYTE-EXACT to on-disk manifest (size + content)
            # Use the SAME zf object - no second ZipFile open
            on_disk_bytes = MANIFEST_PATH.read_bytes()
            if "PHASE3_BUNDLE_MANIFEST.txt" in zip_info:
                zip_manifest_info = zip_info["PHASE3_BUNDLE_MANIFEST.txt"]

                # Check uncompressed size
                if zip_manifest_info["size"] != len(on_disk_bytes):
                    errors.append(f"ZIP SIZE MISMATCH: PHASE3_BUNDLE_MANIFEST.txt (manifest {len(on_disk_bytes)}, ZIP {zip_manifest_info['size']})")

                # Check byte-exact content by comparing actual bytes using SAME zf
                try:
                    zip_manifest_bytes = zf.read("PHASE3_BUNDLE_MANIFEST.txt")
                    if zip_manifest_bytes != on_disk_bytes:
                        errors.append("Manifest inside ZIP differs from on-disk manifest (byte mismatch)")
                except Exception as e:
                    errors.append(f"ERROR reading manifest from ZIP: {e}")

    except zipfile.BadZipFile as e:
        print(f"ERROR: Invalid or corrupt ZIP file: {e}", file=sys.stderr)
        return 1
    except Exception as e:
        print(f"ERROR: Failed to open ZIP: {e}", file=sys.stderr)
        return 1

    # Require exactly 52 ZIP members (51 listed + 1 manifest)
    if len(zip_info) != EXPECTED_TOTAL_ZIP_COUNT:
        errors.append(f"ZIP has {len(zip_info)} valid members, expected exactly {EXPECTED_TOTAL_ZIP_COUNT}")

    # 1. Every manifest-listed path exists in the ZIP
    for path in expected_entries:
        if path not in zip_info:
            errors.append(f"MISSING from ZIP: {path}")

    # 2. Uncompressed size matches manifest
    # 3. SHA-256 matches manifest
    for path, exp in expected_entries.items():
        if path in zip_info:
            act = zip_info[path]
            if act["size"] != exp["size"]:
                errors.append(f"ZIP SIZE MISMATCH: {path} (manifest {exp['size']}, ZIP {act['size']})")
            if act["sha256"] != exp["sha256"]:
                errors.append(f"ZIP SHA-256 MISMATCH: {path}")

    # 4. Must have exactly one PHASE3_BUNDLE_MANIFEST.txt and no other unlisted members
    if "PHASE3_BUNDLE_MANIFEST.txt" not in zip_info:
        errors.append("REQUIRED PHASE3_BUNDLE_MANIFEST.txt missing from ZIP")

    unlisted = set(zip_info.keys()) - set(expected_entries.keys())
    for path in unlisted:
        if path != "PHASE3_BUNDLE_MANIFEST.txt":
            errors.append(f"UNEXPECTED ZIP member: {path}")

    # 6. ZIP path structure conforms to Phase 2-compatible layout (POSIX separators)
    # (Already validated backslash in Phase 1, but double-check)
    for member in zip_info:
        if "\\" in member:
            errors.append(f"ZIP member uses backslash separator: {member}")

    if errors:
        print("ZIP VERIFICATION FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print("ZIP VERIFICATION PASSED")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="ReviewSense Phase 3 manifest generator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/regenerate_phase3_manifest.py              # regenerate manifest
  python scripts/regenerate_phase3_manifest.py --verify-only  # verify existing manifest
  python scripts/regenerate_phase3_manifest.py --verify-zip ReviewSense_Phase3_review.zip
        """,
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify existing manifest; do not write any file",
    )
    parser.add_argument(
        "--verify-zip",
        metavar="ZIP_PATH",
        help="Verify a ZIP file against the on-disk manifest using direct zipfile inspection",
    )

    args = parser.parse_args()

    if args.verify_only:
        return _verify_manifest()

    if args.verify_zip:
        return _verify_zip(Path(args.verify_zip))

    # Normal generation: check for unexpected files first
    unexpected_errors = _check_unexpected_package_candidates()
    if unexpected_errors:
        print("GENERATION FAILED: Unexpected package-candidate files found:", file=sys.stderr)
        for err in unexpected_errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    entries = _collect_manifest_entries()
    _write_manifest(entries)
    print(f"Manifest written: {MANIFEST_PATH}")
    print(f"Entries: {len(entries)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())