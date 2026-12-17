#!/usr/bin/env python3
"""Reproducible dataset acquisition and verification for ReviewSense.

Downloads the official Stanford IMDB archive, verifies its integrity,
and extracts it safely. Idempotent: re-running reuses existing verified files.

Both the normal mode and ``--verify-only`` run the approved verification
workflow (technical architecture, data flow step 1): archive size and
incremental SHA-256 verification; training counts from the loaded
training split; test counts from the structure-only inspection; both
compared by ``verify_dataset()``. Both modes write the verification
report from the collected results, and a failed run writes an accurate
FAILED report so a stale successful report can never survive a failure.
"""

import argparse
import hashlib
import os
import posixpath
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from datetime import date
from pathlib import Path

# Ensure src is importable when run as a script
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (
    ARCHIVE_PATH,
    ARCHIVE_VERIFICATION_NOTE,
    DATASET_DIR,
    DATASET_NAME,
    DOWNLOAD_PROVENANCE,
    EXPECTED_ARCHIVE_SHA256,
    EXPECTED_ARCHIVE_SIZE_BYTES,
    EXPECTED_FILE_COUNTS,
    PROJECT_ROOT,
    RAW_DATA_DIR,
    REPORTS_DIR,
    STANFORD_ARCHIVE_URL,
)
from src.data import (
    count_review_files,
    inspect_dataset,
    inspect_test_split_structure,
    load_training_split,
    verify_dataset,
)

# The project's actual verification report. Synthetic unit tests must
# pass their own temporary report_path and never write here.
DEFAULT_REPORT_PATH = REPORTS_DIR / "data_verification.md"


def calculate_sha256(filepath: Path, chunk_size: int = 8192) -> str:
    """Calculate SHA-256 hash incrementally without loading entire file into memory."""
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def verify_archive(archive_path: Path) -> tuple[bool, str]:
    """Verify archive size and SHA-256.

    Returns:
        Tuple of (is_valid, message).
    """
    if not archive_path.exists():
        return False, f"Archive not found: {archive_path}"

    # Check size
    actual_size = archive_path.stat().st_size
    if actual_size != EXPECTED_ARCHIVE_SIZE_BYTES:
        return False, (
            f"Archive size mismatch: expected {EXPECTED_ARCHIVE_SIZE_BYTES} bytes, "
            f"got {actual_size} bytes"
        )

    # Check SHA-256
    actual_sha256 = calculate_sha256(archive_path)
    if actual_sha256 != EXPECTED_ARCHIVE_SHA256:
        return False, (
            f"Archive SHA-256 mismatch: expected {EXPECTED_ARCHIVE_SHA256}, "
            f"got {actual_sha256}"
        )

    return True, "Archive verification passed"


def download_archive(archive_path: Path, url: str) -> tuple[bool, str]:
    """Download archive from the official Stanford URL to a temporary file,
    verify, then promote without overwriting an existing archive.

    The verified download is promoted with a no-clobber hard link (or an
    exclusive-create copy on filesystems without hard-link support). An
    archive that appears at the destination during the download is
    preserved untouched and the verified temporary download is discarded;
    no unlink/replace window exists at the destination.

    Returns:
        Tuple of (success, message).
    """
    archive_path.parent.mkdir(parents=True, exist_ok=True)

    # Download to temporary file first
    with tempfile.NamedTemporaryFile(
        dir=archive_path.parent, delete=False, suffix=".tar.gz.part"
    ) as tmp_file:
        tmp_path = Path(tmp_file.name)

    try:
        print(f"Downloading from {url}...")
        urllib.request.urlretrieve(url, tmp_path)

        # Verify the downloaded file
        actual_size = tmp_path.stat().st_size
        if actual_size != EXPECTED_ARCHIVE_SIZE_BYTES:
            tmp_path.unlink(missing_ok=True)
            return False, (
                f"Downloaded archive size mismatch: expected {EXPECTED_ARCHIVE_SIZE_BYTES} bytes, "
                f"got {actual_size} bytes"
            )

        actual_sha256 = calculate_sha256(tmp_path)
        if actual_sha256 != EXPECTED_ARCHIVE_SHA256:
            tmp_path.unlink(missing_ok=True)
            return False, (
                f"Downloaded archive SHA-256 mismatch: expected {EXPECTED_ARCHIVE_SHA256}, "
                f"got {actual_sha256}"
            )

        # Promote the verified download without overwriting: never unlink
        # or replace a file that may have appeared at the destination.
        try:
            os.link(tmp_path, archive_path)
        except FileExistsError:
            tmp_path.unlink(missing_ok=True)
            return False, (
                f"Archive already exists at {archive_path}; "
                "existing file preserved, verified download discarded"
            )
        except OSError:
            # Filesystems without hard-link support (e.g. some network
            # shares): fall back to an exclusive-create copy, which still
            # never overwrites an existing archive.
            try:
                fd = os.open(archive_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                with os.fdopen(fd, "wb") as destination, open(tmp_path, "rb") as source:
                    shutil.copyfileobj(source, destination)
            except FileExistsError:
                tmp_path.unlink(missing_ok=True)
                return False, (
                    f"Archive already exists at {archive_path}; "
                    "existing file preserved, verified download discarded"
                )
            except OSError:
                # Remove only the partial file this fallback created.
                archive_path.unlink(missing_ok=True)
                tmp_path.unlink(missing_ok=True)
                return False, f"Failed to promote verified download to {archive_path}"

        tmp_path.unlink(missing_ok=True)
        return True, f"Downloaded and verified to {archive_path}"

    except urllib.error.URLError as e:
        tmp_path.unlink(missing_ok=True)
        return False, f"Failed to download from Stanford URL: {e}"
    except Exception as e:
        tmp_path.unlink(missing_ok=True)
        return False, f"Unexpected error during download: {e}"


def preserve_invalid_archive(archive_path: Path) -> Path:
    """Rename an existing invalid archive to a .invalid backup.

    The backup name is the archive's own filename plus the suffix
    ``.invalid`` — e.g. ``aclImdb_v1.tar.gz`` becomes
    ``aclImdb_v1.tar.gz.invalid`` — preserving the complete original
    filename including its extension.

    If the backup already exists, fails clearly and never deletes or
    overwrites it.

    Args:
        archive_path: Path to the invalid archive.

    Returns:
        Path to the backup file.

    Raises:
        FileExistsError: If the backup path already exists.
    """
    backup_path = archive_path.with_name(archive_path.name + ".invalid")
    if backup_path.exists():
        raise FileExistsError(
            f"Backup path already exists: {backup_path}. "
            f"Refusing to delete or overwrite it. Remove it manually."
        )
    archive_path.rename(backup_path)
    return backup_path


def is_safe_member(member: tarfile.TarInfo, extract_root: Path) -> bool:
    """Check if a tar member is safe to extract.

    Uses POSIX path rules (tar archives store POSIX paths).
    Rejects:
    - Absolute paths
    - Windows drive paths (C:, D:, etc.)
    - UNC paths (//server/share)
    - Path traversal components (..)
    - Symlinks and hard links
    - Special files (devices, FIFOs, sockets, etc.)
    - Backslash path forms that could be used for traversal
    - Any member type other than an ordinary file or directory
      (explicit regular-file/directory allowlist)
    """
    name = member.name

    # Reject empty names
    if not name:
        return False

    # Reject absolute POSIX paths
    if posixpath.isabs(name):
        return False

    # Reject Windows drive paths (e.g., "C:foo", "C:/foo")
    if len(name) >= 2 and name[1] == ":" and name[0].isalpha():
        return False

    # Reject UNC paths (//server/share)
    if name.startswith("//") or name.startswith("\\"):
        return False

    # Split by POSIX separator for traversal check
    parts = name.split("/")

    # Reject path traversal components
    if ".." in parts:
        return False

    # Reject sibling-prefix traversal attempts (e.g., "aclImdb/../evil")
    # Also reject leading ".." which would be caught above but be explicit
    if any(p == ".." for p in parts):
        return False

    # Reject backslash path traversal attempts (defensive: tar uses POSIX but be safe)
    # Check for backslash separators and traversal
    backslash_parts = name.split("\\")
    if ".." in backslash_parts or any(p == ".." for p in backslash_parts):
        return False

    # Explicit allowlist: only ordinary files and directories may be
    # extracted. Every other member type — links, devices, FIFOs and any
    # other special form — is rejected.
    if not (member.isfile() or member.isdir()):
        return False

    # Reject symlinks and hard links
    if member.issym() or member.islnk():
        return False

    # Reject special files (devices, FIFOs, sockets, etc.)
    if member.isdev() or member.isfifo() or member.ischr() or member.isblk():
        return False

    # Ensure the extracted path stays within extract_root using genuine containment check
    try:
        # Resolve the target path using POSIX join (since tar uses POSIX paths)
        target_path = (extract_root / name).resolve()
        extract_root_resolved = extract_root.resolve()

        # Use pathlib's is_relative_to for genuine containment (Python 3.9+)
        if not target_path.is_relative_to(extract_root_resolved):
            return False
    except Exception:
        return False

    return True


def safe_extract(archive_path: Path, extract_root: Path) -> tuple[bool, str]:
    """Safely extract tar.gz archive to a staging directory first.

    The supplied extract_root controls the final destination.
    Does not overwrite an existing valid dataset.
    If a dataset destination already exists but is invalid, fails clearly and preserves it.
    Validates every TAR member before extracting.
    Allows only ordinary files and directories.
    Rejects absolute paths, traversal, Windows drive paths, UNC paths,
    backslash traversal, symlinks, hard links, devices, FIFOs and other special entries.
    Uses genuine resolved-path containment validation.
    Extracts into staging and verifies before promotion.
    Uses atomic promotion where possible.
    Does not overwrite any existing archive backup.

    Returns:
        Tuple of (success, message).
    """
    # Determine the final dataset destination from extract_root
    final_dataset_dir = extract_root / DATASET_NAME

    # First check if a valid dataset already exists at the target location
    if final_dataset_dir.exists():
        valid, inspection = verify_existing_dataset(final_dataset_dir)
        if valid:
            return True, f"Valid dataset already exists at {final_dataset_dir}, skipping extraction"
        else:
            # Existing but invalid - fail clearly and preserve it
            return False, f"Dataset destination exists but is invalid at {final_dataset_dir}. Preserving for inspection."

    # Create temporary staging directory
    with tempfile.TemporaryDirectory(prefix="aclimdb_extract_") as staging_dir:
        staging_path = Path(staging_dir)

        try:
            with tarfile.open(archive_path, "r:gz") as tar:
                members = tar.getmembers()

                # Validate all members before extracting
                for member in members:
                    if not is_safe_member(member, staging_path):
                        return False, f"Unsafe archive member rejected: {member.name}"

                # Extract all validated members
                tar.extractall(path=staging_path)

                # Find the extracted dataset directory (should be 'aclImdb')
                extracted_dirs = [d for d in staging_path.iterdir() if d.is_dir()]
                if len(extracted_dirs) != 1:
                    return False, f"Expected single top-level directory in archive, found: {extracted_dirs}"

                extracted_dataset = extracted_dirs[0]

                # Verify structure before promoting
                inspection = inspect_dataset(extracted_dataset, EXPECTED_FILE_COUNTS)
                if not inspection["passed"]:
                    return False, f"Extracted dataset verification failed: {inspection}"

                # Atomic promotion: fail safely if destination already exists
                if final_dataset_dir.exists():
                    return False, (
                        f"Dataset destination already exists: {final_dataset_dir}. "
                        f"Refusing to overwrite. Preserving existing contents."
                    )

                shutil.move(str(extracted_dataset), str(final_dataset_dir))

            return True, f"Extracted and verified to {final_dataset_dir}"

        except tarfile.TarError as e:
            return False, f"Archive extraction failed: {e}"
        except Exception as e:
            return False, f"Unexpected error during extraction: {e}"


def verify_existing_dataset(dataset_dir: Path) -> tuple[bool, dict]:
    """Verify existing extracted dataset without re-extracting.

    Returns:
        Tuple of (is_valid, inspection_result).
    """
    if not dataset_dir.exists():
        return False, {"error": "Dataset directory does not exist"}

    inspection = inspect_dataset(dataset_dir, EXPECTED_FILE_COUNTS)
    return inspection["passed"], inspection


def _display_path(path) -> str:
    """Render a path relative to the project root when possible."""
    try:
        return Path(path).resolve().relative_to(PROJECT_ROOT).as_posix()
    except (ValueError, OSError):
        return str(path)


def _gitignore_covers_data_raw() -> bool:
    """Check that .gitignore actually ignores data/raw/."""
    gitignore_path = PROJECT_ROOT / ".gitignore"
    if not gitignore_path.exists():
        return False
    try:
        lines = gitignore_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return False
    return any(line.strip() == "data/raw/" for line in lines)


def generate_verification_report(results: dict, report_path: Path) -> Path:
    """Write the Markdown data verification report to report_path.

    Every status in the generated report is derived from the supplied
    results dictionary; no unconditional success statement is emitted.
    A failed run writes an accurate FAILED report, so a failure can
    never leave an earlier successful report in place.

    Args:
        results: Verification results collected by the run modes
            (see _collect_verification_results).
        report_path: Destination path of the report.

    Returns:
        Path to the written report.
    """
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    archive = results["archive"]
    dataset = results["dataset"]
    training = results["training_load"]
    test_structure = results.get("test_structure", {})
    verification = results.get("verification", {})
    overall = bool(results.get("overall_passed", False))

    expected_counts = EXPECTED_FILE_COUNTS
    expected_train_total = (
        expected_counts["train/pos"] + expected_counts["train/neg"]
    )
    gitignore_ok = _gitignore_covers_data_raw()

    lines: list[str] = []
    lines.append("# ReviewSense — Data Verification Report")
    lines.append("")
    lines.append(f"**Date:** {results['generated']}")
    lines.append("**Project:** ReviewSense — Movie Review Sentiment Analysis")
    lines.append("**Phase:** 1 — Data Collection (Stage 1)")
    lines.append("**Dataset:** Stanford IMDB Large Movie Review Dataset (ACL 2011)")
    lines.append(f"**Mode:** {results['mode']}")
    lines.append("")
    lines.append("---")
    lines.append("")

    # --- 1. Source and provenance -------------------------------------
    lines.append("## 1. Dataset Source and Provenance")
    lines.append("")
    lines.append("| Property | Value |")
    lines.append("|----------|-------|")
    lines.append("| **Original Source** | Stanford AI Lab: <https://ai.stanford.edu/~amaas/data/sentiment/> |")
    lines.append("| **Archive Filename** | `aclImdb_v1.tar.gz` |")
    lines.append(f"| **Expected Archive Size** | {EXPECTED_ARCHIVE_SIZE_BYTES:,} bytes |")
    lines.append(f"| **Expected SHA-256** | `{EXPECTED_ARCHIVE_SHA256}` |")
    lines.append(f"| **Official Archive URL** | `{STANFORD_ARCHIVE_URL}` |")
    lines.append("")
    lines.append("> **Provenance:**")
    for sentence in DOWNLOAD_PROVENANCE.strip().split(". "):
        sentence = sentence.strip()
        if not sentence:
            continue
        if not sentence.endswith("."):
            sentence += "."
        lines.append(f"> {sentence}")
    lines.append(">")
    lines.append(f"> {ARCHIVE_VERIFICATION_NOTE.strip()}")
    lines.append("")
    lines.append("---")
    lines.append("")

    # --- 2. Archive verification --------------------------------------
    lines.append("## 2. Archive Verification")
    lines.append("")
    lines.append("| Property | Value |")
    lines.append("|----------|-------|")
    lines.append(f"| **Archive Path** | `{_display_path(archive['path'])}` |")
    lines.append(f"| **Archive Exists** | {'Yes' if archive['exists'] else 'No'} |")
    if archive["size_bytes"] is None:
        lines.append("| **Size** | not available (archive missing) |")
        lines.append(f"| **Expected Size** | {archive['expected_size_bytes']:,} bytes |")
    else:
        size_match = archive["size_bytes"] == archive["expected_size_bytes"]
        lines.append(
            f"| **Size** | {archive['size_bytes']:,} bytes (expected "
            f"{archive['expected_size_bytes']:,}) — "
            f"{'MATCH' if size_match else 'MISMATCH'} |"
        )
    if archive["sha256"] is None:
        lines.append("| **SHA-256** | not available (archive missing) |")
    else:
        sha_match = archive["sha256"] == archive["expected_sha256"]
        lines.append(
            f"| **SHA-256** | `{archive['sha256']}` — "
            f"{'MATCH' if sha_match else 'MISMATCH'} with expected "
            f"`{archive['expected_sha256']}` |"
        )
    lines.append(
        f"| **Status** | {'PASS' if archive['valid'] else 'FAIL'} — "
        f"{archive['message']} |"
    )
    lines.append("")
    lines.append("SHA-256 is calculated incrementally (streaming, not loaded fully into memory).")
    lines.append("")
    lines.append("---")
    lines.append("")

    # --- 3. Extracted dataset location --------------------------------
    lines.append("## 3. Extracted Dataset Location")
    lines.append("")
    lines.append("| Property | Value |")
    lines.append("|----------|-------|")
    lines.append(f"| **Extracted Root** | `{_display_path(dataset['path'])}` |")
    lines.append(
        f"| **Dataset Directory Exists** | {'Yes' if dataset['exists'] else 'No'} |"
    )
    lines.append(
        f"| **Git Ignore Status** | "
        f"{'`data/raw/` is ignored by `.gitignore`' if gitignore_ok else 'NOT ignored — check `.gitignore`'} |"
    )
    lines.append("")
    lines.append("---")
    lines.append("")

    # --- 4. Directory structure and file counts ------------------------
    lines.append("## 4. Directory Structure and File Counts")
    lines.append("")
    lines.append("### Directory Existence")
    lines.append("")
    lines.append("| Directory | Exists |")
    lines.append("|-----------|--------|")
    required_directories = dataset.get("required_directories", {})
    file_counts = dataset.get("file_counts", {})
    for rel_dir in expected_counts:
        exists = required_directories.get(rel_dir)
        if exists is None:
            exists_str = "Not inspected"
        elif exists:
            exists_str = "Yes"
        else:
            exists_str = "MISSING"
        lines.append(f"| `{rel_dir}` | {exists_str} |")
    lines.append("")
    lines.append("### File Counts (expected vs actual)")
    lines.append("")
    lines.append("| Directory | Expected | Actual | Status |")
    lines.append("|-----------|----------|--------|--------|")
    for rel_dir, expected in expected_counts.items():
        exists = required_directories.get(rel_dir)
        actual = file_counts.get(rel_dir)
        if exists is None:
            actual_str, status = "not inspected", "NOT INSPECTED"
        elif not exists:
            actual_str, status = "none", "MISSING"
        elif actual == expected:
            actual_str, status = f"{actual:,}", "Match"
        else:
            actual_str, status = f"{actual:,}", "MISMATCH"
        lines.append(f"| `{rel_dir}` | {expected:,} | {actual_str} | {status} |")
    lines.append("")
    missing_directories = dataset.get("missing_directories", [])
    if missing_directories:
        lines.append(f"Missing directories: {', '.join(f'`{d}`' for d in missing_directories)}")
        lines.append("")
    lines.append("---")
    lines.append("")

    # --- 5. Training split loading -------------------------------------
    lines.append("## 5. Training Split Loading")
    lines.append("")
    lines.append(
        f"- Status: {'PASS' if training.get('ok') else 'FAIL'} — {training.get('message', '')}"
    )
    loaded = training.get("loaded")
    positive = training.get("positive")
    negative = training.get("negative")
    lines.append(
        f"- Training reviews loaded: "
        f"{f'{loaded:,}' if loaded is not None else 'not loaded'} "
        f"(expected {expected_train_total:,})"
    )
    lines.append(
        f"- positive: {f'{positive:,}' if positive is not None else 'not available'} "
        f"(expected {expected_counts['train/pos']:,})"
    )
    lines.append(
        f"- negative: {f'{negative:,}' if negative is not None else 'not available'} "
        f"(expected {expected_counts['train/neg']:,})"
    )
    lines.append("- `load_training_split()` reads only `train/pos` and `train/neg`; it never reads `test/pos`, `test/neg`, or `train/unsup`.")
    lines.append("- Labels use semantic values (`positive` / `negative`); ratings are parsed defensively from the `id_rating.txt` filename convention and unparseable ratings become `None`.")
    lines.append("")
    lines.append("---")
    lines.append("")

    # --- 6. Test split structure inspection -----------------------------
    lines.append("## 6. Test Split Structure Inspection (structure only)")
    lines.append("")
    lines.append(f"- Status: {'PASS' if test_structure.get('passed') else 'FAIL'}")
    test_file_counts = test_structure.get("file_counts", {})
    for rel_dir in ("test/pos", "test/neg", "train/unsup"):
        count = test_file_counts.get(rel_dir)
        expected = expected_counts[rel_dir]
        if count is None:
            status = "MISSING" if rel_dir in test_structure.get("missing_directories", []) else "not inspected"
            count_str = "none" if status == "MISSING" else "not inspected"
        elif count == expected:
            count_str, status = f"{count:,}", "Match"
        else:
            count_str, status = f"{count:,}", "MISMATCH"
        lines.append(f"- `{rel_dir}`: {count_str} (expected {expected:,}) — {status}")
    test_missing = test_structure.get("missing_directories", [])
    if test_missing:
        lines.append(f"- Missing directories: {', '.join(f'`{d}`' for d in test_missing)}")
    lines.append(f"- Policy: {test_structure.get('test_split_policy', 'Test split inspected structurally only.')}")
    lines.append("")
    lines.append("---")
    lines.append("")

    # --- 7. Verification outcome ----------------------------------------
    lines.append("## 7. Verification Outcome (`verify_dataset`)")
    lines.append("")
    if verification.get("not_run"):
        lines.append(f"- Not run — {verification.get('reason', 'training split unavailable')}")
    else:
        lines.append(f"- Passed: {'True' if verification.get('passed') else 'False'}")
        train_counts = verification.get("train_counts", {})
        test_counts = verification.get("test_counts", {})
        lines.append(
            f"- Training counts (from loaded data): train/pos {train_counts.get('train/pos', 'n/a'):,}"
            f", train/neg {train_counts.get('train/neg', 'n/a'):,}"
            if train_counts
            else "- Training counts: not available"
        )
        if test_counts:
            parts = ", ".join(f"{k} {v:,}" for k, v in test_counts.items())
            lines.append(f"- Test counts (from structure inspection): {parts}")
        else:
            lines.append("- Test counts: not available")
        all_mismatches = verification.get("all_mismatches", {})
        if all_mismatches:
            lines.append("- Mismatches:")
            for rel_dir, mm in all_mismatches.items():
                lines.append(
                    f"  - `{rel_dir}`: expected {mm['expected']:,}, actual {mm['actual']:,}"
                )
        else:
            lines.append("- Mismatches: none")
    lines.append("")
    lines.append("---")
    lines.append("")

    # --- 8. Limitations --------------------------------------------------
    lines.append("## 8. Limitations and Caveats")
    lines.append("")
    lines.append("| Limitation | Description |")
    lines.append("|------------|-------------|")
    lines.append("| **Provenance** | SHA-256 matches the Hugging Face mirror reference, not a direct Stanford download. |")
    lines.append("| **Rating parsing** | Ratings parsed from filename convention `id_rating.txt` (assumption A-5). Unparseable ratings become `None`. |")
    lines.append("| **Encoding** | Files read as UTF-8 with `errors=\"replace\"` — corrupted bytes replaced with replacement character. |")
    lines.append("| **Test split** | Test review contents remain completely unread until Phase 5 (guarded evaluation). |")
    lines.append("| **Unlabeled data** | `train/unsup` (50,000 reviews) verified by count only; excluded from v1 per decision D-07. |")
    lines.append("| **No EDA performed** | This report contains only structural verification — no exploratory data analysis. |")
    lines.append("| **No model training** | Phase 1 completes at data verification. Model development begins in Phase 4. |")
    lines.append("")
    lines.append("---")
    lines.append("")

    # --- 9. Verification commands ----------------------------------------
    lines.append("## 9. Verification Commands")
    lines.append("")
    lines.append("The following commands produce this verification:")
    lines.append("")
    lines.append("```bash")
    lines.append("# Full download, extraction, and verification (idempotent)")
    lines.append("python scripts/download_data.py")
    lines.append("")
    lines.append("# Verify existing archive and dataset only")
    lines.append("python scripts/download_data.py --verify-only")
    lines.append("```")
    lines.append("")
    lines.append("---")
    lines.append("")

    # --- 10. Conclusion ----------------------------------------------------
    lines.append("## 10. Conclusion")
    lines.append("")
        # Debug: show overall status
    overall = bool(results.get("overall_passed", False))
    if overall:
        lines.append("**Phase 1 Data Verification: PASSED**")
        lines.append("All verification checks passed. Ready for Phase 2: Data Cleaning and Preprocessing.")
    else:
        lines.append("**Phase 1 Data Verification: FAILED**")
        lines.append("One or more verification checks failed:")
        for reason in results.get("failure_reasons", []):
            lines.append(f"- {reason}")
        lines.append("")
        lines.append("The failure must be investigated and corrected before Phase 2 begins.")
    lines.append("")

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def _initial_results(mode: str) -> dict:
    """Build the initial verification results dictionary for a run mode."""
    return {
        "mode": mode,
        "generated": date.today().isoformat(),
        "archive": {
            "path": str(ARCHIVE_PATH),
            "exists": ARCHIVE_PATH.exists(),
            "size_bytes": None,
            "expected_size_bytes": EXPECTED_ARCHIVE_SIZE_BYTES,
            "sha256": None,
            "expected_sha256": EXPECTED_ARCHIVE_SHA256,
            "valid": False,
            "message": "",
        },
        "dataset": {
            "path": str(DATASET_DIR),
            "exists": DATASET_DIR.exists(),
            "required_directories": {},
            "file_counts": {},
            "missing_directories": [],
            "count_mismatches": {},
            "passed": False,
        },
        "training_load": {
            "ok": False,
            "message": "",
            "loaded": None,
            "positive": None,
            "negative": None,
        },
        "test_structure": {},
        "verification": {"passed": False},
        "overall_passed": False,
        "failure_reasons": [],
    }


def _collect_verification_results(mode: str) -> tuple[dict, int]:
    """Run the approved verification workflow and collect its results.

    Approved workflow (technical architecture, data flow step 1):
    - Archive size and incremental SHA-256 verification.
    - Training counts from the loaded training split
      (``load_training_split()`` — train/pos and train/neg only).
    - Test counts from the structure-only inspection
      (``inspect_test_split_structure()`` — no test review text read,
      no test ratings parsed).
    - Both result sets compared by ``verify_dataset()``.

    Missing or broken inputs are recorded accurately (never as success)
    so that the generated report always reflects the actual state.

    Returns:
        Tuple of (results dictionary, exit code).
    """
    results = _initial_results(mode)
    failure_reasons = results["failure_reasons"]

    # --- Archive verification ---
    print(f"\nArchive: {ARCHIVE_PATH}")
    if ARCHIVE_PATH.exists():
        valid, msg = verify_archive(ARCHIVE_PATH)
        results["archive"].update({
            "size_bytes": ARCHIVE_PATH.stat().st_size,
            "sha256": calculate_sha256(ARCHIVE_PATH),
            "valid": valid,
            "message": msg,
        })
        print(f"  Size: {results['archive']['size_bytes']} bytes")
        print(f"  SHA-256: {results['archive']['sha256']}")
        print(f"  Status: {'PASS' if valid else 'FAIL'} - {msg}")
        if not valid:
            failure_reasons.append(f"Archive verification failed: {msg}")
    else:
        results["archive"]["message"] = f"Archive not found: {ARCHIVE_PATH}"
        print("  Status: FAIL - Archive not found")
        failure_reasons.append(results["archive"]["message"])

    # --- Dataset structure inspection (all five directories) ---
    inspection = inspect_dataset(DATASET_DIR, EXPECTED_FILE_COUNTS)
    results["dataset"].update({
        "exists": DATASET_DIR.exists(),
        "required_directories": inspection["required_directories"],
        "file_counts": inspection["file_counts"],
        "missing_directories": inspection["missing_directories"],
        "count_mismatches": inspection["count_mismatches"],
        "passed": inspection["passed"],
    })
    if not inspection["passed"]:
        failure_reasons.append(
            "Dataset structure inspection failed (missing directories or count mismatches)"
        )

    # --- Training split loading (approved workflow) ---
    print(f"\nLoading training split: {DATASET_DIR}")
    train_df = None
    try:
        train_df = load_training_split(DATASET_DIR)
    except Exception as e:
        results["training_load"]["message"] = f"Failed to load training split: {e}"
        print(f"  FAIL - {results['training_load']['message']}")
        failure_reasons.append(results["training_load"]["message"])
    else:
        pos_count = int((train_df["label"] == "positive").sum())
        neg_count = int((train_df["label"] == "negative").sum())
        results["training_load"].update({
            "ok": True,
            "message": "Training split loaded",
            "loaded": len(train_df),
            "positive": pos_count,
            "negative": neg_count,
        })
        print(f"  Training reviews loaded: {len(train_df)}")
        print(f"  positive: {pos_count}, negative: {neg_count}")

    # --- Test split structure inspection (approved workflow) ---
    print(f"\nInspecting test split structure: {DATASET_DIR}")
    test_structure = inspect_test_split_structure(DATASET_DIR)
    results["test_structure"] = test_structure
    print(f"  Test structure passed: {test_structure['passed']}")
    unsup_count = test_structure["file_counts"].get("train/unsup", 0)
    print(f"  train/unsup count: {unsup_count}")
    if not test_structure["passed"]:
        failure_reasons.append("Test split structure inspection failed")
        if test_structure["missing_directories"]:
            print(f"    Missing directories: {test_structure['missing_directories']}")

    # --- Combined verification ---
    print("\nVerifying dataset counts...")
    if train_df is not None:
        verification = verify_dataset(train_df, test_structure)
        results["verification"] = verification
        print(f"  Verification passed: {verification['passed']}")
        if not verification["passed"]:
            failure_reasons.append("verify_dataset reported count mismatches")
            for k, v in verification["all_mismatches"].items():
                print(f"    {k}: expected {v['expected']}, actual {v['actual']}")
    else:
        results["verification"] = {
            "passed": False,
            "not_run": True,
            "reason": "Training split could not be loaded",
        }
        print("  Verification not run: training split unavailable")

    # --- File counts summary ---
    print("\nFile counts:")
    for rel_dir, count in inspection["file_counts"].items():
        expected = EXPECTED_FILE_COUNTS.get(rel_dir, "?")
        status = "OK" if count == expected else "MISMATCH"
        print(f"  {rel_dir}: {count} (expected {expected}) [{status}]")
    print(f"\nPolicy: {test_structure['test_split_policy']}")

    # --- Overall status ---
    overall = (
        results["archive"]["valid"]
        and inspection["passed"]
        and results["training_load"]["ok"]
        and test_structure["passed"]
        and results["verification"]["passed"]
    )
    results["overall_passed"] = overall

    return results, (0 if overall else 1)


def run_verification_only(report_path: Path | None = None) -> int:
    """Run verification-only mode against existing archive and dataset.

    Uses the approved verification workflow and writes the verification
    report to ``report_path`` (defaults to the project's
    ``reports/data_verification.md``). Synthetic tests pass their own
    temporary path. A failed verification writes an accurate FAILED
    report, so a stale successful report cannot survive a failure.

    Returns:
        Exit code (0 = success, 1 = failure).
    """
    if report_path is None:
        report_path = DEFAULT_REPORT_PATH

    print("=" * 60)
    print("ReviewSense Dataset Verification")
    print("=" * 60)

    results, exit_code = _collect_verification_results("verify-only")

    report = generate_verification_report(results, report_path)
    print(f"\nReport written to: {report}")
    if exit_code == 0:
        print("\nAll verifications passed.")
    else:
        print("\nVerification FAILED. See the report for details.")
    return exit_code


def run_download_and_extract(report_path: Path | None = None) -> int:
    """Run the full download, verify, and extract workflow, then the
    approved verification workflow.

    Both this mode and ``--verify-only`` finish with the same approved
    verification workflow and write the verification report from the
    collected results. If the download or extraction fails, the
    verification workflow still runs against the actual on-disk state
    and the report records the failure, so a stale successful report
    can never be left behind.

    Returns:
        Exit code (0 = success, 1 = failure).
    """
    if report_path is None:
        report_path = DEFAULT_REPORT_PATH

    print("=" * 60)
    print("ReviewSense Dataset Download and Verification")
    print("=" * 60)

    pipeline_ok = True
    failure_reason = None

    # Step 1: Check if verified archive already exists
    print(f"\n[1/4] Checking archive: {ARCHIVE_PATH}")
    if ARCHIVE_PATH.exists():
        valid, msg = verify_archive(ARCHIVE_PATH)
        if valid:
            print(f"  Verified archive exists. Reusing. ({msg})")
        else:
            print(f"  Existing archive invalid: {msg}. Re-downloading...")
            # Preserve the invalid archive by renaming it
            try:
                backup_path = preserve_invalid_archive(ARCHIVE_PATH)
                print(f"  Invalid archive preserved as {backup_path}")
            except FileExistsError as e:
                print(f"  FAIL: {e}")
                pipeline_ok = False
                backup_path = None
                failure_reason = f"Backup collision: {e}"
            if backup_path is not None:
                success, msg = download_archive(ARCHIVE_PATH, STANFORD_ARCHIVE_URL)
                if not success:
                    print(f"  FAIL: {msg}")
                    pipeline_ok = False
                else:
                    print(f"  {msg}")
    else:
        print("  Archive not found. Downloading...")
        success, msg = download_archive(ARCHIVE_PATH, STANFORD_ARCHIVE_URL)
        if not success:
            print(f"  FAIL: {msg}")
            pipeline_ok = False
        else:
            print(f"  {msg}")

    # Steps 2-3: Ensure an extracted dataset
    if pipeline_ok:
        print(f"\n[2/4] Checking existing dataset: {DATASET_DIR}")
        valid, inspection = verify_existing_dataset(DATASET_DIR)
        if valid:
            print("  Valid dataset exists. Skipping extraction.")
        else:
            print("  No valid dataset found. Proceeding to extraction.")
            # Step 3: Extract archive
            print(f"\n[3/4] Extracting archive to {DATASET_DIR}...")
            success, msg = safe_extract(ARCHIVE_PATH, RAW_DATA_DIR)
            if not success:
                print(f"  FAIL: {msg}")
                pipeline_ok = False
            else:
                print(f"  {msg}")

    # Step 4: Approved verification workflow (always runs, so failures
    # are reported accurately and no stale successful report survives)
    print("\n[4/4] Running the approved verification workflow...")
    results, verify_exit_code = _collect_verification_results("download-and-extract")
    if not pipeline_ok:
        reasons = []
        if failure_reason:
            reasons.append(failure_reason)
        reasons.append("Download/extraction pipeline failed (see the step output above)")
        results["failure_reasons"][0:0] = reasons

    report = generate_verification_report(results, report_path)
    print(f"\nReport written to: {report}")

    exit_code = 0 if (pipeline_ok and verify_exit_code == 0) else 1
    if exit_code == 0:
        print("\n" + "=" * 60)
        print("Dataset download, extraction, and verification complete.")
        print("=" * 60)
    else:
        print("\nVerification FAILED. See the report for details.")
    return exit_code


def main():
    parser = argparse.ArgumentParser(
        description="ReviewSense dataset download and verification",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
Archive source: {STANFORD_ARCHIVE_URL}
Expected SHA-256: {EXPECTED_ARCHIVE_SHA256}
Expected size: {EXPECTED_ARCHIVE_SIZE_BYTES} bytes

{ARCHIVE_VERIFICATION_NOTE}

Examples:
  python scripts/download_data.py              # Download, verify, extract
  python scripts/download_data.py --verify-only  # Verify existing only
        """,
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify existing archive and dataset; do not download or extract",
    )

    args = parser.parse_args()

    if args.verify_only:
        return run_verification_only()
    else:
        return run_download_and_extract()


if __name__ == "__main__":
    sys.exit(main())
