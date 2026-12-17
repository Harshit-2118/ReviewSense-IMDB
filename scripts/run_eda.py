#!/usr/bin/env python3
r"""Headless EDA CLI entry point for ReviewSense Phase 3.

Generates the complete set of EDA figures, a Markdown findings report,
and a machine-readable JSON summary by delegating all analysis work to
the existing ``src.eda.run_eda_analysis()`` orchestrator (T5).

The CLI is a thin entry point: it loads the training cache (rebuilding
it from the raw training split if missing), computes the cache SHA-256,
obtains optional rating metadata, and calls the orchestrator. It does
not duplicate any analysis, tokenisation, plotting, duplicate detection,
report-generation, or JSON-generation logic.

Run from the project root:

    .\.venv\Scripts\python.exe scripts\run_eda.py

Normal execution requires no mandatory command-line arguments.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Sequence

# Ensure src is importable when run as a script from the project root
# (same convention as scripts/download_data.py).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src.config import (  # noqa: E402
    DATASET_DIR,
    FIGURES_DIR,
    PROJECT_ROOT,
    REPORTS_DIR,
)
from src.data import (  # noqa: E402
    from_processed_cache,
    load_training_split,
    to_processed_cache,
)

# ----------------------------------------------------------------------
# Headless Matplotlib backend.
#
# matplotlib.use("Agg") and the import of src.eda (which imports
# matplotlib.pyplot) are deliberately NOT performed at module import
# time. Importing scripts.run_eda into an unrelated application context
# must not change that context's global Matplotlib backend. Instead, the
# backend is configured and src.eda is lazily imported inside _init_runtime(),
# called by main() before any EDA work begins. run_eda_analysis is exposed
# as a module-level attribute (initially None) so that tests can
# monkeypatch it before calling main().
# ----------------------------------------------------------------------
import matplotlib  # noqa: E402

run_eda_analysis = None


def _init_runtime() -> None:
    """Configure the Agg backend and lazily import src.eda.

    Called by main() before any EDA work. Sets run_eda_analysis only if it
    has not already been set (preserving test monkeypatches).
    """
    global run_eda_analysis
    matplotlib.use("Agg")
    if run_eda_analysis is None:
        from src.eda import run_eda_analysis as _rea  # noqa: E402

        run_eda_analysis = _rea

DEFAULT_CACHE_PATH = PROJECT_ROOT / "data" / "processed" / "train.csv.gz"
DEFAULT_REPORT_PATH = REPORTS_DIR / "eda_findings.md"
DEFAULT_SUMMARY_PATH = REPORTS_DIR / "eda_summary.json"

CHUNK_SIZE = 65_536


def calculate_sha256(filepath: Path, chunk_size: int = CHUNK_SIZE) -> str:
    """Calculate SHA-256 hash incrementally without loading the whole file.

    Reads the file in bounded chunks so that large compressed caches do
    not need to be fully resident in memory.
    """
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser.

    No arguments are mandatory: the normal run uses project configuration
    defaults for all paths.
    """
    parser = argparse.ArgumentParser(
        prog="scripts/run_eda.py",
        description=(
            "Headless Phase 3 EDA entry point: loads the training cache, "
            "runs the full EDA analysis via src.eda.run_eda_analysis(), and "
            "writes figures, a Markdown findings report, and a JSON summary."
        ),
    )
    parser.add_argument(
        "--figures-dir",
        default=None,
        help=(
            "Directory for saved PNG figures "
            "(default: reports/figures)"
        ),
    )
    parser.add_argument(
        "--report-path",
        default=None,
        help=(
            "Path for the findings Markdown report "
            "(default: reports/eda_findings.md)"
        ),
    )
    parser.add_argument(
        "--summary-path",
        default=None,
        help=(
            "Path for the JSON summary "
            "(default: reports/eda_summary.json)"
        ),
    )
    return parser


def load_training_dataframe() -> tuple[pd.DataFrame, str | None]:
    """Load the training DataFrame from the processed cache.

    If the cache is genuinely missing, rebuild it from the raw training
    split using ``load_training_split()`` and ``to_processed_cache()``.
    A corrupt cache (file exists but cannot be read) is NOT treated as
    missing — it propagates as an error.

    Returns:
        ``(df, cache_sha256)`` where ``df`` is the training DataFrame
        (columns ``review``, ``label``) and ``cache_sha256`` is the
        incremental SHA-256 of the cache file.

    Raises:
        FileNotFoundError: If the cache is missing and the raw training
            dataset is also unavailable.
        OSError / ValueError: On cache corruption, permission errors,
            or other unexpected loader failures.
    """
    cache_path = DEFAULT_CACHE_PATH
    try:
        df = from_processed_cache(cache_path)
    except FileNotFoundError:
        print(
            f"Notice: processed training cache not found at {cache_path}. "
            "Rebuilding from raw training split...",
            file=sys.stderr,
        )
        try:
            train_df = load_training_split(DATASET_DIR)
        except FileNotFoundError as exc:
            print(
                f"Error: cannot rebuild cache — raw training dataset not "
                f"found: {exc}",
                file=sys.stderr,
            )
            raise
        try:
            to_processed_cache(train_df, cache_path)
        except OSError as exc:
            print(
                f"Error: failed to write processed cache: {exc}",
                file=sys.stderr,
            )
            raise
        df = from_processed_cache(cache_path)

    cache_sha256 = calculate_sha256(cache_path)
    return df, cache_sha256


def load_rating_metadata() -> pd.DataFrame | None:
    """Load optional rating metadata from the raw training split.

    The processed cache contains only ``review`` and ``label`` columns
    (see ``to_processed_cache``), so rating metadata must come from the
    full training loader. Returns ``None`` if the raw dataset is
    unavailable; the orchestrator then omits fig_11 and records the
    not-supplied status explicitly.
    """
    try:
        return load_training_split(DATASET_DIR)
    except FileNotFoundError:
        print(
            "Notice: raw training dataset not found; rating analysis "
            "will be unavailable.",
            file=sys.stderr,
        )
        return None


def print_summary(
    result: dict, cache_sha256: str | None, figures_dir: Path | str
) -> None:
    """Print a compact execution summary from the orchestrator result.

    ``figures_dir`` is the figures directory actually used for this run
    (the ``--figures-dir`` override or the configuration default), NOT
    the configuration constant, so the summary always reports the true
    output location.
    """
    summary = result["summary"]
    audit = summary["duplicate_audit"]
    timings = summary["timings"]
    balance_check = summary.get("class_balance_check", {})

    print()
    print("=" * 60)
    print("ReviewSense Phase 3 EDA — Execution Summary")
    print("=" * 60)
    print()
    print("Dataset")
    print("-------")
    print(f"  Total training reviews: {summary['dataset_row_count']:,}")
    print(f"  Positive reviews:       {summary['positive_count']:,}")
    print(f"  Negative reviews:       {summary['negative_count']:,}")
    if balance_check:
        validation_status = (
            "PASSED" if balance_check.get("matches_expected_counts")
            else "FAILED"
        )
        print(
            f"  Expected-count validation: {validation_status} "
            f"(expected {balance_check.get('expected_positive_count', 0):,} "
            f"positive / "
            f"{balance_check.get('expected_negative_count', 0):,} negative)"
        )
    print(f"  Cache SHA-256:          {cache_sha256 or 'not available'}")
    print()
    print("Duplicate Audit")
    print("---------------")
    print(f"  Exact duplicate groups:    {audit['exact_duplicate_group_count']}")
    print(f"  Exact duplicated rows:     {audit['exact_duplicated_row_count']}")
    print(f"  Cross-label exact groups:  {audit['cross_label_exact_group_count']}")
    print(f"  Near-duplicate clusters:   {audit['near_cluster_count']}")
    print(f"  Near cluster members:      {audit['near_cluster_member_row_count']}")
    print(f"  Cross-label near clusters: {audit['cross_label_near_cluster_count']}")
    print(f"  LSH candidate pairs:       {audit['lsh_candidate_pair_count']:,}")
    print(f"  Jaccard-verified pairs:    {audit['jaccard_verified_pair_count']:,}")
    print(f"  Short-doc exclusions:      {audit['short_document_exclusion_count']}")
    print()
    print("Performance")
    print("-----------")
    print(f"  Duplicate-audit runtime: {timings['duplicate_audit']:.4f} s")
    for stage, seconds in timings.items():
        if stage != "duplicate_audit":
            print(f"  {stage}: {seconds:.4f} s")
    print(f"  Overall EDA time:        {summary['total_elapsed_seconds']:.4f} s")
    print()
    print("Rating Analysis")
    print("---------------")
    if summary["rating"]["available"]:
        print("  Rating metadata: available (fig_11 generated)")
    else:
        print("  Rating metadata: not supplied (fig_11 omitted)")
    print()
    print("Generated Outputs")
    print("-----------------")
    print(f"  Figures directory: {figures_dir}")
    print(f"  Findings report:   {result['report_path']}")
    print(f"  JSON summary:      {result['summary_path']}")
    print()
    print("EDA complete.")


def main(argv: Sequence[str] | None = None) -> int:
    """Run the headless EDA CLI.

    Args:
        argv: Command-line arguments (defaults to ``sys.argv[1:]``).

    Returns:
        0 on successful completion, non-zero on failure.
    """
    # Parse arguments first: --help and invalid arguments exit here
    # without importing the heavy EDA stack.
    parser = build_parser()
    args = parser.parse_args(argv)

    # Configure the Agg backend and lazily import src.eda before any EDA
    # work (still before run_eda_analysis is resolved and called).
    _init_runtime()

    # Resolve output paths with configuration defaults.
    figures_dir = Path(args.figures_dir) if args.figures_dir else FIGURES_DIR
    report_path = (
        Path(args.report_path) if args.report_path else DEFAULT_REPORT_PATH
    )
    summary_path = (
        Path(args.summary_path) if args.summary_path else DEFAULT_SUMMARY_PATH
    )

    # Load training data (cache or rebuild).
    try:
        df, cache_sha256 = load_training_dataframe()
    except FileNotFoundError:
        return 1
    except Exception as exc:  # cache corruption, permission errors, unexpected loader errors
        print(f"Error: failed to load training data: {exc}", file=sys.stderr)
        return 1

    # Load optional rating metadata. A genuinely missing raw dataset is
    # handled inside load_rating_metadata() (returns None with a notice).
    # Any OTHER loader failure is a genuine error: it must NOT be
    # silently converted into "rating unavailable" — report it and
    # fail with a non-zero exit status.
    try:
        rating_df = load_rating_metadata()
    except Exception as exc:
        print(
            f"Error: failed to load rating metadata from the raw "
            f"training split: {exc}",
            file=sys.stderr,
        )
        return 1

    # Run the EDA orchestrator (delegates all analysis to T5).
    try:
        result = run_eda_analysis(
            df,
            figures_dir=figures_dir,
            report_path=report_path,
            summary_path=summary_path,
            rating_df=rating_df,
            cache_sha256=cache_sha256,
        )
    except Exception as exc:  # orchestrator failure → non-zero exit
        print(f"Error: EDA analysis failed: {exc}", file=sys.stderr)
        return 1

    # Print console summary (reports the figures directory actually used).
    print_summary(result, cache_sha256, figures_dir)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
