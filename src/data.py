
"""Dataset inspection, training-data loading, and verification utilities.

Important evaluation safeguards:
- Official test reviews are never loaded by this module.
- Test directories are inspected using filenames and file counts only.
- The training loader reads only train/pos and train/neg.
- Rating is parsed defensively from the filename convention id_rating.txt.
"""

from pathlib import Path
from typing import Mapping
import pandas as pd

from src.config import (
    CLASS_LABELS,
    EXPECTED_FILE_COUNTS,
    NEGATIVE_LABEL,
    POSITIVE_LABEL,
    PROJECT_ROOT,
    REVIEW_FILE_EXTENSION,
    TRAIN_NEG_DIRNAME,
    TRAIN_POS_DIRNAME,
    TEST_NEG_DIRNAME,
    TEST_POS_DIRNAME,
    UNSUP_DIRNAME,
)


def count_review_files(directory: Path) -> int:
    """Count direct .txt files in a directory without opening them.

    Args:
        directory: Directory containing review text files.

    Returns:
        Number of direct .txt files.

    Raises:
        FileNotFoundError: If the directory does not exist.
        NotADirectoryError: If the supplied path is not a directory.
    """
    directory = Path(directory)

    if not directory.exists():
        raise FileNotFoundError(
            f"Dataset directory does not exist: {directory}"
        )

    if not directory.is_dir():
        raise NotADirectoryError(
            f"Expected a directory but found a file: {directory}"
        )

    return sum(
        1
        for file_path in directory.iterdir()
        if file_path.is_file()
        and file_path.suffix.lower() == REVIEW_FILE_EXTENSION
    )


def _parse_rating_from_filename(filename: str) -> int | None:
    """Parse rating from filename convention id_rating.txt.

    Args:
        filename: The review filename (e.g., '123_8.txt').

    Returns:
        Rating as integer (1-10) or None if unparseable.
    """
    # Expected format: {id}_{rating}.txt
    stem = filename[:-4] if filename.endswith(REVIEW_FILE_EXTENSION) else filename
    parts = stem.rsplit("_", 1)
    if len(parts) != 2:
        return None
    try:
        rating = int(parts[1])
        if 1 <= rating <= 10:
            return rating
    except ValueError:
        pass
    return None


def load_training_split(dataset_dir: Path) -> pd.DataFrame:
    """Load labeled training reviews only.

    Reads:
        train/neg/*.txt
        train/pos/*.txt

    Never reads:
        test/neg/*.txt
        test/pos/*.txt
        train/unsup/*.txt

    No cleaning, normalization, or preprocessing is performed here.

    Args:
        dataset_dir: Root directory of the extracted aclImdb dataset.

    Returns:
        DataFrame with columns: split, subset, label, rating, file, review

    Raises:
        FileNotFoundError: If a required training directory is missing.
        ValueError: If either labeled training directory has no reviews.
    """
    dataset_dir = Path(dataset_dir)

    training_directories = (
        (TRAIN_NEG_DIRNAME, NEGATIVE_LABEL, dataset_dir / "train" / TRAIN_NEG_DIRNAME),
        (TRAIN_POS_DIRNAME, POSITIVE_LABEL, dataset_dir / "train" / TRAIN_POS_DIRNAME),
    )

    rows = []

    for subset_name, label, directory in training_directories:
        if not directory.is_dir():
            raise FileNotFoundError(
                f"Required training directory is missing: {directory}"
            )

        review_files = sorted(
            (
                path
                for path in directory.iterdir()
                if path.is_file()
                and path.suffix.lower() == REVIEW_FILE_EXTENSION
            ),
            key=lambda path: path.name.casefold(),
        )

        if not review_files:
            raise ValueError(
                f"No .txt training reviews found in: {directory}"
            )

        for review_path in review_files:
            review_text = review_path.read_text(
                encoding="utf-8",
                errors="replace",
            )
            rating = _parse_rating_from_filename(review_path.name)

            rows.append({
                "split": "train",
                "subset": subset_name,
                "label": label,
                "rating": rating,
                "file": str(review_path.relative_to(dataset_dir)),
                "review": review_text,
            })

    df = pd.DataFrame(rows, columns=["split", "subset", "label", "rating", "file", "review"])
    return df


def inspect_test_split_structure(
    dataset_dir: Path,
    expected_counts: Mapping[str, int] | None = None,
) -> dict:
    """Inspect the official test split structurally only.

    Verifies directory structure and file counts (including per-class counts).
    Never opens or reads a test review file.
    Never parses ratings from test filenames.

    Args:
        dataset_dir: Root directory of the extracted aclImdb dataset.
        expected_counts: Expected file counts for test/pos, test/neg, train/unsup.
            Defaults to project constants from config.

    Returns:
        Dictionary with directory checks, file counts, and pass/fail result.
    """
    dataset_dir = Path(dataset_dir)

    test_directories = {
        "test/pos": dataset_dir / "test" / TEST_POS_DIRNAME,
        "test/neg": dataset_dir / "test" / TEST_NEG_DIRNAME,
    }

    # Also check train/unsup as part of structure verification
    unsup_dir = dataset_dir / "train" / UNSUP_DIRNAME
    test_directories["train/unsup"] = unsup_dir

    required_directories = {}
    file_counts = {}
    missing_directories = []
    count_mismatches = {}

    # Expected counts for test and unsup
    if expected_counts is None:
        expected_counts = {
            "test/pos": EXPECTED_FILE_COUNTS["test/pos"],
            "test/neg": EXPECTED_FILE_COUNTS["test/neg"],
            "train/unsup": EXPECTED_FILE_COUNTS["train/unsup"],
        }

    for relative_directory, directory in test_directories.items():
        exists = directory.is_dir()
        required_directories[relative_directory] = exists

        if not exists:
            missing_directories.append(relative_directory)
            actual_count = None
        else:
            # This counts filenames only. It never opens review contents.
            actual_count = count_review_files(directory)

        file_counts[relative_directory] = actual_count

        expected_count = expected_counts[relative_directory]
        if actual_count != expected_count:
            count_mismatches[relative_directory] = {
                "expected": expected_count,
                "actual": actual_count,
            }

    passed = (
        len(missing_directories) == 0
        and len(count_mismatches) == 0
    )

    return {
        "dataset_dir": str(dataset_dir),
        "required_directories": required_directories,
        "file_counts": file_counts,
        "missing_directories": missing_directories,
        "count_mismatches": count_mismatches,
        "passed": passed,
        "test_split_policy": (
            "Test split inspected by directory and filename counts only; "
            "test review contents were not opened and test ratings were not parsed."
        ),
    }


def verify_dataset(
    train_df: pd.DataFrame,
    test_structure: dict,
    expected_file_counts: Mapping[str, int] | None = None,
) -> dict:
    """Verify dataset counts against expected statistics.

    Args:
        train_df: DataFrame returned by load_training_split().
        test_structure: Dict returned by inspect_test_split_structure().
        expected_file_counts: Expected counts. Defaults to project constants.

    Returns:
        Verification result dictionary with overall pass/fail and details.
    """
    if expected_file_counts is None:
        expected_file_counts = EXPECTED_FILE_COUNTS

    # Verify training counts from loaded DataFrame
    train_pos_count = len(train_df[train_df["label"] == POSITIVE_LABEL])
    train_neg_count = len(train_df[train_df["label"] == NEGATIVE_LABEL])

    train_mismatches = {}
    if train_pos_count != expected_file_counts["train/pos"]:
        train_mismatches["train/pos"] = {
            "expected": expected_file_counts["train/pos"],
            "actual": train_pos_count,
        }
    if train_neg_count != expected_file_counts["train/neg"]:
        train_mismatches["train/neg"] = {
            "expected": expected_file_counts["train/neg"],
            "actual": train_neg_count,
        }

    # Verify test counts from structure inspection (re-verify against expected_file_counts)
    test_file_counts = test_structure.get("file_counts", {})
    test_mismatches = {}
    for key in ["test/pos", "test/neg", "train/unsup"]:
        expected = expected_file_counts.get(key)
        actual = test_file_counts.get(key)
        if expected is not None and actual != expected:
            test_mismatches[key] = {
                "expected": expected,
                "actual": actual,
            }

    all_mismatches = {**train_mismatches, **test_mismatches}
    passed = len(all_mismatches) == 0

    return {
        "train_counts": {
            "train/pos": train_pos_count,
            "train/neg": train_neg_count,
        },
        "test_counts": test_file_counts,
        "train_mismatches": train_mismatches,
        "test_mismatches": test_mismatches,
        "all_mismatches": all_mismatches,
        "passed": passed,
    }


def to_processed_cache(train_df: pd.DataFrame, cache_path: Path | None = None) -> Path:
    """Write the unified raw training split to a compressed CSV cache.

    Args:
        train_df: DataFrame from load_training_split().
        cache_path: Destination path. Defaults to data/processed/train.csv.gz.

    Returns:
        Path to the written cache file.
    """
    if cache_path is None:
        cache_path = PROJECT_ROOT / "data" / "processed" / "train.csv.gz"

    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    # Cache only the raw review text and label (no rating, file, subset, split)
    cache_df = train_df[["review", "label"]].copy()
    cache_df.to_csv(cache_path, index=False, compression="gzip", encoding="utf-8")

    return cache_path


def from_processed_cache(cache_path: Path | None = None) -> pd.DataFrame:
    """Read the unified raw training split from the compressed CSV cache.

    Args:
        cache_path: Source path. Defaults to data/processed/train.csv.gz.

    Returns:
        DataFrame with columns: review, label
    """
    if cache_path is None:
        cache_path = PROJECT_ROOT / "data" / "processed" / "train.csv.gz"

    cache_path = Path(cache_path)
    if not cache_path.exists():
        raise FileNotFoundError(f"Processed cache not found: {cache_path}")

    df = pd.read_csv(cache_path, compression="gzip", encoding="utf-8")
    return df


def inspect_dataset(
    dataset_dir: Path,
    expected_file_counts: Mapping[str, int] | None = None,
) -> dict:
    """Inspect dataset directories and count review filenames.

    This function does not open, read, or print any review contents.
    It only checks directory existence and counts .txt filenames.

    Args:
        dataset_dir: Root directory of the extracted aclImdb dataset.
        expected_file_counts: Expected counts keyed by paths such as
            'train/pos' and 'test/neg'. Defaults to project constants.

    Returns:
        A dictionary containing directory checks, file counts,
        mismatches, and an overall pass/fail result.
    """
    dataset_dir = Path(dataset_dir)

    if expected_file_counts is None:
        expected_file_counts = EXPECTED_FILE_COUNTS

    required_directories = {}
    file_counts = {}
    missing_directories = []
    count_mismatches = {}

    for relative_directory, expected_count in expected_file_counts.items():
        # Convert paths such as "train/pos" into the current OS format.
        directory_parts = relative_directory.split("/")
        directory = dataset_dir.joinpath(*directory_parts)

        exists = directory.is_dir()
        required_directories[relative_directory] = exists

        if not exists:
            missing_directories.append(relative_directory)
            actual_count = None
        else:
            # This counts filenames only. It never opens review contents.
            actual_count = count_review_files(directory)

        file_counts[relative_directory] = actual_count

        if actual_count != expected_count:
            count_mismatches[relative_directory] = {
                "expected": expected_count,
                "actual": actual_count,
            }

    passed = (
        len(missing_directories) == 0
        and len(count_mismatches) == 0
    )

    return {
        "dataset_dir": str(dataset_dir),
        "required_directories": required_directories,
        "file_counts": file_counts,
        "missing_directories": missing_directories,
        "count_mismatches": count_mismatches,
        "passed": passed,
        "test_split_policy": (
            "Test split inspected by directory and filename counts only; "
            "test review contents were not opened."
        ),
    }
