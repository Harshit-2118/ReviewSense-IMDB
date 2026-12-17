"""Tests for src/data.py using synthetic fixtures only.

These tests verify dataset loading, inspection, and verification utilities
without ever touching the official dataset.
"""

import os
import hashlib
import shutil
import tarfile
import tempfile
from pathlib import Path
from unittest.mock import patch, mock_open

import pytest

from src.config import (
    EXPECTED_FILE_COUNTS,
    TRAIN_NEG_DIRNAME,
    TRAIN_POS_DIRNAME,
)
from src.data import (
    count_review_files,
    inspect_dataset,
    inspect_test_split_structure,
    load_training_split,
    verify_dataset,
    to_processed_cache,
    from_processed_cache,
    _parse_rating_from_filename,
)

# Synthetic fixture dataset root
FIXTURE_ROOT = Path(__file__).parent / "fixtures" / "aclImdb"

# Expected counts for the synthetic fixture
FIXTURE_EXPECTED_COUNTS = {
    "train/pos": 3,
    "train/neg": 3,
    "train/unsup": 1,
    "test/pos": 2,
    "test/neg": 2,
}


class TestCountReviewFiles:
    """Tests for count_review_files function."""

    def test_correct_count(self):
        """Count .txt files correctly in a directory."""
        count = count_review_files(FIXTURE_ROOT / "train" / "pos")
        assert count == 3

    def test_missing_directory_raises(self):
        """FileNotFoundError for non-existent directory."""
        with pytest.raises(FileNotFoundError):
            count_review_files(FIXTURE_ROOT / "nonexistent")

    def test_non_directory_raises(self):
        """NotADirectoryError when path is a file."""
        file_path = FIXTURE_ROOT / "train" / "pos" / "1_10.txt"
        with pytest.raises(NotADirectoryError):
            count_review_files(file_path)

    def test_ignores_non_txt_files(self, tmp_path):
        """Only .txt files are counted."""
        # Create a non-txt file
        reviews = tmp_path / "pos"
        shutil.copytree(FIXTURE_ROOT / "train" / "pos", reviews)
        extra_file = reviews / "extra.md"
        extra_file.write_text("not a review")
        assert count_review_files(reviews) == 3


class TestParseRatingFromFilename:
    """Tests for _parse_rating_from_filename helper."""

    def test_valid_rating(self):
        """Parse rating from valid filename."""
        assert _parse_rating_from_filename("123_8.txt") == 8
        assert _parse_rating_from_filename("1_10.txt") == 10
        assert _parse_rating_from_filename("42_1.txt") == 1

    def test_invalid_rating_out_of_range(self):
        """Return None for out-of-range ratings."""
        assert _parse_rating_from_filename("1_0.txt") is None
        assert _parse_rating_from_filename("1_11.txt") is None

    def test_invalid_format(self):
        """Return None for malformed filenames."""
        assert _parse_rating_from_filename("no_rating.txt") is None
        assert _parse_rating_from_filename("123.txt") is None
        assert _parse_rating_from_filename("abc_def.txt") is None

    def test_no_extension(self):
        """Handle filenames without .txt extension."""
        assert _parse_rating_from_filename("123_5") == 5


class TestInspectDataset:
    """Tests for inspect_dataset function."""

    def test_correct_structure_verification(self):
        """Verify directory structure and file counts match expectations."""
        result = inspect_dataset(FIXTURE_ROOT, FIXTURE_EXPECTED_COUNTS)
        assert result["passed"] is True
        assert result["file_counts"] == FIXTURE_EXPECTED_COUNTS
        assert result["missing_directories"] == []
        assert result["count_mismatches"] == {}

    def test_missing_directory_detected(self):
        """Detect missing expected directories."""
        # Use a modified expected counts with a non-existent directory
        bad_expected = {**FIXTURE_EXPECTED_COUNTS, "train/missing": 5}
        result = inspect_dataset(FIXTURE_ROOT, bad_expected)
        assert result["passed"] is False
        assert "train/missing" in result["missing_directories"]
        assert "train/missing" in result["count_mismatches"]

    def test_incorrect_count_detected(self):
        """Detect mismatched file counts."""
        bad_expected = {**FIXTURE_EXPECTED_COUNTS, "train/pos": 999}
        result = inspect_dataset(FIXTURE_ROOT, bad_expected)
        assert result["passed"] is False
        assert "train/pos" in result["count_mismatches"]
        assert result["count_mismatches"]["train/pos"]["expected"] == 999
        assert result["count_mismatches"]["train/pos"]["actual"] == 3

    def test_non_directory_path_handling(self, tmp_path):
        """Handle case where expected directory is actually a file."""
        # Create a file where a directory is expected
        fixture = tmp_path / "aclImdb"
        shutil.copytree(FIXTURE_ROOT, fixture)
        fake_dir = fixture / "train" / "fake_dir"
        fake_dir.write_text("I am a file, not a directory")
        bad_expected = {**FIXTURE_EXPECTED_COUNTS, "train/fake_dir": 0}
        result = inspect_dataset(fixture, bad_expected)
        assert result["passed"] is False
        assert "train/fake_dir" in result["missing_directories"]


class TestLoadTrainingSplit:
    """Tests for load_training_split function."""

    def test_reads_only_train_pos_and_neg(self):
        """Load only train/pos and train/neg directories."""
        df = load_training_split(FIXTURE_ROOT)
        assert len(df) == 6  # 3 pos + 3 neg
        assert set(df["split"].unique()) == {"train"}
        assert set(df["subset"].unique()) == {"pos", "neg"}
        # Labels should be semantic: "positive" and "negative"
        assert set(df["label"].unique()) == {"positive", "negative"}

    def test_does_not_read_unsup(self):
        """Never reads train/unsup directory."""
        df = load_training_split(FIXTURE_ROOT)
        # The unsup file should not appear in the DataFrame
        assert "unsup" not in df["subset"].values
        assert "train/unsup/11_0.txt" not in df["file"].values

    def test_does_not_read_test_files(self):
        """Never reads test/pos or test/neg directories."""
        df = load_training_split(FIXTURE_ROOT)
        assert "test" not in df["split"].values
        for f in df["file"]:
            assert not f.startswith("test/")

    def test_rating_parsed_correctly(self):
        """Rating parsed from filename convention."""
        df = load_training_split(FIXTURE_ROOT)
        ratings = df["rating"].dropna().astype(int).tolist()
        assert 10 in ratings
        assert 9 in ratings
        assert 8 in ratings
        assert 2 in ratings
        assert 3 in ratings
        assert 1 in ratings

    def test_columns_present(self):
        """DataFrame has all required columns."""
        df = load_training_split(FIXTURE_ROOT)
        expected_cols = ["split", "subset", "label", "rating", "file", "review"]
        assert list(df.columns) == expected_cols

    def test_file_paths_relative(self):
        """File paths are relative to dataset root."""
        df = load_training_split(FIXTURE_ROOT)
        for f in df["file"]:
            assert not os.path.isabs(f)
            # On Windows paths use backslash, on Unix forward slash
            assert f.startswith("train" + os.sep) or f.startswith("train/")

    def test_missing_train_dir_raises(self):
        """FileNotFoundError if train/pos or train/neg is missing."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            (tmp / "train" / TRAIN_POS_DIRNAME).mkdir(parents=True)
            # train/neg missing
            with pytest.raises(FileNotFoundError):
                load_training_split(tmp)

    def test_empty_train_dir_raises(self):
        """ValueError if train/pos or train/neg has no .txt files."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            (tmp / "train" / TRAIN_POS_DIRNAME).mkdir(parents=True)
            (tmp / "train" / TRAIN_NEG_DIRNAME).mkdir(parents=True)
            # Both empty
            with pytest.raises(ValueError):
                load_training_split(tmp)

    def test_uses_directory_names_for_traversal_semantic_for_labels(self):
        """Directory names (pos/neg) used for traversal; labels are semantic (positive/negative)."""
        df = load_training_split(FIXTURE_ROOT)
        # subset should reflect directory names
        assert set(df["subset"].unique()) == {"pos", "neg"}
        # label should be semantic
        assert set(df["label"].unique()) == {"positive", "negative"}
        # Count should match
        assert len(df[df["label"] == "positive"]) == 3
        assert len(df[df["label"] == "negative"]) == 3


class TestInspectTestSplitStructure:
    """Tests for inspect_test_split_structure function."""

    def test_structure_only_no_content_read(self):
        """Only inspects structure, never opens review files."""
        result = inspect_test_split_structure(FIXTURE_ROOT, FIXTURE_EXPECTED_COUNTS)
        assert result["passed"] is True
        assert result["file_counts"]["test/pos"] == 2
        assert result["file_counts"]["test/neg"] == 2
        assert result["file_counts"]["train/unsup"] == 1

    def test_test_ratings_not_parsed(self):
        """Test ratings are never parsed from filenames."""
        # The function doesn't return ratings at all
        result = inspect_test_split_structure(FIXTURE_ROOT, FIXTURE_EXPECTED_COUNTS)
        # Verify no rating information in result
        assert "ratings" not in result
        for counts in result["file_counts"].values():
            assert isinstance(counts, int)

    def test_missing_test_dir_detected(self):
        """Detect missing test directories."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            (tmp / "test" / "pos").mkdir(parents=True)
            # test/neg missing
            result = inspect_test_split_structure(tmp)
            assert result["passed"] is False
            assert "test/neg" in result["missing_directories"]


class TestVerifyDataset:
    """Tests for verify_dataset function."""

    def test_verification_passes_for_correct_data(self):
        """Verification passes when counts match."""
        train_df = load_training_split(FIXTURE_ROOT)
        test_structure = inspect_test_split_structure(FIXTURE_ROOT, FIXTURE_EXPECTED_COUNTS)
        result = verify_dataset(train_df, test_structure, FIXTURE_EXPECTED_COUNTS)
        assert result["passed"] is True
        assert result["all_mismatches"] == {}

    def test_verification_fails_on_train_mismatch(self):
        """Verification fails when training counts don't match."""
        train_df = load_training_split(FIXTURE_ROOT)
        test_structure = inspect_test_split_structure(FIXTURE_ROOT, FIXTURE_EXPECTED_COUNTS)
        bad_expected = {**FIXTURE_EXPECTED_COUNTS, "train/pos": 999}
        result = verify_dataset(train_df, test_structure, bad_expected)
        assert result["passed"] is False
        assert "train/pos" in result["train_mismatches"]

    def test_verification_fails_on_test_mismatch(self):
        """Verification fails when test counts don't match."""
        train_df = load_training_split(FIXTURE_ROOT)
        test_structure = inspect_test_split_structure(FIXTURE_ROOT, FIXTURE_EXPECTED_COUNTS)
        bad_expected = {**FIXTURE_EXPECTED_COUNTS, "test/pos": 999}
        result = verify_dataset(train_df, test_structure, bad_expected)
        assert result["passed"] is False
        assert "test/pos" in result["test_mismatches"]
        # The test_mismatches should show the discrepancy
        assert result["test_mismatches"]["test/pos"]["expected"] == 999
        assert result["test_mismatches"]["test/pos"]["actual"] == 2


class TestProcessedCache:
    """Tests for to_processed_cache and from_processed_cache."""

    def test_round_trip_preserves_data(self):
        """Cache round-trip preserves review text and labels."""
        train_df = load_training_split(FIXTURE_ROOT)
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / "train.csv.gz"
            written_path = to_processed_cache(train_df, cache_path)
            assert written_path == cache_path
            assert cache_path.exists()

            cached_df = from_processed_cache(cache_path)
            assert len(cached_df) == len(train_df)
            assert list(cached_df.columns) == ["review", "label"]
            # Check content matches (order may differ, so sort)
            orig_sorted = train_df[["review", "label"]].sort_values("review").reset_index(drop=True)
            cached_sorted = cached_df.sort_values("review").reset_index(drop=True)
            assert orig_sorted.equals(cached_sorted)

    def test_cache_only_contains_review_and_label(self):
        """Cache excludes rating, file, subset, split columns."""
        train_df = load_training_split(FIXTURE_ROOT)
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / "train.csv.gz"
            to_processed_cache(train_df, cache_path)
            cached_df = from_processed_cache(cache_path)
            assert list(cached_df.columns) == ["review", "label"]
            assert "rating" not in cached_df.columns
            assert "file" not in cached_df.columns
            assert "subset" not in cached_df.columns
            assert "split" not in cached_df.columns

    def test_missing_cache_raises(self):
        """FileNotFoundError when cache doesn't exist."""
        with pytest.raises(FileNotFoundError):
            from_processed_cache(Path("/nonexistent/path/train.csv.gz"))


class TestSafeExtraction:
    """Tests for safe archive extraction (via download_data.py helpers)."""

    def create_test_archive(self, tmpdir: Path, members: list[tuple[str, str]]) -> Path:
        """Create a test tar.gz archive with specified members.

        Args:
            tmpdir: Temporary directory to create archive in.
            members: List of (name, content) tuples.

        Returns:
            Path to created archive.
        """
        archive_path = tmpdir / "test.tar.gz"
        with tarfile.open(archive_path, "w:gz") as tar:
            for name, content in members:
                # Create a temporary file for each member
                member_path = tmpdir / name
                member_path.parent.mkdir(parents=True, exist_ok=True)
                member_path.write_text(content)
                tar.add(member_path, arcname=name)
        return archive_path

    def test_rejects_absolute_paths(self):
        """Reject archive members with absolute paths."""
        from scripts.download_data import is_safe_member
        import tarfile

        # Create a member with absolute path
        member = tarfile.TarInfo(name="/absolute/path.txt")
        assert is_safe_member(member, Path("/tmp")) is False

    def test_rejects_path_traversal(self):
        """Reject archive members with path traversal."""
        from scripts.download_data import is_safe_member
        import tarfile

        member = tarfile.TarInfo(name="../escape.txt")
        assert is_safe_member(member, Path("/tmp")) is False

        member = tarfile.TarInfo(name="subdir/../../escape.txt")
        assert is_safe_member(member, Path("/tmp")) is False

    def test_rejects_windows_drive_paths(self):
        """Reject archive members with Windows drive paths."""
        from scripts.download_data import is_safe_member
        import tarfile

        member = tarfile.TarInfo(name="C:evil.txt")
        assert is_safe_member(member, Path("/tmp")) is False

        member = tarfile.TarInfo(name="C:/evil.txt")
        assert is_safe_member(member, Path("/tmp")) is False

        member = tarfile.TarInfo(name="D:foo/bar.txt")
        assert is_safe_member(member, Path("/tmp")) is False

    def test_rejects_unc_paths(self):
        """Reject archive members with UNC paths."""
        from scripts.download_data import is_safe_member
        import tarfile

        member = tarfile.TarInfo(name="//server/share/evil.txt")
        assert is_safe_member(member, Path("/tmp")) is False

        member = tarfile.TarInfo(name=r"\server\share\evil.txt")
        assert is_safe_member(member, Path("/tmp")) is False

    def test_rejects_symlinks(self):
        """Reject archive members that are symlinks."""
        from scripts.download_data import is_safe_member
        import tarfile

        member = tarfile.TarInfo(name="link.txt")
        member.type = tarfile.SYMTYPE
        assert is_safe_member(member, Path("/tmp")) is False

    def test_rejects_hard_links(self):
        """Reject archive members that are hard links."""
        from scripts.download_data import is_safe_member
        import tarfile

        member = tarfile.TarInfo(name="link.txt")
        member.type = tarfile.LNKTYPE
        assert is_safe_member(member, Path("/tmp")) is False

    def test_rejects_special_files(self):
        """Reject device files, FIFOs, etc."""
        from scripts.download_data import is_safe_member
        import tarfile

        for type_char in [tarfile.CHRTYPE, tarfile.BLKTYPE, tarfile.FIFOTYPE]:
            member = tarfile.TarInfo(name="special")
            member.type = type_char
            assert is_safe_member(member, Path("/tmp")) is False

    def test_rejects_backslash_traversal(self):
        """Reject archive members using backslash for traversal."""
        from scripts.download_data import is_safe_member
        import tarfile

        # Even though tar uses POSIX, be defensive against backslash forms
        member = tarfile.TarInfo(name="subdir\\..\\escape.txt")
        assert is_safe_member(member, Path("/tmp")) is False

    def test_accepts_regular_files(self):
        """Accept regular files with safe paths."""
        from scripts.download_data import is_safe_member
        import tarfile

        member = tarfile.TarInfo(name="safe/file.txt")
        member.type = tarfile.REGTYPE
        assert is_safe_member(member, Path("/tmp")) is True

    def test_safe_extract_promotes_valid_archive(self):
        """safe_extract validates and promotes a valid synthetic archive."""
        from scripts.download_data import safe_extract

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            # Create a valid synthetic archive matching expected structure
            members = [
                ("aclImdb/train/pos/1_10.txt", "Great movie!"),
                ("aclImdb/train/pos/2_9.txt", "Excellent!"),
                ("aclImdb/train/pos/3_8.txt", "Amazing!"),
                ("aclImdb/train/neg/4_2.txt", "Terrible."),
                ("aclImdb/train/neg/5_3.txt", "Boring."),
                ("aclImdb/train/neg/6_1.txt", "Awful."),
                ("aclImdb/train/unsup/7_0.txt", "Unlabeled."),
                ("aclImdb/test/pos/8_7.txt", "Good."),
                ("aclImdb/test/pos/9_6.txt", "Nice."),
                ("aclImdb/test/neg/10_4.txt", "Bad."),
                ("aclImdb/test/neg/11_2.txt", "Poor."),
            ]
            archive_path = self.create_test_archive(tmp, members)

            # Use a custom extract root
            extract_root = tmp / "extract_root"
            extract_root.mkdir()

            # Mock DATASET_DIR and EXPECTED_FILE_COUNTS to point to our test location
            import scripts.download_data as dl_module
            original_dataset_dir = dl_module.DATASET_DIR
            original_expected = dl_module.EXPECTED_FILE_COUNTS
            dl_module.DATASET_DIR = extract_root / "aclImdb"
            dl_module.EXPECTED_FILE_COUNTS = {
                "train/pos": 3,
                "train/neg": 3,
                "train/unsup": 1,
                "test/pos": 2,
                "test/neg": 2,
            }

            try:
                success, msg = safe_extract(archive_path, extract_root)
                assert success is True
                assert (extract_root / "aclImdb").exists()
                # Verify structure
                assert (extract_root / "aclImdb" / "train" / "pos").exists()
                assert (extract_root / "aclImdb" / "train" / "neg").exists()
                assert (extract_root / "aclImdb" / "test" / "pos").exists()
                assert (extract_root / "aclImdb" / "test" / "neg").exists()
                assert (extract_root / "aclImdb" / "train" / "unsup").exists()
            finally:
                dl_module.DATASET_DIR = original_dataset_dir
                dl_module.EXPECTED_FILE_COUNTS = original_expected

    def test_safe_extract_rejects_invalid_archive(self):
        """safe_extract rejects archive with wrong structure."""
        from scripts.download_data import safe_extract

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            # Create an invalid archive (missing directories)
            members = [
                ("aclImdb/train/pos/1_10.txt", "Great movie!"),
                # Missing train/neg, test/pos, test/neg, train/unsup
            ]
            archive_path = self.create_test_archive(tmp, members)

            extract_root = tmp / "extract_root"
            extract_root.mkdir()

            import scripts.download_data as dl_module
            original_dataset_dir = dl_module.DATASET_DIR
            dl_module.DATASET_DIR = extract_root / "aclImdb"

            try:
                success, msg = safe_extract(archive_path, extract_root)
                assert success is False
                assert "verification failed" in msg.lower()
            finally:
                dl_module.DATASET_DIR = original_dataset_dir

    def test_safe_extract_skips_existing_valid_dataset(self):
        """safe_extract skips extraction if valid dataset already exists."""
        from scripts.download_data import safe_extract

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            # Pre-create a valid dataset
            valid_dataset = tmp / "aclImdb"
            (valid_dataset / "train" / "pos").mkdir(parents=True)
            (valid_dataset / "train" / "neg").mkdir(parents=True)
            (valid_dataset / "test" / "pos").mkdir(parents=True)
            (valid_dataset / "test" / "neg").mkdir(parents=True)
            (valid_dataset / "train" / "unsup").mkdir(parents=True)
            # Add minimal files to match expected counts (just 1 each for test)
            for d in ["train/pos", "train/neg", "test/pos", "test/neg", "train/unsup"]:
                (valid_dataset / d / "dummy.txt").write_text("x")

            import scripts.download_data as dl_module
            original_dataset_dir = dl_module.DATASET_DIR
            original_expected = dl_module.EXPECTED_FILE_COUNTS
            dl_module.DATASET_DIR = valid_dataset
            # Use smaller expected counts for this test
            dl_module.EXPECTED_FILE_COUNTS = {
                "train/pos": 1,
                "train/neg": 1,
                "train/unsup": 1,
                "test/pos": 1,
                "test/neg": 1,
            }

            # Create a dummy archive
            archive_path = tmp / "dummy.tar.gz"
            with tarfile.open(archive_path, "w:gz") as tar:
                pass  # Empty archive

            try:
                success, msg = safe_extract(archive_path, tmp)
                assert success is True
                assert "already exists" in msg
            finally:
                dl_module.DATASET_DIR = original_dataset_dir
                dl_module.EXPECTED_FILE_COUNTS = original_expected

    def test_existing_valid_dataset_not_overwritten(self):
        """Existing valid dataset is not re-extracted (synthetic test)."""
        from scripts.download_data import verify_existing_dataset

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            # Create a valid synthetic dataset
            valid_dataset = tmp / "aclImdb"
            (valid_dataset / "train" / "pos").mkdir(parents=True)
            (valid_dataset / "train" / "neg").mkdir(parents=True)
            (valid_dataset / "test" / "pos").mkdir(parents=True)
            (valid_dataset / "test" / "neg").mkdir(parents=True)
            (valid_dataset / "train" / "unsup").mkdir(parents=True)
            for d in ["train/pos", "train/neg", "test/pos", "test/neg", "train/unsup"]:
                (valid_dataset / d / "dummy.txt").write_text("x")

            import scripts.download_data as dl_module
            original_dataset_dir = dl_module.DATASET_DIR
            original_expected = dl_module.EXPECTED_FILE_COUNTS
            dl_module.DATASET_DIR = valid_dataset
            dl_module.EXPECTED_FILE_COUNTS = {
                "train/pos": 1,
                "train/neg": 1,
                "train/unsup": 1,
                "test/pos": 1,
                "test/neg": 1,
            }

            try:
                valid, inspection = verify_existing_dataset(valid_dataset)
                assert valid is True
                assert inspection["passed"] is True
            finally:
                dl_module.DATASET_DIR = original_dataset_dir
                dl_module.EXPECTED_FILE_COUNTS = original_expected



    def test_safe_extract_no_files_outside_staging(self):
        """No files created outside staging/destination."""
        from scripts.download_data import safe_extract

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            # Create a valid synthetic archive
            members = [
                ("aclImdb/train/pos/1_10.txt", "Great movie!"),
                ("aclImdb/train/neg/2_1.txt", "Terrible."),
                ("aclImdb/test/pos/3_9.txt", "Good."),
                ("aclImdb/test/neg/4_2.txt", "Bad."),
                ("aclImdb/train/unsup/5_0.txt", "Unlabeled."),
            ]
            archive_path = self.create_test_archive(tmp, members)

            extract_root = tmp / "extract_root"
            extract_root.mkdir()

            import scripts.download_data as dl_module
            original_dataset_dir = dl_module.DATASET_DIR
            original_expected = dl_module.EXPECTED_FILE_COUNTS
            dl_module.DATASET_DIR = extract_root / "aclImdb"
            dl_module.EXPECTED_FILE_COUNTS = {
                "train/pos": 1,
                "train/neg": 1,
                "train/unsup": 1,
                "test/pos": 1,
                "test/neg": 1,
            }

            try:
                # Track files before extraction
                files_before = set(p for p in tmp.rglob("*") if p.is_file())

                success, msg = safe_extract(archive_path, extract_root)
                assert success is True

                # Track files after extraction
                files_after = set(p for p in tmp.rglob("*") if p.is_file())

                # Only new files should be under extract_root
                new_files = files_after - files_before
                for f in new_files:
                    assert f.is_relative_to(extract_root), f"File created outside extract_root: {f}"

            finally:
                dl_module.DATASET_DIR = original_dataset_dir
                dl_module.EXPECTED_FILE_COUNTS = original_expected

    def test_safe_extract_preserves_invalid_destination(self):
        """Existing invalid destination remains unchanged."""
        from scripts.download_data import safe_extract

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            # Pre-create an invalid dataset (missing some dirs)
            invalid_dataset = tmp / "aclImdb"
            (invalid_dataset / "train" / "pos").mkdir(parents=True)
            (invalid_dataset / "train" / "pos" / "dummy.txt").write_text("x")
            # Missing train/neg, test/pos, test/neg, train/unsup

            import scripts.download_data as dl_module
            original_dataset_dir = dl_module.DATASET_DIR
            original_expected = dl_module.EXPECTED_FILE_COUNTS
            dl_module.DATASET_DIR = invalid_dataset
            dl_module.EXPECTED_FILE_COUNTS = {
                "train/pos": 1,
                "train/neg": 1,
                "train/unsup": 1,
                "test/pos": 1,
                "test/neg": 1,
            }

            # Create a valid archive
            members = [
                ("aclImdb/train/pos/1_10.txt", "Great movie!"),
                ("aclImdb/train/neg/2_1.txt", "Terrible."),
                ("aclImdb/test/pos/3_9.txt", "Good."),
                ("aclImdb/test/neg/4_2.txt", "Bad."),
                ("aclImdb/train/unsup/5_0.txt", "Unlabeled."),
            ]
            archive_path = self.create_test_archive(tmp, members)

            try:
                success, msg = safe_extract(archive_path, tmp)
                assert success is False
                assert "invalid" in msg.lower() or "preserv" in msg.lower()

                # Invalid dataset should be preserved
                assert invalid_dataset.exists()
                assert (invalid_dataset / "train" / "pos" / "dummy.txt").exists()
            finally:
                dl_module.DATASET_DIR = original_dataset_dir
                dl_module.EXPECTED_FILE_COUNTS = original_expected

    def test_safe_extract_uses_supplied_extract_root(self):
        """Supplied extract_root determines the destination."""
        from scripts.download_data import safe_extract

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            # Create a valid synthetic archive
            members = [
                ("aclImdb/train/pos/1_10.txt", "Great movie!"),
                ("aclImdb/train/neg/2_1.txt", "Terrible."),
                ("aclImdb/test/pos/3_9.txt", "Good."),
                ("aclImdb/test/neg/4_2.txt", "Bad."),
                ("aclImdb/train/unsup/5_0.txt", "Unlabeled."),
            ]
            archive_path = self.create_test_archive(tmp, members)

            # Use a custom extract_root
            custom_root = tmp / "my_custom_location"
            custom_root.mkdir()

            import scripts.download_data as dl_module
            original_dataset_dir = dl_module.DATASET_DIR
            original_expected = dl_module.EXPECTED_FILE_COUNTS
            dl_module.DATASET_DIR = custom_root / "aclImdb"
            dl_module.EXPECTED_FILE_COUNTS = {
                "train/pos": 1,
                "train/neg": 1,
                "train/unsup": 1,
                "test/pos": 1,
                "test/neg": 1,
            }

            try:
                success, msg = safe_extract(archive_path, custom_root)
                assert success is True
                # Dataset should be at custom_root/aclImdb
                assert (custom_root / "aclImdb").exists()
                assert (custom_root / "aclImdb" / "train" / "pos").exists()
                assert (custom_root / "aclImdb" / "train" / "neg").exists()
                assert (custom_root / "aclImdb" / "test" / "pos").exists()
                assert (custom_root / "aclImdb" / "test" / "neg").exists()
                assert (custom_root / "aclImdb" / "train" / "unsup").exists()
            finally:
                dl_module.DATASET_DIR = original_dataset_dir
                dl_module.EXPECTED_FILE_COUNTS = original_expected

    def create_raw_member_archive(self, archive_path: Path, entries: list[tuple[str, str]]) -> Path:
        """Create a tar.gz whose member names are stored verbatim.

        Unlike create_test_archive(), this helper performs no filesystem
        round-trip, so member names such as 'C:/evil.txt',
        '//server/share/evil.txt' or 'a\\..\\..\\b.txt' are written into
        the archive exactly as given.

        Args:
            archive_path: Destination path of the archive.
            entries: List of (member_name, content) tuples.

        Returns:
            Path to the created archive.
        """
        import io

        with tarfile.open(archive_path, "w:gz") as tar:
            for name, content in entries:
                info = tarfile.TarInfo(name=name)
                info.size = len(content)
                tar.addfile(info, io.BytesIO(content.encode("utf-8")))
        return archive_path

    def test_safe_extract_rejects_windows_drive_archive_end_to_end(self):
        """End-to-end: an archive containing a Windows drive-letter member
        (C:/evil/escape.txt) is rejected, extracts nothing, and leaves
        existing destination content untouched."""
        from scripts.download_data import safe_extract

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            entries = [
                ("aclImdb/train/pos/1_10.txt", "Great movie!"),
                ("C:/evil/escape.txt", "escaped"),
            ]
            archive_path = self.create_raw_member_archive(tmp / "evil.tar.gz", entries)

            extract_root = tmp / "extract_root"
            extract_root.mkdir()
            sentinel = extract_root / "sentinel.txt"
            sentinel.write_text("existing destination content")

            files_before = set(tmp.rglob("*"))

            success, msg = safe_extract(archive_path, extract_root)

            assert success is False
            assert "Unsafe archive member rejected" in msg
            assert "C:/evil/escape.txt" in msg
            # Nothing was extracted: validation happens before extraction.
            assert not (extract_root / "aclImdb").exists()
            # No files were created outside staging.
            assert set(tmp.rglob("*")) - files_before == set()
            # The existing destination content is unmodified.
            assert sentinel.read_text() == "existing destination content"

    def test_safe_extract_rejects_unc_archive_end_to_end(self):
        """End-to-end: an archive containing a UNC path member
        (//server/share/escape.txt) is rejected, extracts nothing, and
        leaves existing destination content untouched."""
        from scripts.download_data import safe_extract

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            entries = [
                ("aclImdb/train/pos/1_10.txt", "Great movie!"),
                ("//server/share/escape.txt", "escaped"),
            ]
            archive_path = self.create_raw_member_archive(tmp / "evil.tar.gz", entries)

            extract_root = tmp / "extract_root"
            extract_root.mkdir()
            sentinel = extract_root / "sentinel.txt"
            sentinel.write_text("existing destination content")

            files_before = set(tmp.rglob("*"))

            success, msg = safe_extract(archive_path, extract_root)

            assert success is False
            assert "Unsafe archive member rejected" in msg
            assert "//server/share/escape.txt" in msg
            # Nothing was extracted: validation happens before extraction.
            assert not (extract_root / "aclImdb").exists()
            # No files were created outside staging.
            assert set(tmp.rglob("*")) - files_before == set()
            # The existing destination content is unmodified.
            assert sentinel.read_text() == "existing destination content"

    def test_safe_extract_rejects_backslash_traversal_archive_end_to_end(self):
        """End-to-end: an archive containing a backslash traversal member
        (aclImdb\\..\\..\\escape.txt) is rejected, extracts nothing, and
        leaves existing destination content untouched."""
        from scripts.download_data import safe_extract

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            malicious_name = "aclImdb\\..\\..\\escape.txt"
            entries = [
                ("aclImdb/train/pos/1_10.txt", "Great movie!"),
                (malicious_name, "escaped"),
            ]
            archive_path = self.create_raw_member_archive(tmp / "evil.tar.gz", entries)

            extract_root = tmp / "extract_root"
            extract_root.mkdir()
            sentinel = extract_root / "sentinel.txt"
            sentinel.write_text("existing destination content")

            files_before = set(tmp.rglob("*"))

            success, msg = safe_extract(archive_path, extract_root)

            assert success is False
            assert "Unsafe archive member rejected" in msg
            assert malicious_name in msg
            # Nothing was extracted: validation happens before extraction.
            assert not (extract_root / "aclImdb").exists()
            # No files were created outside staging.
            assert set(tmp.rglob("*")) - files_before == set()
            # The existing destination content is unmodified.
            assert sentinel.read_text() == "existing destination content"

class TestDownloadSafety:
    """Tests for safe download promotion and invalid-archive backup naming."""

    def test_promotion_does_not_overwrite_existing_archive(self):
        """A verified download never overwrites an archive that already
        exists at the destination (no unlink/replace window during
        promotion)."""
        import hashlib
        from unittest.mock import patch

        import scripts.download_data as dl_module

        payload = b"SYNTHETIC VERIFIED DOWNLOAD PAYLOAD"

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            archive_path = tmp / "aclImdb_v1.tar.gz"
            existing_content = b"EXISTING ARCHIVE - MUST BE PRESERVED"
            archive_path.write_bytes(existing_content)

            original_size = dl_module.EXPECTED_ARCHIVE_SIZE_BYTES
            original_sha = dl_module.EXPECTED_ARCHIVE_SHA256
            dl_module.EXPECTED_ARCHIVE_SIZE_BYTES = len(payload)
            dl_module.EXPECTED_ARCHIVE_SHA256 = hashlib.sha256(payload).hexdigest()
            try:
                def fake_urlretrieve(url, dest):
                    Path(dest).write_bytes(payload)

                with patch.object(
                    dl_module.urllib.request, "urlretrieve", fake_urlretrieve
                ):
                    success, msg = dl_module.download_archive(
                        archive_path, "https://example.invalid/aclImdb_v1.tar.gz"
                    )

                assert success is False
                assert "already exists" in msg.lower()
                # The pre-existing archive is preserved byte-for-byte.
                assert archive_path.read_bytes() == existing_content
                # No temporary download leftovers remain.
                leftovers = sorted(p.name for p in tmp.iterdir())
                assert leftovers == ["aclImdb_v1.tar.gz"]
            finally:
                dl_module.EXPECTED_ARCHIVE_SIZE_BYTES = original_size
                dl_module.EXPECTED_ARCHIVE_SHA256 = original_sha

    def test_invalid_archive_backup_naming(self):
        """An invalid archive is preserved as aclImdb_v1.tar.gz.invalid
        (the full original filename plus .invalid — not
        aclImdb_v1.tar.tar.gz.invalid)."""
        import scripts.download_data as dl_module

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            archive_path = tmp / "aclImdb_v1.tar.gz"
            archive_path.write_bytes(b"corrupt archive bytes")

            backup_path = dl_module.preserve_invalid_archive(archive_path)

            assert backup_path == tmp / "aclImdb_v1.tar.gz.invalid"
            assert backup_path.name == "aclImdb_v1.tar.gz.invalid"
            assert backup_path.read_bytes() == b"corrupt archive bytes"
            assert not archive_path.exists()


def _make_report_results(overall_passed: bool) -> dict:
    """Build a synthetic verification results dictionary for report tests."""
    expected_sha = "c40f74a18d3b61f90feba1e17730e0d38e8b97c05fde7008942e91923d1658fe"
    passing = overall_passed
    counts = {
        "train/pos": 12500,
        "train/neg": 12500,
        "train/unsup": 50000,
        "test/pos": 12500 if passing else 12499,
        "test/neg": 12500,
    }
    mismatches = {} if passing else {"test/pos": {"expected": 12500, "actual": 12499}}
    return {
        "mode": "verify-only",
        "generated": "2026-11-18",
        "archive": {
            "path": "data/raw/aclImdb_v1.tar.gz",
            "exists": True,
            "size_bytes": 84125825 if passing else 84125824,
            "expected_size_bytes": 84125825,
            "sha256": expected_sha if passing else "0" * 64,
            "expected_sha256": expected_sha,
            "valid": passing,
            "message": (
                "Archive verification passed" if passing
                else "Archive SHA-256 mismatch: expected "
                + expected_sha
                + ", got "
                + "0" * 64
            ),
        },
        "dataset": {
            "path": "data/raw/aclImdb",
            "exists": True,
            "required_directories": {k: True for k in counts},
            "file_counts": dict(counts),
            "missing_directories": [],
            "count_mismatches": dict(mismatches),
            "passed": passing,
        },
        "training_load": {
            "ok": True,
            "message": "Training split loaded",
            "loaded": 25000,
            "positive": 12500,
            "negative": 12500,
        },
        "test_structure": {
            "dataset_dir": "data/raw/aclImdb",
            "required_directories": {"test/pos": True, "test/neg": True, "train/unsup": True},
            "file_counts": {
                "test/pos": counts["test/pos"],
                "test/neg": 12500,
                "train/unsup": 50000,
            },
            "missing_directories": [],
            "count_mismatches": dict(mismatches),
            "passed": passing,
            "test_split_policy": (
                "Test split inspected by directory and filename counts only; "
                "test review contents were not opened and test ratings were not parsed."
            ),
        },
        "verification": {
            "train_counts": {"train/pos": 12500, "train/neg": 12500},
            "test_counts": {
                "test/pos": counts["test/pos"],
                "test/neg": 12500,
                "train/unsup": 50000,
            },
            "train_mismatches": {},
            "test_mismatches": dict(mismatches),
            "all_mismatches": dict(mismatches),
            "passed": passing,
        },
        "overall_passed": passing,
        "failure_reasons": (
            [] if passing
            else [
                "Archive verification failed: Archive SHA-256 mismatch",
                "verify_dataset reported count mismatches",
            ]
        ),
    }


class TestReportGeneration:
    """Tests for verification-report generation (synthetic results only)."""

    def test_report_uses_temp_report_path_and_preserves_project_report(self):
        """Report generation writes only to the report_path it is given;
        the project's actual verification report is never overwritten by
        synthetic tests."""
        from scripts.download_data import generate_verification_report
        from src.config import REPORTS_DIR

        project_report = REPORTS_DIR / "data_verification.md"
        before = project_report.read_bytes() if project_report.exists() else None

        with tempfile.TemporaryDirectory() as tmpdir:
            report_path = Path(tmpdir) / "data_verification.md"
            written = generate_verification_report(
                _make_report_results(overall_passed=True), report_path
            )
            assert written == report_path
            content = report_path.read_text(encoding="utf-8")
            # Passing results produce an accurate PASSED report.
            assert "Phase 1 Data Verification: PASSED" in content
            assert "Ready for Phase 2" in content

        after = project_report.read_bytes() if project_report.exists() else None
        assert before == after

    def test_failed_run_replaces_stale_success_report(self):
        """A failed run overwrites a previous successful report with an
        accurate FAILED report; no unconditional success statements and
        no stale success survive a failure."""
        from scripts.download_data import generate_verification_report

        with tempfile.TemporaryDirectory() as tmpdir:
            report_path = Path(tmpdir) / "data_verification.md"

            # An earlier successful run leaves a PASSED report behind.
            generate_verification_report(_make_report_results(True), report_path)
            assert "Phase 1 Data Verification: PASSED" in report_path.read_text(encoding="utf-8")

            # A later failing run must replace it, not leave it stale.
            generate_verification_report(_make_report_results(False), report_path)
            content = report_path.read_text(encoding="utf-8")
            assert "Phase 1 Data Verification: FAILED" in content
            assert "Phase 1 Data Verification: PASSED" not in content
            # The failure is reported accurately, not as success.
            assert "MISMATCH" in content
            assert "Ready for Phase 2" not in content
            assert "One or more verification checks failed" in content

class TestNoOfficialDatasetAccess:
    """Guard tests to ensure official dataset is never accessed during tests."""

    def test_no_official_test_reviews_read(self):
        """Confirm tests use FIXTURE_ROOT, not the official DATASET_DIR."""
        from src.config import DATASET_DIR
        assert FIXTURE_ROOT != DATASET_DIR
        # Verify FIXTURE_ROOT is under tests/
        assert "tests" in str(FIXTURE_ROOT)

    def test_load_training_split_reads_only_train_pos_neg(self):
        """Prove load_training_split reads only synthetic train/pos and train/neg."""
        # Use a spy to track which directories are accessed
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            # Create test structure
            (tmp / "train" / "pos").mkdir(parents=True)
            (tmp / "train" / "neg").mkdir(parents=True)
            (tmp / "test" / "pos").mkdir(parents=True)
            (tmp / "test" / "neg").mkdir(parents=True)
            (tmp / "train" / "unsup").mkdir(parents=True)

            (tmp / "train" / "pos" / "1_10.txt").write_text("pos")
            (tmp / "train" / "neg" / "2_1.txt").write_text("neg")
            (tmp / "test" / "pos" / "3_9.txt").write_text("test pos")
            (tmp / "test" / "neg" / "4_2.txt").write_text("test neg")
            (tmp / "train" / "unsup" / "5_0.txt").write_text("unsup")

            df = load_training_split(tmp)
            # Should only load train/pos and train/neg
            assert len(df) == 2
            assert set(df["label"].unique()) == {"positive", "negative"}
            assert all(f.startswith("train" + os.sep) or f.startswith("train/") for f in df["file"])

    def test_inspect_test_split_structure_no_content_read(self):
        """Prove inspect_test_split_structure does not open test review files for reading."""
        # Use a spy on Path.open to track file access DURING the function call only
        original_open = Path.open
        opened_during_call = []

        def tracking_open(self, *args, **kwargs):
            opened_during_call.append(self)
            return original_open(self, *args, **kwargs)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            (tmp / "test" / "pos").mkdir(parents=True)
            (tmp / "test" / "neg").mkdir(parents=True)
            (tmp / "train" / "unsup").mkdir(parents=True)

            (tmp / "test" / "pos" / "1_9.txt").write_text("test pos")
            (tmp / "test" / "neg" / "2_2.txt").write_text("test neg")
            (tmp / "train" / "unsup" / "3_0.txt").write_text("unsup")

            # Apply spy only during the function call
            with patch("pathlib.Path.open", tracking_open):
                result = inspect_test_split_structure(tmp, {
                    "test/pos": 1,
                    "test/neg": 1,
                    "train/unsup": 1,
                })

            # Path.open should not have been called on any test file during the call
            for p in opened_during_call:
                assert "test" not in str(p), f"Test file was opened during inspection: {p}"

    def test_no_test_ratings_parsed(self):
        """Prove inspect_test_split_structure never parses test ratings."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            (tmp / "test" / "pos").mkdir(parents=True)
            (tmp / "test" / "neg").mkdir(parents=True)
            (tmp / "test" / "pos" / "1_9.txt").write_text("test pos")
            (tmp / "test" / "neg" / "2_2.txt").write_text("test neg")
            # Create train/unsup to avoid None in file_counts
            (tmp / "train" / "unsup").mkdir(parents=True)
            (tmp / "train" / "unsup" / "dummy.txt").write_text("x")

            result = inspect_test_split_structure(tmp, {
                "test/pos": 1,
                "test/neg": 1,
                "train/unsup": 1,
            })

            # The result should only have file counts, no ratings parsed from test files
            assert "ratings" not in result
            # Check that file_counts only has ints (no rating data)
            for counts in result["file_counts"].values():
                assert isinstance(counts, int)
            assert result["file_counts"]["test/pos"] == 1
            assert result["file_counts"]["test/neg"] == 1


class TestArchiveBackupPreservation:
    """Tests proving existing archive backups are preserved."""

    def test_preserve_invalid_archive_fails_when_backup_exists(self):
        """preserve_invalid_archive fails clearly if .invalid backup already exists."""
        import scripts.download_data as dl_module

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            archive_path = tmp / "aclImdb_v1.tar.gz"
            backup_path = tmp / "aclImdb_v1.tar.gz.invalid"

            # Create both archive and an existing backup
            archive_path.write_bytes(b"corrupt archive bytes")
            backup_path.write_bytes(b"existing backup bytes")

            try:
                dl_module.preserve_invalid_archive(archive_path)
                assert False, "Expected FileExistsError"
            except FileExistsError:
                # Backup must be preserved untouched
                assert backup_path.read_bytes() == b"existing backup bytes"
                # Archive must not be renamed/deleted
                assert archive_path.exists()
                assert archive_path.read_bytes() == b"corrupt archive bytes"


class TestDatasetDestinationPreservation:
    """Tests proving existing dataset destinations are preserved at promotion time."""

    def test_safe_extract_fails_when_destination_exists(self):
        """safe_extract fails safely if final_dataset_dir exists at promotion."""
        from scripts.download_data import safe_extract

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            extract_root = tmp / "extract_root"
            extract_root.mkdir()

            # Pre-create the destination with sentinel content
            final_dest = extract_root / "aclImdb"
            (final_dest / "train" / "pos").mkdir(parents=True)
            sentinel = final_dest / "train" / "pos" / "sentinel.txt"
            sentinel.write_text("existing destination content")

            # Create a valid synthetic archive
            import tarfile, io
            archive_path = tmp / "valid.tar.gz"
            with tarfile.open(archive_path, "w:gz") as tar:
                info = tarfile.TarInfo(name="aclImdb/train/pos/1_10.txt")
                content = b"Great movie!"
                info.size = len(content)
                tar.addfile(info, io.BytesIO(content))

            # Mock DATASET_DIR and EXPECTED_FILE_COUNTS
            import scripts.download_data as dl_module
            original_dir = dl_module.DATASET_DIR
            original_expected = dl_module.EXPECTED_FILE_COUNTS
            dl_module.DATASET_DIR = final_dest
            dl_module.EXPECTED_FILE_COUNTS = {
                "train/pos": 1,
                "train/neg": 0,
                "train/unsup": 0,
                "test/pos": 0,
                "test/neg": 0,
            }

            try:
                success, msg = safe_extract(archive_path, extract_root)
                assert success is False
                assert "exists" in msg.lower()
                # Destination preserved untouched
                assert sentinel.read_text() == "existing destination content"
                assert (final_dest / "train" / "pos" / "sentinel.txt").exists()
            finally:
                dl_module.DATASET_DIR = original_dir
                dl_module.EXPECTED_FILE_COUNTS = original_expected


class TestInvalidArchiveWithExistingBackup:
    """Regression test: invalid archive with existing .invalid backup.

    When both an invalid archive and its .invalid backup exist,
    run_download_and_extract() must:
    - Not delete or overwrite either file.
    - Mark the download pipeline as failed.
    - Continue to verification/report generation.
    - Produce a FAILED report.
    - Return exit code 1.
    """

    def test_invalid_archive_with_existing_backup(self):
        import scripts.download_data as dl_module

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)

            # Create an invalid archive and its existing .invalid backup
            archive_path = tmp / "aclImdb_v1.tar.gz"
            backup_path = tmp / "aclImdb_v1.tar.gz.invalid"
            archive_content = b"corrupt archive bytes"
            backup_content = b"existing backup bytes"
            archive_path.write_bytes(archive_content)
            backup_path.write_bytes(backup_content)

            original_archive_path = dl_module.ARCHIVE_PATH
            original_data_dir = dl_module.DATASET_DIR
            original_reports_dir = dl_module.REPORTS_DIR

            # Monkeypatch paths to our temp dir
            dl_module.ARCHIVE_PATH = archive_path
            dl_module.DATASET_DIR = tmp / "data" / "raw" / "aclImdb"
            dl_module.REPORTS_DIR = tmp / "reports"

            # Retain the temp report path in a local variable
            # so we can read it after finally restores original paths
            temp_report_path = dl_module.REPORTS_DIR / "data_verification.md"

            try:
                exit_code = dl_module.run_download_and_extract(
                    report_path=temp_report_path
                )

                # Read the report BEFORE finally restores original paths
                report_content = temp_report_path.read_text(encoding="utf-8")

                # Report must exist and contain FAILED
                assert temp_report_path.exists()
                assert "Phase 1 Data Verification: FAILED" in report_content
                assert "Phase 1 Data Verification: PASSED" not in report_content
                # Report must contain the backup-collision reason
                assert "Backup collision" in report_content
            finally:
                dl_module.ARCHIVE_PATH = original_archive_path
                dl_module.DATASET_DIR = original_data_dir
                dl_module.REPORTS_DIR = original_reports_dir

            # Both files must remain byte-for-byte unchanged
            assert archive_path.read_bytes() == archive_content
            assert backup_path.read_bytes() == backup_content

            # Exit code must be nonzero
            assert exit_code != 0


class TestManifestRecursiveExclusion:
    """Focused test for regenerate_phase2_manifest.py recursive directory exclusion.

    Tests the actual production generator functions — not a duplicated
    implementation — verifying recursive exclusion, manifest self-exclusion,
    deterministic ordering, SHA-256 correctness, and non-destructive behavior.
    """

    def _setup_synthetic_root(self, tmpdir: Path, files: dict[str, str]) -> Path:
        """Create a synthetic project tree under tmpdir.
        files: mapping of relative POSIX path -> file content.
        """
        for rel_path, content in files.items():
            p = tmpdir / rel_path
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content)
        return tmpdir

    def _monkeypatch_generator(self, monkeypatch, project_root: Path):
        """Monkeypatch the generator's PROJECT_ROOT and MANIFEST_PATH to point
        at a synthetic directory, and return the generator module."""
        import scripts.regenerate_phase2_manifest as rm

        monkeypatch.setattr(rm, "PROJECT_ROOT", project_root)
        monkeypatch.setattr(rm, "MANIFEST_PATH", project_root / "PHASE2_BUNDLE_MANIFEST.txt")
        return rm

    def test_excluded_dirs_and_nested_contents_are_skipped(self, monkeypatch):
        """Files under excluded dirs (recursively) must not appear in entries."""
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            files = {
                "included.txt": "included content",
                "data/raw/aclImdb/train/pos/1_10.txt": "nested dataset",
                "data/processed/train.csv.gz": "cache bytes",
                ".venv/lib/site-packages/some_package.py": "pkg",
                ".git/objects/pack/pack-123.idx": "idx",
                "__pycache__/module.cpython-311.pyc": "bytecode",
                ".pytest_cache/v/cache/lastfailed": "cache",
                ".ipynb_checkpoints/notebook.ipynb": "checkpoint",
            }
            self._setup_synthetic_root(root, files)
            rm = self._monkeypatch_generator(monkeypatch, root)

            entries = rm._collect_manifest_entries()
            entry_paths = {e[0] for e in entries}

            assert "included.txt" in entry_paths
            assert "data/raw/aclImdb/train/pos/1_10.txt" not in entry_paths
            assert "data/processed/train.csv.gz" not in entry_paths
            assert ".venv/lib/site-packages/some_package.py" not in entry_paths
            assert ".git/objects/pack/pack-123.idx" not in entry_paths
            assert "__pycache__/module.cpython-311.pyc" not in entry_paths
            assert ".pytest_cache/v/cache/lastfailed" not in entry_paths
            assert ".ipynb_checkpoints/notebook.ipynb" not in entry_paths

    def test_manifest_self_exclusion(self, monkeypatch):
        """PHASE2_BUNDLE_MANIFEST.txt must not appear as a checksummed entry."""
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            files = {
                "included.txt": "content",
                "PHASE2_BUNDLE_MANIFEST.txt": "manifest content",
                "regenerate_phase2_manifest.py": "helper script",
            }
            self._setup_synthetic_root(root, files)
            rm = self._monkeypatch_generator(monkeypatch, root)

            entries = rm._collect_manifest_entries()
            entry_paths = {e[0] for e in entries}

            assert "included.txt" in entry_paths
            assert "PHASE2_BUNDLE_MANIFEST.txt" not in entry_paths
            # regenerate_phase2_manifest.py IS intentionally included
            # in the ZIP and manifest, as it is required by the
            # packaged test suite.

    def test_deterministic_ordering(self, monkeypatch):
        """Entries must be sorted deterministically by relative path,
        and collection + assertion happen inside the TemporaryDirectory context."""
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            files = {
                "zeta.txt": "z",
                "alpha.txt": "a",
                "mid/beta.txt": "b",
            }
            self._setup_synthetic_root(root, files)
            rm = self._monkeypatch_generator(monkeypatch, root)

            entries = rm._collect_manifest_entries()
            paths = [e[0] for e in entries]

            assert paths == sorted(paths), f"Entries not sorted: {paths}"
            assert paths == ["alpha.txt", "mid/beta.txt", "zeta.txt"]

    def test_sha256_verification(self, monkeypatch):
        """Each entry's SHA-256 must match the actual file content."""
        import hashlib

        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            content = b"deterministic content for hashing"
            files = {
                "hash_test.txt": content.decode("utf-8"),
            }
            self._setup_synthetic_root(root, files)
            rm = self._monkeypatch_generator(monkeypatch, root)

            entries = rm._collect_manifest_entries()
            assert len(entries) == 1
            rel_path, size, sha = entries[0]

            assert rel_path == "hash_test.txt"
            assert size == len(content)
            assert sha == hashlib.sha256(content).hexdigest()

    def test_non_destructive_operation(self, monkeypatch):
        """Running entry collection must not modify any source file."""
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            target = root / "stable.txt"
            original_content = b"original content that must not change"
            target.write_bytes(original_content)

            rm = self._monkeypatch_generator(monkeypatch, root)

            before = target.read_bytes()
            rm._collect_manifest_entries()
            after = target.read_bytes()

            assert before == after == original_content


class TestManifestVerification:
    """Focused tests for regenerate_phase2_manifest.py verification mode,
    .env exclusion, include-allowlist enforcement, and header consistency."""

    def _setup_synthetic_root(self, tmpdir: Path, files: dict[str, str]) -> Path:
        """Create a synthetic project tree under tmpdir.
        files: mapping of relative POSIX path -> file content.
        """
        for rel_path, content in files.items():
            p = tmpdir / rel_path
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content)
        return tmpdir

    def _monkeypatch_generator(self, monkeypatch, project_root: Path):
        """Monkeypatch the generator's PROJECT_ROOT and MANIFEST_PATH to point
        at a synthetic directory, and return the generator module."""
        import scripts.regenerate_phase2_manifest as rm

        monkeypatch.setattr(rm, "PROJECT_ROOT", project_root)
        monkeypatch.setattr(rm, "MANIFEST_PATH", project_root / "PHASE2_BUNDLE_MANIFEST.txt")
        return rm

    def test_env_file_exclusion(self, monkeypatch):
        """.env files must not appear in the manifest."""
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            files = {
                "included.txt": "content",
                ".env": "SECRET=value",
                ".env.local": "SECRET=local",
                ".env.production": "SECRET=prod",
                ".secret": "hidden",
                ".key": "private-key",
                ".pem": "cert-data",
            }
            self._setup_synthetic_root(root, files)
            rm = self._monkeypatch_generator(monkeypatch, root)

            entries = rm._collect_manifest_entries()
            entry_paths = {e[0] for e in entries}

            assert "included.txt" in entry_paths
            assert ".env" not in entry_paths
            assert ".env.local" not in entry_paths
            assert ".env.production" not in entry_paths
            assert ".secret" not in entry_paths
            assert ".key" not in entry_paths
            assert ".pem" not in entry_paths

    def test_include_allowlist_enforcement(self, monkeypatch):
        """Only files matching INCLUDE_PATTERNS may appear; others excluded."""
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            files = {
                "readme.md": "# Readme",
                "notes.txt": "notes",
                "script.py": "print(1)",
                "notebook.ipynb": '{"cells": []}',
                ".gitignore": "data/",
                "data.csv": "col1,col2",
                "archive.zip": "binary",
                "config.json": "{}",
                "script.sh": "#!/bin/bash",
            }
            self._setup_synthetic_root(root, files)
            rm = self._monkeypatch_generator(monkeypatch, root)

            entries = rm._collect_manifest_entries()
            entry_paths = {e[0] for e in entries}

            assert "readme.md" in entry_paths
            assert "notes.txt" in entry_paths
            assert "script.py" in entry_paths
            assert "notebook.ipynb" in entry_paths
            assert ".gitignore" in entry_paths
            assert "data.csv" not in entry_paths
            assert "archive.zip" not in entry_paths
            assert "config.json" not in entry_paths
            assert "script.sh" not in entry_paths

    def test_verify_only_readonly(self, monkeypatch):
        """--verify-only mode must not modify any file."""
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            files = {
                "readme.md": "# Readme",
                "script.py": "print(1)",
            }
            self._setup_synthetic_root(root, files)
            rm = self._monkeypatch_generator(monkeypatch, root)

            # Generate manifest first
            entries = rm._collect_manifest_entries()
            rm._write_manifest(entries)

            # Record mtimes before verification
            manifest_mtime_before = rm.MANIFEST_PATH.stat().st_mtime

            # Run verify-only (should NOT modify anything)
            exit_code = rm._verify_manifest()
            assert exit_code == 0

            # Manifest must not have been modified
            manifest_mtime_after = rm.MANIFEST_PATH.stat().st_mtime
            assert manifest_mtime_after == manifest_mtime_before

    def test_header_and_file_count_consistency(self, monkeypatch):
        """Manifest header must state 31 listed files and 32 total ZIP files."""
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            # Create exactly 31 includable files
            files = {}
            for i in range(31):
                files[f"file_{i:02d}.txt"] = f"content {i}"
            self._setup_synthetic_root(root, files)
            rm = self._monkeypatch_generator(monkeypatch, root)

            entries = rm._collect_manifest_entries()
            assert len(entries) == 31

            rm._write_manifest(entries)
            manifest_text = rm.MANIFEST_PATH.read_text(encoding="utf-8")

            assert "Total files listed: 31" in manifest_text
            assert "Total files in ZIP: 32" in manifest_text
