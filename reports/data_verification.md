# ReviewSense — Data Verification Report

**Date:** 2026-11-18
**Project:** ReviewSense — Movie Review Sentiment Analysis
**Phase:** 1 — Data Collection (Stage 1)
**Dataset:** Stanford IMDB Large Movie Review Dataset (ACL 2011)
**Mode:** verify-only

---

## 1. Dataset Source and Provenance

| Property | Value |
|----------|-------|
| **Original Source** | Stanford AI Lab: <https://ai.stanford.edu/~amaas/data/sentiment/> |
| **Archive Filename** | `aclImdb_v1.tar.gz` |
| **Expected Archive Size** | 84,125,825 bytes |
| **Expected SHA-256** | `c40f74a18d3b61f90feba1e17730e0d38e8b97c05fde7008942e91923d1658fe` |
| **Official Archive URL** | `https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz` |

> **Provenance:**
> Original dataset source: Stanford (ai.stanford.edu/~amaas/data/sentiment/).
> Immediate file delivery source: Z.ai project download.
> Hash comparison reference: Hugging Face mirror copy.
> Direct Stanford download: not established / not performed.
>
> The local archive SHA-256 matches the recorded reference hash for the Hugging Face mirror copy of the Stanford archive. This does not establish that the local file was downloaded directly from Stanford.

---

## 2. Archive Verification

| Property | Value |
|----------|-------|
| **Archive Path** | `data/raw/aclImdb_v1.tar.gz` |
| **Archive Exists** | Yes |
| **Size** | 84,125,825 bytes (expected 84,125,825) — MATCH |
| **SHA-256** | `c40f74a18d3b61f90feba1e17730e0d38e8b97c05fde7008942e91923d1658fe` — MATCH with expected `c40f74a18d3b61f90feba1e17730e0d38e8b97c05fde7008942e91923d1658fe` |
| **Status** | PASS — Archive verification passed |

SHA-256 is calculated incrementally (streaming, not loaded fully into memory).

---

## 3. Extracted Dataset Location

| Property | Value |
|----------|-------|
| **Extracted Root** | `data/raw/aclImdb` |
| **Dataset Directory Exists** | Yes |
| **Git Ignore Status** | `data/raw/` is ignored by `.gitignore` |

---

## 4. Directory Structure and File Counts

### Directory Existence

| Directory | Exists |
|-----------|--------|
| `train/pos` | Yes |
| `train/neg` | Yes |
| `train/unsup` | Yes |
| `test/pos` | Yes |
| `test/neg` | Yes |

### File Counts (expected vs actual)

| Directory | Expected | Actual | Status |
|-----------|----------|--------|--------|
| `train/pos` | 12,500 | 12,500 | Match |
| `train/neg` | 12,500 | 12,500 | Match |
| `train/unsup` | 50,000 | 50,000 | Match |
| `test/pos` | 12,500 | 12,500 | Match |
| `test/neg` | 12,500 | 12,500 | Match |

---

## 5. Training Split Loading

- Status: PASS — Training split loaded
- Training reviews loaded: 25,000 (expected 25,000)
- positive: 12,500 (expected 12,500)
- negative: 12,500 (expected 12,500)
- `load_training_split()` reads only `train/pos` and `train/neg`; it never reads `test/pos`, `test/neg`, or `train/unsup`.
- Labels use semantic values (`positive` / `negative`); ratings are parsed defensively from the `id_rating.txt` filename convention and unparseable ratings become `None`.

---

## 6. Test Split Structure Inspection (structure only)

- Status: PASS
- `test/pos`: 12,500 (expected 12,500) — Match
- `test/neg`: 12,500 (expected 12,500) — Match
- `train/unsup`: 50,000 (expected 50,000) — Match
- Policy: Test split inspected by directory and filename counts only; test review contents were not opened and test ratings were not parsed.

---

## 7. Verification Outcome (`verify_dataset`)

- Passed: True
- Training counts (from loaded data): train/pos 12,500, train/neg 12,500
- Test counts (from structure inspection): test/pos 12,500, test/neg 12,500, train/unsup 50,000
- Mismatches: none

---

## 8. Limitations and Caveats

| Limitation | Description |
|------------|-------------|
| **Provenance** | SHA-256 matches the Hugging Face mirror reference, not a direct Stanford download. |
| **Rating parsing** | Ratings parsed from filename convention `id_rating.txt` (assumption A-5). Unparseable ratings become `None`. |
| **Encoding** | Files read as UTF-8 with `errors="replace"` — corrupted bytes replaced with replacement character. |
| **Test split** | Test review contents remain completely unread until Phase 5 (guarded evaluation). |
| **Unlabeled data** | `train/unsup` (50,000 reviews) verified by count only; excluded from v1 per decision D-07. |
| **No EDA performed** | This report contains only structural verification — no exploratory data analysis. |
| **No model training** | Phase 1 completes at data verification. Model development begins in Phase 4. |

---

## 9. Verification Commands

The following commands produce this verification:

```bash
# Full download, extraction, and verification (idempotent)
python scripts/download_data.py

# Verify existing archive and dataset only
python scripts/download_data.py --verify-only
```

---

## 10. Conclusion

**Phase 1 Data Verification: PASSED**
All verification checks passed. Ready for Phase 2: Data Cleaning and Preprocessing.

