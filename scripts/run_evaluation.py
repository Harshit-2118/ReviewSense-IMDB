"""Guarded Phase 5 evaluation and training-cache rehearsal."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import pandas as pd
from src import config, data
from src.evaluate import evaluate_reviews, write_evaluation

# The authorized evaluation retry completed. Further evaluation needs approval.
PRIMARY_EVALUATION_APPROVED = False
REPORTS = ROOT / "reports"
HISTORY = REPORTS / "evaluation_history.jsonl"
LOCK = REPORTS / ".evaluation.lock"
RECOVERY_LOCK = REPORTS / ".evaluation.recovery.lock"
EXPORTS = ROOT / "data" / "interim"
REHEARSALS = REPORTS / "rehearsals"


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def payload(run_id, **extra):
    return {
        "run_id": run_id, "pid": os.getpid(), "hostname": socket.gethostname(),
        "started_at": now(), **extra,
    }


def acquire(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(contents, sort_keys=True).encode("utf-8")
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        raise RuntimeError(f"Coordination lock blocks this operation: {path}") from None
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return encoded


def release(path, expected):
    if path.read_bytes() != expected:
        raise RuntimeError("Coordination lock changed; refusing removal.")
    path.unlink()


def append_history(record):
    HISTORY.parent.mkdir(parents=True, exist_ok=True)
    with HISTORY.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(record, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def read_history():
    if not HISTORY.exists():
        return []
    records = [json.loads(line) for line in HISTORY.read_text(encoding="utf-8").splitlines()]
    for record in records:
        if not isinstance(record, dict) or record.get("status") not in {
            "started", "completed", "failed", "lock_recovered",
        } or not record.get("run_id"):
            raise ValueError("Evaluation history is malformed; manual investigation required.")
    return records


def process_alive(pid, hostname):
    if hostname != socket.gethostname():
        return False
    if pid == os.getpid():
        return True
    if os.name == "nt":
        try:
            output = subprocess.check_output(
                ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
                text=True, stderr=subprocess.PIPE, timeout=10,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
        except (OSError, subprocess.SubprocessError) as error:
            raise RuntimeError("Process liveness is unavailable; lock remains protected.") from error
        return any(len(row) > 1 and row[1] == str(pid) for row in csv.reader(io.StringIO(output)))
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def lock_state(raw):
    try:
        info = json.loads(raw)
        if (
            not isinstance(info, dict)
            or type(info.get("pid")) is not int or info["pid"] <= 0
            or not all(isinstance(info.get(k), str) and info[k] for k in
                       ("hostname", "run_id", "started_at"))
        ):
            raise ValueError("Malformed lock")
    except (ValueError, TypeError, UnicodeError):
        return "unreadable", None
    state = "active" if process_alive(info["pid"], info["hostname"]) else "stale"
    return state, info


def recover_lock(reason):
    if not reason.strip():
        raise ValueError("Lock recovery requires a reason.")
    run_id = uuid.uuid4().hex
    owned = acquire(RECOVERY_LOCK, payload(run_id, reason=reason))
    try:
        raw = LOCK.read_bytes()
        state, info = lock_state(raw)
        if state == "active":
            raise RuntimeError("Active evaluation lock cannot be recovered.")
        if LOCK.read_bytes() != raw:
            raise RuntimeError("Evaluation lock changed during recovery.")
        append_history({
            "status": "lock_recovered", "run_id": run_id, "timestamp": now(),
            "reason": reason, "classification": state, "old_lock": info,
            "old_lock_sha256": hashlib.sha256(raw).hexdigest(),
            "old_lock_payload": raw.decode("utf-8", errors="replace"),
        })
        release(LOCK, raw)
    finally:
        release(RECOVERY_LOCK, owned)


def verified_model():
    # Read the binary once, then hash and deserialize those exact bytes.
    metadata = json.loads(config.CANONICAL_MODEL_METADATA_PATH.read_text(encoding="utf-8"))
    if metadata.get("frozen") is not True or not metadata.get("frozen_at"):
        raise PermissionError("Evaluation requires a frozen canonical champion.")
    if metadata.get("scoring_convention", {}).get("verified") is not True:
        raise ValueError("Canonical metadata lacks verified positive-class scoring.")
    binary = config.CANONICAL_MODEL_ARTIFACT_PATH.read_bytes()
    digest = hashlib.sha256(binary).hexdigest()
    if digest != metadata.get("artifact_sha256"):
        raise ValueError("Canonical artifact SHA-256 differs from metadata.")
    return joblib.load(io.BytesIO(binary)), digest


def load_test_reviews():
    """Called only after approval, model verification and durable started log."""
    rows = []
    for folder, label in (("neg", "negative"), ("pos", "positive")):
        files = sorted((config.TEST_DIR / folder).glob("*.txt"))
        if len(files) != config.EXPECTED_FILE_COUNTS["test/" + folder]:
            raise ValueError(f"Unexpected official test count in {folder}.")
        for path in files:
            rating = data._parse_rating_from_filename(path.name)
            if rating is None:
                raise ValueError(f"Invalid rating filename: {path.name}")
            rows.append({
                "review": path.read_text(encoding="utf-8"), "label": label,
                "rating": rating, "file": folder + "/" + path.name,
            })
    return pd.DataFrame(rows)


def publish_results(result, run_id, digest, scope, report_path, export_path):
    """Publish a complete output set, rolling back files on publication errors."""
    destinations = {
        "report.md": report_path,
        "evaluation_outputs.csv.gz": export_path,
        "confusion_matrix.png": REPORTS / "figures" / run_id / "confusion_matrix.png",
        "roc_curve.png": REPORTS / "figures" / run_id / "roc_curve.png",
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    created = []
    try:
        with tempfile.TemporaryDirectory(dir=REPORTS) as temporary:
            stage = Path(temporary)
            write_evaluation(result, stage, run_id=run_id, artifact_hash=digest, scope=scope)
            report = (stage / "report.md").read_text(encoding="utf-8")
            report = report.replace(
                "(confusion_matrix.png)", f"(figures/{run_id}/confusion_matrix.png)"
            ).replace("(roc_curve.png)", f"(figures/{run_id}/roc_curve.png)")
            (stage / "report.md").write_text(report, encoding="utf-8")
            for name, target in destinations.items():
                target.parent.mkdir(parents=True, exist_ok=True)
                os.link(stage / name, target)
                created.append(target)
    except BaseException:
        for path in reversed(created):
            path.unlink(missing_ok=True)
        raise


def evaluate_once(load_frame, load_training, *, force=False, reason="", change_control=None):
    """Guard orchestration. Callers supply loaders to support isolated tests."""
    if force and (not reason.strip() or change_control is None):
        raise ValueError("An exception requires a reason and change-control record.")
    if RECOVERY_LOCK.exists():
        raise RuntimeError("Evaluation lock recovery is in progress.")
    run_id = uuid.uuid4().hex
    if LOCK.exists():
        state, info = lock_state(LOCK.read_bytes())
        raise RuntimeError(f"Evaluation lock is {state}; explicit recovery required. {info}")
    owned = acquire(LOCK, payload(run_id))
    attempted = False
    terminal = False
    try:
        if RECOVERY_LOCK.exists():
            raise RuntimeError("Evaluation lock recovery is in progress.")
        history = read_history()
        prior = [r for r in history if r["status"] in {"started", "completed", "failed"}]
        if prior and not force:
            raise PermissionError("Any prior evaluation attempt requires --force and --reason.")
        control = None
        if force:
            control = {"path": str(change_control), "sha256": sha256(change_control)}
        model, digest = verified_model()
        completed = sum(r["status"] == "completed" for r in history)
        name = "evaluation_report.md" if completed == 0 else f"evaluation_report_run{completed+1:02d}.md"
        report_path = REPORTS / name
        export_path = EXPORTS / (
            "evaluation_outputs.csv.gz" if completed == 0 else f"evaluation_outputs_{run_id}.csv.gz"
        )
        if report_path.exists() or export_path.exists():
            raise FileExistsError("Evaluation outputs already exist; investigate before retrying.")
        common = {
            "run_id": run_id, "artifact_sha256": digest,
            "trigger": "exception" if force else "primary", "reason": reason,
            "change_control": control, "report_path": str(report_path),
        }
        attempted = True
        append_history({**common, "status": "started", "timestamp": now()})
        try:
            frame = load_frame()
            training = load_training()
            result = evaluate_reviews(model, frame, training["review"])
            publish_results(
                result, run_id, digest, "authorized exception" if force else "primary",
                report_path, export_path,
            )
        except BaseException as error:
            append_history({
                **common, "status": "failed", "timestamp": now(),
                "error": f"{type(error).__name__}: {error}",
            })
            terminal = True
            raise
        append_history({**common, "status": "completed", "timestamp": now()})
        terminal = True
        return report_path
    finally:
        # A logging failure retains the lock for explicit investigation.
        if terminal or not attempted:
            release(LOCK, owned)


def rehearse(sample_per_class=100):
    model, digest = verified_model()
    training = data.from_processed_cache()
    groups = [
        training[training["label"] == label].sample(
            n=sample_per_class, random_state=config.RANDOM_STATE,
        ) for label in config.CLASS_LABELS
    ]
    frame = pd.concat(groups, ignore_index=True)
    run_id = "rehearsal_" + uuid.uuid4().hex
    directory = REHEARSALS / run_id
    directory.mkdir(parents=True)
    result = evaluate_reviews(model, frame, training["review"])
    write_evaluation(
        result, directory, run_id=run_id, artifact_hash=digest,
        scope="training-cache rehearsal",
    )
    return directory


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["test", "rehearsal"], default="test")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--reason", default="")
    parser.add_argument("--change-control", type=Path)
    parser.add_argument("--recover-lock", action="store_true")
    args = parser.parse_args(argv)
    if args.recover_lock:
        if args.force or args.dataset != "test" or args.change_control:
            parser.error("Recovery is a separate operation.")
        if not args.reason.strip():
            parser.error("--recover-lock requires --reason.")
        recover_lock(args.reason)
        print("Lock recovery recorded. Evaluation was not run.")
        return 0
    if args.dataset == "rehearsal":
        if args.force or args.reason or args.change_control:
            parser.error("Rehearsal does not accept evaluation exception arguments.")
        print("Training-cache rehearsal outputs:", rehearse())
        return 0
    if args.force != bool(args.reason.strip()) or (args.change_control is not None) != args.force:
        parser.error("--force requires --reason and --change-control.")
    if not PRIMARY_EVALUATION_APPROVED:
        raise PermissionError("Primary evaluation is awaiting explicit user approval.")
    print("Evaluation report:", evaluate_once(
        load_test_reviews, data.from_processed_cache, force=args.force,
        reason=args.reason, change_control=args.change_control,
    ))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"ERROR: {type(error).__name__}: {error}", file=sys.stderr)
        raise SystemExit(2)
