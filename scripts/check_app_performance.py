"""Measure serving on authored inputs; never train or open the official dataset."""
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_probe():
    started = time.perf_counter()
    from src.serve import load_verified_model
    imports = time.perf_counter() - started
    started = time.perf_counter()
    _, _, digest = load_verified_model(ROOT / "models")
    loading = time.perf_counter() - started
    return dict(imports_seconds=imports, verified_load_seconds=loading,
                combined_seconds=imports + loading, artifact_sha256=digest)


def summary(values):
    return {"runs": len(values), "median_seconds": statistics.median(values), "max_seconds": max(values)}


def main():
    from src.serve import load_verified_model, predict_review
    from src.explain import lime_explain
    from src.evaluate import positive_class_scores
    from streamlit.testing.v1 import AppTest

    protected = [ROOT / "models/best_pipeline.joblib", ROOT / "models/model_metadata.json",
                 ROOT / "scripts/run_evaluation.py", ROOT / "reports/evaluation_history.jsonl",
                 ROOT / "reports/evaluation_report.md"]
    hashes = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
    assert "PRIMARY_EVALUATION_APPROVED = False" in protected[2].read_text(encoding="utf-8")
    cold = []
    for _ in range(3):
        started = time.perf_counter()
        result = subprocess.run([sys.executable, "-B", __file__, "--load-probe"], cwd=ROOT,
                                capture_output=True, text=True, check=True)
        wall = time.perf_counter() - started
        measurement = json.loads(result.stdout.strip().splitlines()[-1])
        measurement["process_wall_seconds"] = wall
        cold.append(measurement)
        print("Fresh-process load:", round(measurement["combined_seconds"], 3), flush=True)
    model, metadata, digest = load_verified_model(ROOT / "models")
    assert metadata["frozen"] and digest == hashes["models/best_pipeline.joblib"]
    paragraph = ("The film combines thoughtful direction with convincing performances, clear dialogue, "
                 "a memorable score and patient pacing. Some scenes feel slow, but the characters "
                 "and the final act make the story worth watching. ")
    cases = {
        "positive": "Wonderful performances and an ending that stayed with me. Absolutely worth watching.",
        "negative": "A dull story with lifeless characters and a disappointing ending.",
        "short": "great",
        "html": "<p>NOT bad &amp; surprisingly good!</p>",
        "emoji_with_words": "Great movie!!! Amazing performances 🎬 👍",
        "non_english": "यह फिल्म बहुत अच्छी है",
        "lime_boundary_2000": (paragraph * 15)[:2000],
        "prediction_boundary_10000": (paragraph * 60)[:10000],
        "overlong": paragraph * 60,
    }
    predictions, explanations = {}, {}
    for name, text in cases.items():
        timings = []
        for _ in range(5):
            started = time.perf_counter()
            result = predict_review(model, text)
            timings.append(time.perf_counter() - started)
        used = text[:10000]
        assert result["label"] == str(model.predict([used])[0])
        assert abs(result["positive_probability"] - float(positive_class_scores(model, [used])[0])) < 1e-12
        predictions[name] = {**summary(timings), "input_characters": len(text),
                             "label": result["label"], "direct_artifact_agreement": True,
                             "truncated": result["truncated"]}
    # First call includes the lazy LIME import; subsequent calls are warm.
    for name in ("positive", "negative", "lime_boundary_2000"):
        timings = []
        for _ in range(3):
            started = time.perf_counter()
            result = lime_explain(cases[name], model)
            timings.append(time.perf_counter() - started)
        explanations[name] = {**summary(timings), "all_seconds": timings,
                              "last_local_fit": result["local_fit"], "samples": result["samples"]}
    # Exercise the real Streamlit cache and complete script reruns, not a substitute cache.
    os.environ.pop("REVIEWSENSE_MODEL_DIR", None)
    started = time.perf_counter()
    app = AppTest.from_file(str(ROOT / "src/app.py")).run(timeout=60)
    first_render = time.perf_counter() - started
    assert not app.exception, app.exception
    reruns = []
    for _ in range(5):
        started = time.perf_counter()
        app.run(timeout=30)
        reruns.append(time.perf_counter() - started)
        assert not app.exception, app.exception
    for p in protected:
        assert hashlib.sha256(p.read_bytes()).hexdigest() == hashes[p.relative_to(ROOT).as_posix()]
    report = {
        "scope": "Authored inputs only; no training or official test access; OS disk cache not flushed",
        "artifact_sha256": digest, "protected_hashes_before_and_after": hashes,
        "python": sys.version, "cold_process_loads": cold,
        "prediction": predictions, "lime": explanations,
        "first_apptest_render_seconds": first_render, "cached_apptest_reruns": summary(reruns),
        "budgets_seconds": {"model_load": 5, "prediction": 2, "lime": 10},
        "targets_met": {
            "all_fresh_verified_loads": all(m["verified_load_seconds"] <= 5 for m in cold),
            "all_fresh_combined_loads": all(m["combined_seconds"] <= 5 for m in cold),
            "cached_app_reruns": max(reruns) <= 5,
            "all_predictions": all(v["max_seconds"] <= 2 for v in predictions.values()),
            "all_lime": all(v["max_seconds"] <= 10 for v in explanations.values()),
        },
    }
    destination = ROOT / "reports/app_performance.json"
    destination.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report["targets_met"], indent=2), flush=True)
    print("Wrote", destination, flush=True)


if __name__ == "__main__":
    if "--load-probe" in sys.argv:
        print(json.dumps(load_probe()))
    else:
        main()
