"""Streamlit Community Cloud entry point for the frozen v1 release."""
import hashlib
import json
import runpy
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "best_pipeline.joblib"
URL = "https://github.com/Harshit-2118/ReviewSense-IMDB/releases/download/v1.0.0/best_pipeline.joblib"
SHA256 = "83abc9aa00cdac448b48728a4f29355bc788974dbd28308386982f68eca712f5"
SIZE = 62927152


def ensure_model():
    metadata = json.loads((MODEL.parent / "model_metadata.json").read_text(encoding="utf-8"))
    if metadata.get("artifact_sha256") != SHA256 or metadata.get("frozen") is not True:
        raise ValueError("Unexpected release metadata")
    if MODEL.is_file():
        # src.serve verifies the bytes against the pinned metadata before joblib loads them.
        return
    tmp = None
    try:
        digest = hashlib.sha256()
        with tempfile.NamedTemporaryFile(dir=MODEL.parent, delete=False) as out:
            tmp = Path(out.name)
            with urlopen(Request(URL, headers={"User-Agent": "ReviewSense/1.0"}), timeout=60) as response:
                while chunk := response.read(1024 * 1024):
                    if out.tell() + len(chunk) > SIZE:
                        raise ValueError("Oversized model")
                    out.write(chunk)
                    digest.update(chunk)
            if out.tell() != SIZE or digest.hexdigest() != SHA256:
                raise ValueError("Model integrity check failed")
        tmp.replace(MODEL)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    try:
        ensure_model()
    except (OSError, ValueError):
        import streamlit as st
        st.error("The verified model is unavailable. Please refresh to retry.")
        st.stop()
    runpy.run_path(str(ROOT / "src" / "app.py"), run_name="__main__")
