"""ReviewSense Film journal Streamlit application."""
import html
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st
from src import config
from src.explain import lime_explain
from src.effects import sentiment_effect
from src.model_details import render_model_details
from src.serve import load_verified_model, predict_review

st.set_page_config(page_title="ReviewSense / Sentiment journal", page_icon="🎞", layout="wide")
st.markdown("""
<style>
.stApp{background:#101010;color:#f1f1ed;font-family:monospace}
[data-testid="stMainBlockContainer"]{max-width:1120px;padding-top:2.2rem}
h1,h2,h3,p,label,button,textarea,[data-testid="stMetricValue"]{font-family:monospace!important}
h1{font-size:clamp(32px,6vw,70px)!important;letter-spacing:-3px;font-weight:700!important}
.rs-masthead{display:flex;justify-content:space-between;gap:14px;flex-wrap:wrap;border-bottom:1px solid #666;padding:8px 0 20px;font-size:12px;letter-spacing:1px}
.rs-band{border-bottom:1px solid #666;padding-bottom:18px;margin-bottom:26px;font-size:12px;color:#bbb}
textarea{background:#191919!important;color:#f1f1ed!important;border-radius:0!important}
button{border-radius:0!important}
button[kind="primary"]{background:#f1f1ed!important;color:#101010!important;border:1px solid #f1f1ed!important}
[data-testid="stMetric"]{border-bottom:1px dashed #666;padding-bottom:16px}
.rs-verdict{border-top:1px solid #888;border-bottom:1px solid #888;padding:16px 0;font-size:29px;font-weight:700}
.rs-explanation{white-space:pre-wrap;line-height:2.1;background:#191919;padding:18px;overflow-wrap:anywhere}
.rs-positive-word{background:#f1f1ed;color:#101010;padding:2px}
.rs-negative-word{text-decoration:underline dashed;text-underline-offset:5px}
.rs-caption{font-size:11px;color:#aaa;margin:15px 0}
[data-testid="stAlert"]{border-radius:0}
.stApp table{width:100%;table-layout:fixed}
.stApp th,.stApp td{overflow-wrap:anywhere;font-size:13px;padding:.45rem .35rem}
.stApp td:not(:first-child){white-space:nowrap}
</style>
""", unsafe_allow_html=True)
st.markdown('<div class="rs-masthead"><b>RS / THE SENTIMENT JOURNAL</b><span>CINEMA × MACHINE LEARNING</span></div>', unsafe_allow_html=True)
st.title("REVIEW SENSE_")
st.markdown('<div class="rs-band">WORDS IN. A POINT OF VIEW OUT.</div>', unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def cached_model(directory, artifact_stamp, metadata_stamp):
    return load_verified_model(directory)


directory = Path(os.environ.get("REVIEWSENSE_MODEL_DIR", str(config.MODELS_DIR))).expanduser()
if not directory.is_absolute():
    directory = ROOT / directory
directory = directory.resolve()
try:
    artifact = directory / config.MODEL_ARTIFACT_FILENAME
    metadata_path = directory / config.MODEL_METADATA_FILENAME
    a, m = artifact.stat(), metadata_path.stat()
    model, metadata, fingerprint = cached_model(
        str(directory), (a.st_mtime_ns, a.st_ctime_ns, a.st_size),
        (m.st_mtime_ns, m.st_ctime_ns, m.st_size),
    )
except (OSError, ValueError, TypeError) as error:
    st.error(f"Model startup failed. {error}")
    st.info("See README section 9 for champion retrieval or set REVIEWSENSE_MODEL_DIR to a complete rehearsal model directory.")
    st.stop()

rehearsal = directory != config.MODELS_DIR.resolve()
if rehearsal:
    st.warning("REHEARSAL MODEL / " + str(directory))
examples = {
    "[ + EXAMPLE ]": "Wonderful performances and an ending that stayed with me. A little slow, but absolutely worth watching.",
    "[ − EXAMPLE ]": "A dull story with lifeless characters. Even the strong cast could not save this disappointing film.",
}


def use_example(text):
    st.session_state["review_text"] = text
    st.session_state.pop("prediction", None)
    st.session_state.pop("explanation", None)


left, right = st.columns([2.4, 1], gap="large")
with right:
    st.caption("THE MODEL")
    st.subheader(metadata.get("champion", {}).get("family", metadata.get("model_name", "Sentiment model")))
    st.caption("SIGMOID CALIBRATION" if metadata.get("calibration") else "NATIVE PROBABILITIES")
    report_path = ROOT / "reports/evaluation_report.md"
    if not rehearsal and report_path.is_file():
        report = report_path.read_text(encoding="utf-8")
        values = dict(re.findall(r"^\| ([a-z0-9_]+) \| ([0-9.]+) \|$", report, re.M))
        if fingerprint in report and {"accuracy", "f1_positive", "roc_auc"} <= values.keys():
            st.metric("TEST ACCURACY", f'{float(values["accuracy"])*100:.3f}%')
            st.metric("POSITIVE F1", f'{float(values["f1_positive"]):.5f}')
            st.metric("ROC-AUC", f'{float(values["roc_auc"]):.5f}')
            st.caption("25,000 test reviews. One completed authorized retry; interrupted attempt and recovery preserved.")
    with st.expander("[ + ] VERIFIED FINGERPRINT"):
        st.code(fingerprint, language=None)
        st.caption(str(directory))
        st.caption("FROZEN CHAMPION" if metadata.get("frozen") else "REHEARSAL ARTIFACT")

with left:
    st.caption("THE REVIEW")
    st.text_area("Movie review", key="review_text", height=210, placeholder="What did you think of the film?")
    actions = st.columns([1, 1, 1.4])
    for column, (label, text) in zip(actions[:2], examples.items()):
        column.button(label, on_click=use_example, args=(text,), use_container_width=True)
    submitted = actions[2].button("READ THE SENTIMENT ↗", type="primary", use_container_width=True)
    text = st.session_state.get("review_text", "")
    if submitted:
        st.session_state.pop("prediction", None)
        st.session_state.pop("explanation", None)
        try:
            started = time.perf_counter()
            prediction = predict_review(model, text)
            prediction.update({"source": text, "fingerprint": fingerprint, "seconds": time.perf_counter()-started})
            st.session_state["prediction"] = prediction
        except ValueError as error:
            st.error(str(error))
    result = st.session_state.get("prediction")
    if result and (result["source"] != text or result["fingerprint"] != fingerprint):
        st.session_state.pop("explanation", None)
        result = None
        st.caption("Review edited. Analyse again to update the result.")
    if result:
        label = result["label"]
        paused = st.checkbox("Pause visual effects", key="pause_visual_effects")
        st.markdown(sentiment_effect(label, paused=paused), unsafe_allow_html=True)
        st.markdown(f'<div class="rs-verdict">[{"+" if label == "positive" else "−"}] {label.upper()}</div>', unsafe_allow_html=True)
        st.metric("MODEL PROBABILITY / PREDICTED CLASS", f'{result["model_probability"]*100:.1f}%')
        st.caption(f'Positive probability {result["positive_probability"]:.4f} · Prediction {result["seconds"]:.2f}s')
        st.caption("English movie reviews. Model probabilities express model confidence and can be wrong.")
        if result["short"]:
            st.info("This review has fewer than five words. Short wording gives limited context.")
        if result["truncated"]:
            st.info("Prediction uses the first 10,000 characters of this review.")
        st.subheader("Words behind the verdict")
        st.caption("LIME approximates local changes in positive-class probability. Inverse text supports positive sentiment; dashed underlining supports negative sentiment.")
        if len(result["text"]) > 2000:
            st.info("Use a review of up to 2,000 characters for the interactive LIME explanation.")
        elif st.button("[ + ] EXPLAIN THIS REVIEW"):
            st.session_state.pop("explanation", None)
            try:
                with st.spinner("Fitting the local LIME explanation…"):
                    started = time.perf_counter()
                    explanation = lime_explain(result["text"], model)
                    explanation["seconds"] = time.perf_counter()-started
                    st.session_state["explanation"] = explanation
            except Exception:
                st.warning("The local explanation is unavailable. The prediction above is available.")
        explanation = st.session_state.get("explanation")
        if explanation:
            st.markdown(explanation["html"], unsafe_allow_html=True)
            st.caption(f'Local surrogate R² {explanation["local_fit"]:.3f} · {explanation["samples"]} perturbations · {explanation["seconds"]:.2f}s')
            with st.expander("[ + ] WORD CONTRIBUTIONS"):
                rows = "".join(
                    f"<tr><td>{html.escape(word)}</td><td>{weight:+.4f}</td></tr>"
                    for word, weight in explanation["terms"]
                )
                st.markdown(
                    "<table><thead><tr><th>Word</th><th>Positive contribution</th></tr></thead>"
                    f"<tbody>{rows}</tbody></table>", unsafe_allow_html=True,
                )
    else:
        st.caption("Your prediction and explanation appear here after analysis.")

render_model_details(metadata, rehearsal=rehearsal, review=text)
serving_label = "REHEARSAL MODEL" if rehearsal else "FROZEN MODEL"
st.markdown(f'<div class="rs-caption">REVIEW SENSE / {serving_label} / LOCAL INFERENCE</div>', unsafe_allow_html=True)
