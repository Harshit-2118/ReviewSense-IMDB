"""Local LIME explanations for the served probability model."""
import html
import re
import numpy as np
from src.config import POSITIVE_LABEL, RANDOM_STATE


def lime_explain(text, pipeline, *, num_samples=200, top_k=8):
    from lime.lime_text import LimeTextExplainer
    classes = np.asarray(pipeline.classes_)
    positions = np.flatnonzero(classes == POSITIVE_LABEL)
    if len(positions) != 1:
        raise ValueError("The model must expose the positive class.")
    positive_index = int(positions[0])
    explainer = LimeTextExplainer(class_names=classes.tolist(), random_state=RANDOM_STATE)
    explanation = explainer.explain_instance(
        text, pipeline.predict_proba, labels=(positive_index,),
        num_features=top_k, num_samples=num_samples,
    )
    terms = explanation.as_list(label=positive_index)
    # LIME's default tokenizer treats differently cased words as separate terms.
    weights = {word: float(weight) for word, weight in terms}
    pieces = []
    for token in re.split(r"(\W+)", text):
        escaped = html.escape(token)
        weight = weights.get(token, 0)
        if weight:
            style = "rs-positive-word" if weight > 0 else "rs-negative-word"
            escaped = f'<span class="{style}">{escaped}</span>'
        pieces.append(escaped)
    return {
        "html": '<div class="rs-explanation">' + "".join(pieces) + "</div>",
        "terms": terms, "local_fit": float(explanation.score), "samples": num_samples,
    }
