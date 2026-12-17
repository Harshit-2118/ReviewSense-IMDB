def test_core_dependencies_import():
    import joblib
    import matplotlib
    import numpy
    import pandas
    import sklearn
    import streamlit

    from lime.lime_text import LimeTextExplainer

    assert numpy.__version__ == "1.26.4"
    assert pandas.__version__ == "2.2.3"
    assert sklearn.__version__ == "1.5.2"


def test_nltk_stopwords_available():
    from nltk.corpus import stopwords

    words = stopwords.words("english")

    assert len(words) > 0
    assert "the" in words