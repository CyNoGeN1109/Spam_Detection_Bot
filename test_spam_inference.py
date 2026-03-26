import joblib
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from spam_inference import SpamModel
from spam_preprocessing import preprocess_message


def test_preprocess_empty_and_none():
    assert preprocess_message("") == ""
    assert preprocess_message(None) == ""


def test_spam_model_predict_runs_and_outputs_probabilities(tmp_path):
    # Train a tiny dummy model on preprocessed text.
    X = [
        preprocess_message("WIN cash now!!!"),
        preprocess_message("Congratulations you won a prize"),
        preprocess_message("See you tomorrow for lunch"),
        preprocess_message("Are we still meeting up today?"),
    ]
    y = [1, 1, 0, 0]

    pipeline = Pipeline(
        [
            ("vectorizer", CountVectorizer(min_df=1)),
            ("classifier", MultinomialNB(alpha=1.0)),
        ]
    )
    pipeline.fit(X, y)

    model_path = tmp_path / "dummy_model.joblib"
    joblib.dump(pipeline, model_path)

    model = SpamModel(str(model_path))
    pred = model.predict("Win a brand new phone now!")

    assert pred.label in {"Spam", "Not-Spam"}
    assert 0.0 <= pred.spam_probability <= 1.0
    assert 0.0 <= pred.not_spam_probability <= 1.0

