from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import joblib
from sklearn.base import BaseEstimator

from spam_preprocessing import preprocess_message


def _label_from_model_output(pred: int) -> str:
    # Training: 1 => spam, 0 => not spam
    return "Spam" if int(pred) == 1 else "Not-Spam"


@dataclass(frozen=True)
class Prediction:
    label: str
    spam_probability: float
    not_spam_probability: float


class SpamModel:
    """
    Loads a scikit-learn pipeline from a joblib file and runs preprocessing + inference.

    Note: joblib may use pickle internally. Only load models you trust.
    """

    def __init__(self, model_path: str) -> None:
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")

        payload: Any = joblib.load(model_path)
        # We expect a raw scikit-learn pipeline (as saved in Training_Evaulation.py),
        # but accept a legacy wrapper dict for backwards compatibility.
        if isinstance(payload, dict) and "model" in payload:
            payload = payload["model"]
        self.model: BaseEstimator = payload

    def predict(self, message: str) -> Prediction:
        processed = preprocess_message(message)

        pred = self.model.predict([processed])[0]
        probs = None
        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba([processed])[0]

        # Expect 2 columns: [not_spam(0), spam(1)]
        if probs is None:
            spam_p = float("nan")
            not_spam_p = float("nan")
        else:
            spam_p = float(probs[1])
            not_spam_p = float(probs[0])

        return Prediction(
            label=_label_from_model_output(int(pred)),
            spam_probability=spam_p,
            not_spam_probability=not_spam_p,
        )


def get_default_model_path() -> str:
    return os.environ.get("MODEL_PATH", "spam_detection_model.joblib")

