import os

import joblib
from sklearn.model_selection import GridSearchCV
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from feature_extraction import vectorizer
from load_data import df
from spam_preprocessing import preprocess_message


MODEL_FILENAME = "spam_detection_model.joblib"
PREPROCESSING_VERSION = 1
META_FILENAME = "spam_preprocessing_meta.joblib"


def train_and_save_model():
    y = df["label"].apply(lambda x: 1 if x == "spam" else 0)
    X = df["message"].map(preprocess_message)

    pipeline = Pipeline(
        [
            ("vectorizer", vectorizer),
            ("classifier", MultinomialNB()),
        ]
    )

    param_grid = {"classifier__alpha": [0.01, 0.1, 0.15, 0.2, 0.25, 0.5, 0.75, 1.0]}

    grid_search = GridSearchCV(
        pipeline,
        param_grid,
        cv=5,
        scoring="f1",
    )

    grid_search.fit(X, y)
    best_model = grid_search.best_estimator_

    joblib.dump(best_model, MODEL_FILENAME)
    joblib.dump({"preprocessing_version": PREPROCESSING_VERSION}, META_FILENAME)
    print(f"Model trained and saved to {MODEL_FILENAME}")
    return best_model


def load_or_train_model():
    if not os.path.exists(MODEL_FILENAME):
        return train_and_save_model()

    # Portal expects a raw pipeline in `spam_detection_model.joblib`.
    model = joblib.load(MODEL_FILENAME)

    # Optional consistency check for our own runs.
    if os.path.exists(META_FILENAME):
        try:
            meta = joblib.load(META_FILENAME)
            if not isinstance(meta, dict) or meta.get("preprocessing_version") != PREPROCESSING_VERSION:
                return train_and_save_model()
        except Exception:
            # If meta can't be loaded, it's safer to retrain.
            return train_and_save_model()

    return model


def main():
    # Example SMS messages for evaluation
    new_messages = [
        "Congratulations! You've won a $1000 Walmart gift card. Go to http://bit.ly/1234 to claim now.",
        "Hey, are we still meeting up for lunch today?",
        "Urgent! Your account has been compromised. Verify your details here: www.fakebank.com/verify",
        "Reminder: Your appointment is scheduled for tomorrow at 10am.",
        "FREE entry in a weekly competition to win an iPad. Just text WIN to 80085 now!",
    ]

    model = load_or_train_model()

    # Preprocess and vectorize messages (vectorization happens inside the pipeline).
    processed_messages = [preprocess_message(msg) for msg in new_messages]

    predictions = model.predict(processed_messages)
    prediction_probabilities = model.predict_proba(processed_messages)

    # Display predictions and probabilities for each evaluated message
    for i, msg in enumerate(new_messages):
        prediction = "Spam" if predictions[i] == 1 else "Not-Spam"
        spam_probability = prediction_probabilities[i][1]  # Probability of being spam
        ham_probability = prediction_probabilities[i][0]  # Probability of being not spam

        print(f"Message: {msg}")
        print(f"Prediction: {prediction}")
        print(f"Spam Probability: {spam_probability:.2f}")
        print(f"Not-Spam Probability: {ham_probability:.2f}")
        print("-" * 50)


if __name__ == "__main__":
    main()

