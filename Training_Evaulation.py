from sklearn.model_selection import GridSearchCV
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
import joblib

from load_data import df
from feature_extraction import vectorizer
from spam_preprocessing import preprocess_message

y = df["label"].apply(lambda x: 1 if x == "spam" else 0)

# Preprocess training text so the vectorizer sees the same format at inference time.
X = df["message"].map(preprocess_message)

# Build the pipeline by combining vectorization and classification
pipeline = Pipeline([
    ("vectorizer", vectorizer),
    ("classifier", MultinomialNB())
])

# Define the parameter grid for hyperparameter tuning
# Tune both model smoothing and some vectorizer settings.
param_grid = {
    "vectorizer__min_df": [1, 2],
    "vectorizer__max_df": [0.9, 0.95],
    "vectorizer__ngram_range": [(1, 2)],
    "classifier__alpha": [0.01, 0.05, 0.1, 0.2, 0.5, 1.0],
}

# Perform the grid search with 5-fold cross-validation and the F1-score as metric
grid_search = GridSearchCV(
    pipeline,
    param_grid,
    cv=5,
    scoring="f1"
)

# Fit the grid search on the full dataset
grid_search.fit(X, y)

# Extract the best model identified by the grid search
best_model = grid_search.best_estimator_
print("Best model parameters:", grid_search.best_params_)

# Save the trained pipeline so you can reuse it for new SMS predictions.
MODEL_FILENAME = "spam_detection_model.joblib"
PREPROCESSING_VERSION = 1
joblib.dump(best_model, MODEL_FILENAME)
joblib.dump({"preprocessing_version": PREPROCESSING_VERSION}, "spam_preprocessing_meta.joblib")
print(f"Model saved to {MODEL_FILENAME}")
