from sklearn.feature_extraction.text import CountVectorizer
from load_data import df

# Initialize CountVectorizer with bigrams, min_df, and max_df.
# We include single-character tokens (e.g., "u") by relaxing the token_pattern.
vectorizer = CountVectorizer(
    min_df=1,
    max_df=0.9,
    ngram_range=(1, 2),
    token_pattern=r"(?u)\b\w+\b",
)

# Labels (target variable)
y = df["label"].apply(lambda x: 1 if x == "spam" else 0)  # Converting labels to 1 and 0


if __name__ == "__main__":
    # Only compute X when running this file directly (not on import).
    X = vectorizer.fit_transform(df["message"])
    print("Vectorized feature matrix shape:", X.shape)