import re

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import wordpunct_tokenize

# Small fallback set so the script can run even if NLTK stopwords aren't downloaded.
FALLBACK_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "he",
    "in",
    "is",
    "it",
    "its",
    "of",
    "on",
    "that",
    "the",
    "to",
    "was",
    "were",
    "will",
    "with",
    "i",
    "you",
    "your",
    "me",
    "my",
    "we",
    "our",
    "they",
    "them",
    "this",
    "those",
    "these",
    "or",
    "if",
    "but",
    "not",
}

try:
    STOP_WORDS = set(stopwords.words("english"))
except LookupError:
    STOP_WORDS = FALLBACK_STOPWORDS

STEMMER = PorterStemmer()


def preprocess_message(message: str) -> str:
    """
    Mirrors the steps used in `preprocessing_data.py`, but as a reusable function.
    Produces a single whitespace-separated string ready for CountVectorizer.
    """
    if message is None:
        return ""

    message = str(message).lower()
    # Keep only letters and whitespace, plus '$' and '!' as in your existing pipeline.
    message = re.sub(r"[^a-z\s$!]", "", message)

    tokens = wordpunct_tokenize(message)
    tokens = [word for word in tokens if word and word not in STOP_WORDS]
    tokens = [STEMMER.stem(word) for word in tokens]
    return " ".join(tokens)

