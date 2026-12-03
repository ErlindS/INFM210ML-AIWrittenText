"""TF-IDF-Merkmale für bereinigte Essaytexte."""

from sklearn.feature_extraction.text import TfidfVectorizer


def make_tfidf_vectorizer() -> TfidfVectorizer:
    """Erstellt einen untrainierten Vektorisierer für Zeichen-3–5-Gramme."""
    return TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
        lowercase=False,
        min_df=2,
    )
