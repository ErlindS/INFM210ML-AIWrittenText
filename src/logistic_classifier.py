"""Binäre Klassifikation auf numerischen Merkmalen."""

from sklearn.linear_model import LogisticRegression


def make_logistic_classifier() -> LogisticRegression:
    """Erstellt eine untrainierte logistische Regression mit L2-Regularisierung."""
    return LogisticRegression(C=1.0, l1_ratio=0.0, max_iter=1000)
