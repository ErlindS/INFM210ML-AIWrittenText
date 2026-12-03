# %% [markdown]
# # AI Lab – Week 2: TF-IDF-Baseline
#
# **Gruppe GlEr** · *Can we detect AI-written text?*
#
# Wir vergleichen einen Detektor für menschliche und KI-generierte Essays auf dem
# Random-Split und den Leave-One-Generator-Out-Folds (LOGO).
# Die Baseline kombiniert TF-IDF auf Zeichen-3–5-Grammen mit logistischer Regression.

# %%
import sys
from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder

location = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
root = next(
    parent for parent in (location, *location.parents)
    if (parent / "src" / "data_utils.py").is_file()
)
sys.path.insert(0, str(root))

from src.data_utils import SEED, get_fold, load_splits
from src.logistic_classifier import make_logistic_classifier
from src.metrics import bootstrap_auc_ci, choose_threshold, evaluate
from src.tfidf import make_tfidf_vectorizer

RESULTS = root / "results" / "week2"

# %% [markdown]
# ## Modelle und Referenzen
#
# Das Vokabular, die TF-IDF-Gewichte und die Regressionskoeffizienten stammen aus
# den Trainingsessays des jeweiligen Splits. Auf der Validierungsmenge bestimmen
# wir die F1-Schwelle. Alle berichteten Metriken beziehen sich auf die Testmenge.

# %%
def fit_and_score(train, val, test):
    vectorizer = make_tfidf_vectorizer()
    classifier = make_logistic_classifier()
    classifier.fit(vectorizer.fit_transform(train["text"]), train["label"])

    val_scores = classifier.predict_proba(vectorizer.transform(val["text"]))[:, 1]
    test_scores = classifier.predict_proba(vectorizer.transform(test["text"]))[:, 1]
    threshold = choose_threshold(val["label"], val_scores)
    return test_scores, threshold


def score_shortcuts(train, test) -> dict[str, float]:
    length_model = HistGradientBoostingClassifier(max_depth=3, random_state=SEED)
    length_model.fit(train[["n_words"]], train["label"])
    length_scores = length_model.predict_proba(test[["n_words"]])[:, 1]

    prompt_encoder = OneHotEncoder(handle_unknown="ignore")
    prompt_model = make_logistic_classifier()
    prompt_model.fit(prompt_encoder.fit_transform(train[["prompt_name"]]), train["label"])
    prompt_scores = prompt_model.predict_proba(
        prompt_encoder.transform(test[["prompt_name"]])
    )[:, 1]

    return {
        "length_roc_auc": roc_auc_score(test["label"], length_scores),
        "prompt_roc_auc": roc_auc_score(test["label"], prompt_scores),
    }

# %% [markdown]
# ## Auswertung und gepaarter Vergleich
#
# Für jede zurückgehaltene Familie vergleichen wir das Random- und das LOGO-Modell
# auf denselben Essays. Ein positiver Wert von `auc_drop` bedeutet, dass die
# ROC-AUC beim Wechsel zum LOGO-Modell sinkt.

# %%
def evaluate_baseline(essays: pd.DataFrame) -> dict[str, pd.DataFrame]:
    required = {"essay_id", "text", "label", "prompt_name", "random"}
    missing = required.difference(essays.columns)
    if missing:
        raise ValueError(f"Fehlende Spalten: {', '.join(sorted(missing))}")
    if essays["essay_id"].isna().any() or not essays["essay_id"].is_unique:
        raise ValueError("essay_id muss für jeden Essay vorhanden und eindeutig sein.")

    logo_folds = sorted(
        column for column in essays.columns
        if isinstance(column, str) and column.startswith("logo_")
    )
    if not logo_folds:
        raise ValueError("Mindestens eine LOGO-Spalte (logo_*) ist erforderlich.")

    essays = essays.assign(n_words=essays["text"].map(lambda text: len(text.split())))
    baseline_rows, paired_rows, shortcut_rows = [], [], []
    random_test_ids = pd.Index(essays.loc[essays["random"] == "test", "essay_id"])

    for split in ["random", *logo_folds]:
        if not essays[split].isin(["train", "val", "test", "unused"]).all():
            raise ValueError(f"{split}: Split-Werte müssen train, val, test oder unused sein.")
        train, val, test = get_fold(essays, split)
        for partition, rows in (("train", train), ("val", val), ("test", test)):
            if set(rows["label"]) != {0, 1}:
                raise ValueError(f"{split}/{partition} muss beide Labels 0 und 1 enthalten.")

        test_ids = pd.Index(test["essay_id"])
        if not test_ids.isin(random_test_ids).all():
            raise ValueError(f"{split}: Die Testessays müssen im Random-Testsplit liegen.")

        scores, threshold = fit_and_score(train, val, test)
        metrics = evaluate(test["label"], scores, threshold)
        auc_low, auc_high = bootstrap_auc_ci(test["label"], scores, seed=SEED)
        baseline_rows.append({
            "split": split, **metrics, "auc_ci_low": auc_low, "auc_ci_high": auc_high,
        })
        shortcut_rows.append({"split": split, **score_shortcuts(train, test)})

        if split == "random":
            random_scores = pd.Series(scores, index=test_ids)
        else:
            random_auc = roc_auc_score(test["label"], random_scores.loc[test_ids])
            logo_auc = metrics["roc_auc"]
            paired_rows.append({
                "split": split,
                "n": len(test),
                "n_ai": metrics["n_ai"],
                "random_roc_auc": random_auc,
                "logo_roc_auc": logo_auc,
                "auc_drop": random_auc - logo_auc,
            })

    return {
        "baseline_metrics": pd.DataFrame(baseline_rows),
        "paired_auc": pd.DataFrame(paired_rows),
        "shortcut_auc": pd.DataFrame(shortcut_rows),
    }


def save_results(tables: dict[str, pd.DataFrame], directory: Path = RESULTS) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(directory / f"{name}.csv", index=False)

# %% [markdown]
# ## Notebook ausführen
#
# `load_splits()` lädt die vorbereiteten DAIGT-v2-Daten. Für einen anderen Datensatz
# ersetze diese Zeile durch einen vorbereiteten DataFrame mit `essay_id`, `text`,
# `label` (0 = Mensch, 1 = KI), `prompt_name`, `random` und mindestens einer
# `logo_*`-Spalte. Die Splitspalten verwenden `train`, `val`, `test` und `unused`.
# Die Testessays jedes LOGO-Folds müssen im Random-Testsplit enthalten sein.

# %%
if __name__ == "__main__":
    essays = load_splits()
    tables = evaluate_baseline(essays)
    save_results(tables)
    for name, table in tables.items():
        print(f"\n{name}\n{table.round(3).to_string(index=False)}")
