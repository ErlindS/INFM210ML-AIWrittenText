"""Week 2 Baseline: TF-IDF (Zeichen-3–5-Gramme) + Logistische Regression
sowie Shortcut-Vergleiche (Länge allein, Prompt allein).

Ausführung (aus Repo-Root oder src/):
    python src/baseline.py

Modularer Aufruf (auch für beliebige vorbereitete DataFrames):
    from src.data_utils import load_splits
    from src.baseline import evaluate_baseline, save_results

    tables = evaluate_baseline(load_splits())
    save_results(tables)

Ausgaben in results/week2/:
    baseline_results.csv    – alle Splits (random + LOGO-Folds), alle Metriken + 95%-CI
    paired_comparison.csv   – gepaarter Vergleich random(g) vs. logo_<g> + Delta + Macro-Avg
    shortcut_results.csv    – Länge (linear & nicht-linear) + Prompt auf allen Splits
    top_ngrams.csv          – stärkste Zeichen-n-Gramme (pro KI / pro Mensch) aus Random-Split
    test_scores.csv.gz      – Test-Scores pro Split (für spätere Fehleranalyse & Week 3/4)
"""
from __future__ import annotations  # Erlaubt moderne Typ-Annotationen (z. B. dict[str, ...])

import time  # Zum Messen der Laufzeit pro Fold in Sekunden
from pathlib import Path  # Plattformunabhängiges Arbeiten mit Dateipfaden

import numpy as np  # Schnelle numerische Arrays (z. B. Sortieren von Gewichten)
import pandas as pd  # Tabellen (DataFrames) zum Laden, Filtern und Speichern als CSV
from sklearn.ensemble import HistGradientBoostingClassifier  # Nicht-linearer Entscheidungsbaum (für Längen-Shortcut)
from sklearn.linear_model import LogisticRegression  # Lineares Klassifikationsmodell (für Shortcuts)
from sklearn.pipeline import make_pipeline  # Verkettet Vorverarbeitung + Modell zu einem Schritt
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # Vorverarbeitung: Kategorien->0/1 & Werte skalieren

if __package__:
    from .data_utils import SEED, get_fold, load_splits
    from .logistic_classifier import make_logistic_classifier
    from .utils.metrics import bootstrap_auc_ci, choose_threshold, evaluate
    from .tfidf import make_tfidf_vectorizer
else:
    from data_utils import SEED, get_fold, load_splits
    from logistic_classifier import make_logistic_classifier
    from utils.metrics import bootstrap_auc_ci, choose_threshold, evaluate
    from tfidf import make_tfidf_vectorizer

RESULTS = Path(__file__).resolve().parent.parent / "results" / "week2"

# Anzahl der zufälligen Bootstrap-Wiederholungen für das 95%-Konfidenzintervall der ROC-AUC
N_BOOT = 1000
VALID_PARTITIONS = ("train", "val", "test", "unused")


def _eval_with_ci(y, scores, threshold: float) -> dict:
    res = evaluate(y, scores, threshold)
    lo, hi = bootstrap_auc_ci(y, scores, n_boot=N_BOOT, seed=SEED)
    res["roc_auc_ci_lo"] = float(lo)
    res["roc_auc_ci_hi"] = float(hi)
    return res


def validate_essays(essays: pd.DataFrame) -> list[str]:
    """Prüft Schema, eindeutige IDs, Split-Werte und LOGO-Teilmengen-Eigenschaft.

    Gibt die sortierte Liste der `logo_*`-Splitspalten zurück.
    """
    required = {"essay_id", "text", "label", "prompt_name", "random"}
    missing = required.difference(essays.columns)
    if missing:
        raise ValueError(f"Fehlende Spalten: {', '.join(sorted(missing))}")
    if essays["essay_id"].isna().any() or not essays["essay_id"].is_unique:
        raise ValueError("essay_id muss für jeden Essay vorhanden und eindeutig sein.")

    logo_cols = sorted(
        col for col in essays.columns
        if isinstance(col, str) and col.startswith("logo_")
    )
    if not logo_cols:
        raise ValueError("Mindestens eine LOGO-Spalte (logo_*) ist erforderlich.")

    random_test_ids = pd.Index(essays.loc[essays["random"] == "test", "essay_id"])
    for split in ["random", *logo_cols]:
        if not essays[split].isin(VALID_PARTITIONS).all():
            raise ValueError(
                f"{split}: Split-Werte müssen train, val, test oder unused sein."
            )
        train, val, test = get_fold(essays, split)
        for partition, rows in (("train", train), ("val", val), ("test", test)):
            if set(rows["label"]) != {0, 1}:
                raise ValueError(
                    f"{split}/{partition} muss beide Labels 0 und 1 enthalten."
                )
        test_ids = pd.Index(test["essay_id"])
        if not test_ids.isin(random_test_ids).all():
            raise ValueError(
                f"{split}: Die Testessays müssen im Random-Testsplit liegen."
            )

    return logo_cols


def fit_predict_tfidf_lr(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame):
    """Fittet TF-IDF (src/tfidf.py) ausschließlich auf `train` (kein Leakage),
    trainiert LR (src/logistic_classifier.py), wählt Schwelle auf `val` und
    liefert Scores auf `val` und `test`."""
    t0 = time.perf_counter()  # Startzeit für die Laufzeitmessung merken
    vec = make_tfidf_vectorizer()  # Neuen, untrainierten TF-IDF-Vektorisierer anlegen
    X_tr = vec.fit_transform(train["text"])  # Vokabular & Gewichte NUR auf Train lernen und Train-Texte in Zahlen wandeln
    X_va = vec.transform(val["text"])  # Val-Texte mit dem gelernten Vokabular in Zahlen wandeln (ohne neu zu fitten!)
    X_te = vec.transform(test["text"])  # Test-Texte mit dem gelernten Vokabular in Zahlen wandeln

    clf = make_logistic_classifier()  # Neue, untrainierte Logistische Regression anlegen
    clf.fit(X_tr, train["label"])  # Modell trainieren: lernt aus TF-IDF-Merkmalen, ob 0 (Mensch) oder 1 (KI)

    s_va = clf.predict_proba(X_va)[:, 1]  # KI-Wahrscheinlichkeit (0..1) für jedes Validierungs-Essay berechnen
    s_te = clf.predict_proba(X_te)[:, 1]  # KI-Wahrscheinlichkeit (0..1) für jedes Test-Essay berechnen
    thr = choose_threshold(val["label"], s_va)  # Beste F1-Entscheidungsschwelle NUR auf Val suchen (nie auf Test!)
    elapsed = time.perf_counter() - t0  # Verstrichene Zeit in Sekunden berechnen
    return vec, clf, thr, s_va, s_te, elapsed  # Alles Nötige für Auswertung & n-Gramm-Analyse zurückgeben


def fit_predict_shortcut(kind: str, train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame):
    """Shortcut-Modelle auf exakt denselben Splits + Val-Schwelle."""
    if kind == "length_linear":  # Shortcut 1: nur Textlänge mit einer einfachen linearen Regel
        # StandardScaler bringt die Wortanzahl auf Mittelwert 0 & Std 1, danach Logistische Regression
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=SEED))
        X_tr, X_va, X_te = train[["n_words"]], val[["n_words"]], test[["n_words"]]  # Einziges Feature: Wortanzahl
    elif kind == "length_tree":  # Shortcut 2: nur Textlänge mit nicht-linearem Baum (findet z. B. typische KI-Spannen)
        model = HistGradientBoostingClassifier(max_depth=3, random_state=SEED)  # Flacher Gradient-Boosting-Baum
        X_tr, X_va, X_te = train[["n_words"]], val[["n_words"]], test[["n_words"]]  # Einziges Feature: Wortanzahl
    elif kind == "prompt":  # Shortcut 3: nur das Essay-Thema (Prompt), ohne den Text überhaupt zu lesen
        model = make_pipeline(
            OneHotEncoder(handle_unknown="ignore"),
            make_logistic_classifier(),
        )
        X_tr, X_va, X_te = train[["prompt_name"]], val[["prompt_name"]], test[["prompt_name"]]  # Feature: Prompt-Name
    else:
        raise ValueError(f"Unknown shortcut kind: {kind}")  # Sicherheitsfehler bei unbekanntem Namen

    model.fit(X_tr, train["label"])  # Shortcut-Modell auf den Trainingsdaten trainieren
    s_va = model.predict_proba(X_va)[:, 1]  # KI-Wahrscheinlichkeit auf Val berechnen
    s_te = model.predict_proba(X_te)[:, 1]  # KI-Wahrscheinlichkeit auf Test berechnen
    thr = choose_threshold(val["label"], s_va)  # Beste F1-Schwelle auf Val bestimmen (genau wie bei der Baseline)
    return thr, s_te  # Schwelle und Test-Scores zurückgeben


def evaluate_baseline(essays: pd.DataFrame, verbose: bool = True) -> dict[str, pd.DataFrame]:
    """Wertet TF-IDF + LR und alle Shortcut-Modelle auf `random` und allen `logo_*`-Folds aus."""
    logo_cols = validate_essays(essays)
    generators = [c.removeprefix("logo_") for c in logo_cols]

    if "n_words" not in essays.columns:
        essays = essays.assign(n_words=essays["text"].str.split().str.len())

    baseline_rows = []
    paired_rows = []
    shortcut_rows = []
    score_frames = []

    # ------------------------------------------------------------------
    # 1. Random-Split: TF-IDF + LR
    # ------------------------------------------------------------------
    tr_r, va_r, te_r = get_fold(essays, "random")
    vec_r, clf_r, thr_r, _, s_te_r, dt_r = fit_predict_tfidf_lr(tr_r, va_r, te_r)
    res_r = _eval_with_ci(te_r["label"], s_te_r, thr_r)
    baseline_rows.append({"split": "random", "setting": "random_all", "runtime_s": round(dt_r, 2), **res_r})
    if verbose:
        print(f"[random]      AUC={res_r['roc_auc']:.4f} [{res_r['roc_auc_ci_lo']:.4f}, {res_r['roc_auc_ci_hi']:.4f}]  "
              f"F1={res_r['f1']:.4f}  TPR@1%FPR={res_r['tpr@1%fpr']:.4f}  thr={thr_r:.3f}  ({dt_r:.1f}s)")

    random_test_ids = pd.Index(te_r["essay_id"])
    random_scores = pd.Series(s_te_r, index=random_test_ids)
    random_gen = (
        te_r["generator"].values
        if "generator" in te_r.columns
        else np.where(te_r["label"].values == 1, "ai", "human")
    )
    score_frames.append(pd.DataFrame({
        "split": "random",
        "essay_id": te_r["essay_id"].values,
        "label": te_r["label"].values,
        "generator": random_gen,
        "score": s_te_r.astype(np.float32),
        "threshold": thr_r,
    }))

    # Top Zeichen-n-Gramme aus dem Random-Split-Modell
    feat_names = vec_r.get_feature_names_out()
    coefs = clf_r.coef_[0]
    top_k = min(20, len(coefs))
    top_ai_idx = np.argsort(coefs)[-top_k:][::-1]
    top_hu_idx = np.argsort(coefs)[:top_k]
    top_ngrams = pd.DataFrame([
        *[{"direction": "AI (+)", "rank": r + 1, "ngram": feat_names[i], "weight": float(coefs[i])}
          for r, i in enumerate(top_ai_idx)],
        *[{"direction": "Human (-)", "rank": r + 1, "ngram": feat_names[i], "weight": float(coefs[i])}
          for r, i in enumerate(top_hu_idx)],
    ])

    # ------------------------------------------------------------------
    # 2. Alle LOGO-Folds: TF-IDF + LR + gepaarter Vergleich via essay_id
    # ------------------------------------------------------------------
    for col, g in zip(logo_cols, generators):
        tr, va, te = get_fold(essays, col)
        _, _, thr, _, s_te, dt = fit_predict_tfidf_lr(tr, va, te)
        res = _eval_with_ci(te["label"], s_te, thr)
        baseline_rows.append({"split": col, "setting": "logo", "runtime_s": round(dt, 2), **res})

        test_ids = pd.Index(te["essay_id"])
        r_g = _eval_with_ci(te["label"], random_scores.loc[test_ids].to_numpy(), thr_r)
        paired_rows.append({
            "generator": g,
            "n_test_human": int((te["label"] == 0).sum()),
            "n_test_ai": int((te["label"] == 1).sum()),
            "auc_random": r_g["roc_auc"],
            "auc_random_ci_lo": r_g["roc_auc_ci_lo"],
            "auc_random_ci_hi": r_g["roc_auc_ci_hi"],
            "auc_logo": res["roc_auc"],
            "auc_logo_ci_lo": res["roc_auc_ci_lo"],
            "auc_logo_ci_hi": res["roc_auc_ci_hi"],
            "delta_auc": res["roc_auc"] - r_g["roc_auc"],
            "f1_random": r_g["f1"],
            "f1_logo": res["f1"],
            "delta_f1": res["f1"] - r_g["f1"],
            "tpr1_random": r_g["tpr@1%fpr"],
            "tpr1_logo": res["tpr@1%fpr"],
            "delta_tpr1": res["tpr@1%fpr"] - r_g["tpr@1%fpr"],
            "thr_random": r_g["threshold"],
            "thr_logo": res["threshold"],
        })

        logo_gen = (
            te["generator"].values
            if "generator" in te.columns
            else np.where(te["label"].values == 1, g, "human")
        )
        score_frames.append(pd.DataFrame({
            "split": col,
            "essay_id": te["essay_id"].values,
            "label": te["label"].values,
            "generator": logo_gen,
            "score": s_te.astype(np.float32),
            "threshold": thr,
        }))

        if verbose:
            print(f"[{col:12s}] AUC={res['roc_auc']:.4f} (rand={r_g['roc_auc']:.4f}, Δ={res['roc_auc'] - r_g['roc_auc']:+.4f})  "
                  f"F1={res['f1']:.4f}  TPR@1%FPR={res['tpr@1%fpr']:.4f}  thr={thr:.3f}  ({dt:.1f}s)")

    # ------------------------------------------------------------------
    # 3. Shortcuts: Länge (linear & nicht-linear) + Prompt auf allen Splits
    # ------------------------------------------------------------------
    for kind in ("length_linear", "length_tree", "prompt"):  # Alle 3 Shortcut-Arten nacheinander prüfen
        thr_s, s_te_s = fit_predict_shortcut(kind, tr_r, va_r, te_r)  # Shortcut auf Random-Split trainieren & testen
        res_s = _eval_with_ci(te_r["label"], s_te_s, thr_s)  # Metriken des Shortcuts auf Random-Testset berechnen
        shortcut_rows.append({"model": kind, "split": "random", **res_s})  # Ergebnis für Random speichern

        for col in logo_cols:
            tr, va, te = get_fold(essays, col)
            thr_l, s_te_l = fit_predict_shortcut(kind, tr, va, te)
            res_l = _eval_with_ci(te["label"], s_te_l, thr_l)
            shortcut_rows.append({"model": kind, "split": col, **res_l})

    baseline_df = pd.DataFrame(baseline_rows)
    paired_df = pd.DataFrame(paired_rows)

    # Macro-Durchschnitt über alle LOGO-Folds ergänzen
    macro = {
        "generator": "macro_avg",  # Zeilenname für den Durchschnitt
        "n_test_human": int(paired_df["n_test_human"].mean()),  # Durchschnittliche Anzahl menschlicher Test-Essays
        "n_test_ai": int(paired_df["n_test_ai"].mean()),  # Durchschnittliche Anzahl KI-Test-Essays pro Generator
    }
    for c in [  # Über alle Metrik-Spalten den ungewichteten Mittelwert der 6 Generatoren bilden
        "auc_random", "auc_logo", "delta_auc",
        "f1_random", "f1_logo", "delta_f1",
        "tpr1_random", "tpr1_logo", "delta_tpr1",
        "thr_random", "thr_logo",
    ]:
        macro[c] = float(paired_df[c].mean())  # Mittelwert berechnen und ins Macro-Dict schreiben
    paired_df = pd.concat([paired_df, pd.DataFrame([macro])], ignore_index=True)  # Macro-Zeile unten anhängen

    shortcut_df = pd.DataFrame(shortcut_rows)  # Shortcut-Ergebnisse als DataFrame
    scores_df = pd.concat(score_frames, ignore_index=True)  # Alle Test-Scores (Random + 6 LOGO) untereinander kleben

    return {
        "baseline_results": baseline_df,
        "paired_comparison": paired_df,
        "shortcut_results": shortcut_df,
        "top_ngrams": top_ngrams,
        "test_scores": scores_df,
    }


def save_results(tables: dict[str, pd.DataFrame], directory: Path = RESULTS) -> None:
    """Speichert alle Ergebnistabellen im Zielverzeichnis."""
    directory.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        if name == "test_scores":
            table.to_csv(directory / f"{name}.csv.gz", index=False, compression="gzip")
        else:
            table.to_csv(directory / f"{name}.csv", index=False)


def run_all(
    essays: pd.DataFrame | None = None,
    save: bool = True,
    directory: Path = RESULTS,
    verbose: bool = True,
) -> dict[str, pd.DataFrame]:
    if essays is None:
        essays = load_splits()
    tables = evaluate_baseline(essays, verbose=verbose)
    if save:
        save_results(tables, directory=directory)

    if verbose:
        paired_df = tables["paired_comparison"]
        shortcut_df = tables["shortcut_results"]
        baseline_df = tables["baseline_results"]
        logo_cols = [s for s in baseline_df["split"] if s.startswith("logo_")]

        print("\n--- Gepaarter Vergleich (TF-IDF + LR) ---")
        cols_show = ["generator", "auc_random", "auc_logo", "delta_auc",
                     "f1_random", "f1_logo", "tpr1_random", "tpr1_logo"]
        print(paired_df[cols_show].round(4).to_string(index=False))

        print("\n--- Shortcut-Vergleich (ROC-AUC) ---")
        piv = shortcut_df.pivot(index="split", columns="model", values="roc_auc")
        piv["tfidf_lr"] = baseline_df.set_index("split")["roc_auc"]
        order = ["random", *logo_cols]
        print(piv.loc[order].round(4).to_string())

    return tables


if __name__ == "__main__":  # Wird nur ausgeführt, wenn die Datei direkt gestartet wird (nicht beim Importieren)
    run_all()  # Gesamten Week-2-Lauf starten
