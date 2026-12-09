from __future__ import annotations 
import time  
from pathlib import Path  
import numpy as np 
import pandas as pd 
from sklearn.ensemble import HistGradientBoostingClassifier 
from sklearn.linear_model import LogisticRegression 
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from preprocessing import RAW_CSV, DataLoader
from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

RESULTS = Path(__file__).resolve().parent.parent / "results" / "week2"

# Anzahl der zufälligen Bootstrap-Wiederholungen für das 95%-Konfidenzintervall der ROC-AUC
N_BOOT = 1000
VALID_PARTITIONS = ("train", "val", "test", "unused")


#def validate_essays(essays: pd.DataFrame) -> list[str]:
#    """Prüft Schema, eindeutige IDs, Split-Werte und LOGO-Teilmengen-Eigenschaft.
#
#    Gibt die sortierte Liste der `logo_*`-Splitspalten zurück.
#    """
#    required = {"essay_id", "text", "label", "prompt_name", "random"}
#    missing = required.difference(essays.columns)
#    if missing:
#        raise ValueError(f"Fehlende Spalten: {', '.join(sorted(missing))}")
#    if essays["essay_id"].isna().any() or not essays["essay_id"].is_unique:
#        raise ValueError("essay_id muss für jeden Essay vorhanden und eindeutig sein.")
#
#    logo_cols = sorted(
#        col for col in essays.columns
#        if isinstance(col, str) and col.startswith("logo_")
#    )
#    if not logo_cols:
#        raise ValueError("Mindestens eine LOGO-Spalte (logo_*) ist erforderlich.")
#
#    random_test_ids = pd.Index(essays.loc[essays["random"] == "test", "essay_id"])
#    for split in ["random", *logo_cols]:
#        if not essays[split].isin(VALID_PARTITIONS).all():
#            raise ValueError(
#                f"{split}: Split-Werte müssen train, val, test oder unused sein."
#            )
#        train, val, test = get_fold(essays, split)
#        for partition, rows in (("train", train), ("val", val), ("test", test)):
#            if set(rows["label"]) != {0, 1}:
#                raise ValueError(
#                    f"{split}/{partition} muss beide Labels 0 und 1 enthalten."
#                )
#        test_ids = pd.Index(test["essay_id"])
#        if not test_ids.isin(random_test_ids).all():
#            raise ValueError(
#                f"{split}: Die Testessays müssen im Random-Testsplit liegen."
#            )
#
#    return logo_cols
#
#
#def fit_predict_tfidf_lr(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame):
#    """Fittet TF-IDF (src/tfidf.py) ausschließlich auf `train` (kein Leakage),
#    trainiert LR (src/logistic_classifier.py), wählt Schwelle auf `val` und
#    liefert Scores auf `val` und `test`."""
#    t0 = time.perf_counter()  # Startzeit für die Laufzeitmessung merken
#    vec = make_tfidf_vectorizer()  # Neuen, untrainierten TF-IDF-Vektorisierer anlegen
#    X_tr = vec.fit_transform(train["text"])  # Vokabular & Gewichte NUR auf Train lernen und Train-Texte in Zahlen wandeln
#    X_va = vec.transform(val["text"])  # Val-Texte mit dem gelernten Vokabular in Zahlen wandeln (ohne neu zu fitten!)
#    X_te = vec.transform(test["text"])  # Test-Texte mit dem gelernten Vokabular in Zahlen wandeln
#
#    clf = make_logistic_classifier() 
#    clf.fit(X_tr, train["label"])  # Modell trainieren: lernt aus TF-IDF-Merkmalen, ob 0 (Mensch) oder 1 (KI)
#
#    s_va = clf.predict_proba(X_va)[:, 1]  # KI-Wahrscheinlichkeit (0..1) für jedes Validierungs-Essay berechnen
#    s_te = clf.predict_proba(X_te)[:, 1]  # KI-Wahrscheinlichkeit (0..1) für jedes Test-Essay berechnen
#    thr = choose_threshold(val["label"], s_va)  # Beste F1-Entscheidungsschwelle NUR auf Val suchen (nie auf Test!)
#    elapsed = time.perf_counter() - t0  # Verstrichene Zeit in Sekunden berechnen
#    return vec, clf, thr, s_va, s_te, elapsed  # Alles Nötige für Auswertung & n-Gramm-Analyse zurückgeben
#
#
#def fit_predict_shortcut(kind: str, train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame):
#    """Shortcut-Modelle auf exakt denselben Splits + Val-Schwelle."""
#    if kind == "length_linear":  # Shortcut 1: nur Textlänge mit einer einfachen linearen Regel
#        # StandardScaler bringt die Wortanzahl auf Mittelwert 0 & Std 1, danach Logistische Regression
#        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=SEED))
#        X_tr, X_va, X_te = train[["n_words"]], val[["n_words"]], test[["n_words"]]  # Einziges Feature: Wortanzahl
#    elif kind == "length_tree":  # Shortcut 2: nur Textlänge mit nicht-linearem Baum (findet z. B. typische KI-Spannen)
#        model = HistGradientBoostingClassifier(max_depth=3, random_state=SEED)  # Flacher Gradient-Boosting-Baum
#        X_tr, X_va, X_te = train[["n_words"]], val[["n_words"]], test[["n_words"]]  # Einziges Feature: Wortanzahl
#    elif kind == "prompt":  # Shortcut 3: nur das Essay-Thema (Prompt), ohne den Text überhaupt zu lesen
#        model = make_pipeline(
#            OneHotEncoder(handle_unknown="ignore"),
#            make_logistic_classifier(),
#        )
#        X_tr, X_va, X_te = train[["prompt_name"]], val[["prompt_name"]], test[["prompt_name"]]  # Feature: Prompt-Name
#    else:
#        raise ValueError(f"Unknown shortcut kind: {kind}")  # Sicherheitsfehler bei unbekanntem Namen
#
#    model.fit(X_tr, train["label"])  # Shortcut-Modell auf den Trainingsdaten trainieren
#    s_va = model.predict_proba(X_va)[:, 1]  # KI-Wahrscheinlichkeit auf Val berechnen
#    s_te = model.predict_proba(X_te)[:, 1]  # KI-Wahrscheinlichkeit auf Test berechnen
#    thr = choose_threshold(val["label"], s_va)  # Beste F1-Schwelle auf Val bestimmen (genau wie bei der Baseline)
#    return thr, s_te  # Schwelle und Test-Scores zurückgeben
#
#
#def evaluate_baseline(essays: pd.DataFrame, verbose: bool = True) -> dict[str, pd.DataFrame]:
#    """Wertet TF-IDF + LR und alle Shortcut-Modelle auf `random` und allen `logo_*`-Folds aus."""
#    logo_cols = validate_essays(essays)
#    generators = [c.removeprefix("logo_") for c in logo_cols]
#
#    if "n_words" not in essays.columns:
#        essays = essays.assign(n_words=essays["text"].str.split().str.len())
#
#    baseline_rows = []
#    paired_rows = []
#    shortcut_rows = []
#    score_frames = []
#
#    # ------------------------------------------------------------------
#    # 1. Random-Split: TF-IDF + LR
#    # ------------------------------------------------------------------
#    tr_r, va_r, te_r = get_fold(essays, "random")
#    vec_r, clf_r, thr_r, _, s_te_r, dt_r = fit_predict_tfidf_lr(tr_r, va_r, te_r)
#    #res_r = _eval_with_ci(te_r["label"], s_te_r, thr_r)
#    baseline_rows.append({"split": "random", "setting": "random_all", "runtime_s": round(dt_r, 2), **res_r})
#    if verbose:
#        print(f"[random]      AUC={res_r['roc_auc']:.4f} [{res_r['roc_auc_ci_lo']:.4f}, {res_r['roc_auc_ci_hi']:.4f}]  "
#              f"F1={res_r['f1']:.4f}  TPR@1%FPR={res_r['tpr@1%fpr']:.4f}  thr={thr_r:.3f}  ({dt_r:.1f}s)")
#
#    random_test_ids = pd.Index(te_r["essay_id"])
#    random_scores = pd.Series(s_te_r, index=random_test_ids)
#    random_gen = (
#        te_r["generator"].values
#        if "generator" in te_r.columns
#        else np.where(te_r["label"].values == 1, "ai", "human")
#    )
#    score_frames.append(pd.DataFrame({
#        "split": "random",
#        "essay_id": te_r["essay_id"].values,
#        "label": te_r["label"].values,
#        "generator": random_gen,
#        "score": s_te_r.astype(np.float32),
#        "threshold": thr_r,
#    }))
#
#    # Top Zeichen-n-Gramme aus dem Random-Split-Modell
#    feat_names = vec_r.get_feature_names_out()
#    coefs = clf_r.coef_[0]
#    top_k = min(20, len(coefs))
#    top_ai_idx = np.argsort(coefs)[-top_k:][::-1]
#    top_hu_idx = np.argsort(coefs)[:top_k]
#    top_ngrams = pd.DataFrame([
#        *[{"direction": "AI (+)", "rank": r + 1, "ngram": feat_names[i], "weight": float(coefs[i])}
#          for r, i in enumerate(top_ai_idx)],
#        *[{"direction": "Human (-)", "rank": r + 1, "ngram": feat_names[i], "weight": float(coefs[i])}
#          for r, i in enumerate(top_hu_idx)],
#    ])
#
#    # ------------------------------------------------------------------
#    # 2. Alle LOGO-Folds: TF-IDF + LR + gepaarter Vergleich via essay_id
#    # ------------------------------------------------------------------
#    for col, g in zip(logo_cols, generators):
#        tr, va, te = get_fold(essays, col)
#        _, _, thr, _, s_te, dt = fit_predict_tfidf_lr(tr, va, te)
#        res = _eval_with_ci(te["label"], s_te, thr)
#        baseline_rows.append({"split": col, "setting": "logo", "runtime_s": round(dt, 2), **res})
#
#        test_ids = pd.Index(te["essay_id"])
#        r_g = _eval_with_ci(te["label"], random_scores.loc[test_ids].to_numpy(), thr_r)
#        paired_rows.append({
#            "generator": g,
#            "n_test_human": int((te["label"] == 0).sum()),
#            "n_test_ai": int((te["label"] == 1).sum()),
#            "auc_random": r_g["roc_auc"],
#            "auc_random_ci_lo": r_g["roc_auc_ci_lo"],
#            "auc_random_ci_hi": r_g["roc_auc_ci_hi"],
#            "auc_logo": res["roc_auc"],
#            "auc_logo_ci_lo": res["roc_auc_ci_lo"],
#            "auc_logo_ci_hi": res["roc_auc_ci_hi"],
#            "delta_auc": res["roc_auc"] - r_g["roc_auc"],
#            "f1_random": r_g["f1"],
#            "f1_logo": res["f1"],
#            "delta_f1": res["f1"] - r_g["f1"],
#            "tpr1_random": r_g["tpr@1%fpr"],
#            "tpr1_logo": res["tpr@1%fpr"],
#            "delta_tpr1": res["tpr@1%fpr"] - r_g["tpr@1%fpr"],
#            "thr_random": r_g["threshold"],
#            "thr_logo": res["threshold"],
#        })
#
#        logo_gen = (
#            te["generator"].values
#            if "generator" in te.columns
#            else np.where(te["label"].values == 1, g, "human")
#        )
#        score_frames.append(pd.DataFrame({
#            "split": col,
#            "essay_id": te["essay_id"].values,
#            "label": te["label"].values,
#            "generator": logo_gen,
#            "score": s_te.astype(np.float32),
#            "threshold": thr,
#        }))
#
#        if verbose:
#            print(f"[{col:12s}] AUC={res['roc_auc']:.4f} (rand={r_g['roc_auc']:.4f}, Δ={res['roc_auc'] - r_g['roc_auc']:+.4f})  "
#                  f"F1={res['f1']:.4f}  TPR@1%FPR={res['tpr@1%fpr']:.4f}  thr={thr:.3f}  ({dt:.1f}s)")
#
#    # ------------------------------------------------------------------
#    # 3. Shortcuts: Länge (linear & nicht-linear) + Prompt auf allen Splits
#    # ------------------------------------------------------------------
#    for kind in ("length_linear", "length_tree", "prompt"):  # Alle 3 Shortcut-Arten nacheinander prüfen
#        thr_s, s_te_s = fit_predict_shortcut(kind, tr_r, va_r, te_r)  # Shortcut auf Random-Split trainieren & testen
#        res_s = _eval_with_ci(te_r["label"], s_te_s, thr_s)  # Metriken des Shortcuts auf Random-Testset berechnen
#        shortcut_rows.append({"model": kind, "split": "random", **res_s})  # Ergebnis für Random speichern
#
#        for col in logo_cols:
#            tr, va, te = get_fold(essays, col)
#            thr_l, s_te_l = fit_predict_shortcut(kind, tr, va, te)
#            res_l = _eval_with_ci(te["label"], s_te_l, thr_l)
#            shortcut_rows.append({"model": kind, "split": col, **res_l})
#
#    baseline_df = pd.DataFrame(baseline_rows)
#    paired_df = pd.DataFrame(paired_rows)
#
#    # Macro-Durchschnitt über alle LOGO-Folds ergänzen
#    macro = {
#        "generator": "macro_avg",  # Zeilenname für den Durchschnitt
#        "n_test_human": int(paired_df["n_test_human"].mean()),  # Durchschnittliche Anzahl menschlicher Test-Essays
#        "n_test_ai": int(paired_df["n_test_ai"].mean()),  # Durchschnittliche Anzahl KI-Test-Essays pro Generator
#    }
#    for c in [  # Über alle Metrik-Spalten den ungewichteten Mittelwert der 6 Generatoren bilden
#        "auc_random", "auc_logo", "delta_auc",
#        "f1_random", "f1_logo", "delta_f1",
#        "tpr1_random", "tpr1_logo", "delta_tpr1",
#        "thr_random", "thr_logo",
#    ]:
#        macro[c] = float(paired_df[c].mean())  # Mittelwert berechnen und ins Macro-Dict schreiben
#    paired_df = pd.concat([paired_df, pd.DataFrame([macro])], ignore_index=True)  # Macro-Zeile unten anhängen
#
#    shortcut_df = pd.DataFrame(shortcut_rows)  # Shortcut-Ergebnisse als DataFrame
#    scores_df = pd.concat(score_frames, ignore_index=True)  # Alle Test-Scores (Random + 6 LOGO) untereinander kleben
#
#    return {
#        "baseline_results": baseline_df,
#        "paired_comparison": paired_df,
#        "shortcut_results": shortcut_df,
#        "top_ngrams": top_ngrams,
#        "test_scores": scores_df,
#    }


def run_tfidf(split_col: str = "random") -> float:
    csv_path = Path(__file__).resolve().parent / "data" / "splits.csv"
    df = pd.read_csv(csv_path)

    train = df[df[split_col] == "train"]
    val = df[df[split_col] == "val"]
    test = df[df[split_col] == "test"]

    # 1. TF-IDF NUR auf train fitten (kein Leakage!), auf val/test nur transform
    vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), lowercase=False, min_df=2)
    X_train = vec.fit_transform(train["text"])
    X_val = vec.transform(val["text"])
    X_test = vec.transform(test["text"])

    # 2. Modell auf train trainieren
    clf = LogisticRegression(C=1.0, max_iter=1000)
    clf.fit(X_train, train["label"])

    # 3. Wahrscheinlichkeiten für Klasse 1 (KI) -> wichtig für ROC-AUC!
    val_scores = clf.predict_proba(X_val)[:, 1]
    test_scores = clf.predict_proba(X_test)[:, 1]

    val_auc = roc_auc_score(val["label"], val_scores)
    test_auc = roc_auc_score(test["label"], test_scores)

    print(f"[{split_col}] Val ROC-AUC:  {val_auc:.4f}")
    print(f"[{split_col}] Test ROC-AUC: {test_auc:.4f}")
    return test_auc




if __name__ == "__main__": 
    run_tfidf()
