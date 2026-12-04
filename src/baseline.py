"""Week 2 Baseline: TF-IDF (Zeichen-3–5-Gramme) + Logistische Regression
sowie Shortcut-Vergleiche (Länge allein, Prompt allein).

Ausführung (aus Repo-Root oder src/):
    python src/baseline.py

Ausgaben in results/week2/:
    baseline_results.csv    – alle Splits (random + 6 LOGO-Folds), alle Metriken + 95%-CI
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

from data_utils import SEED, get_fold, load_splits  # Eigene Helfer: Zufalls-Seed, Split laden, Train/Val/Test trennen
from logistic_classifier import make_logistic_classifier  # Eigener Helfer: erzeugt die Logistische Regression der Baseline
from metrics import bootstrap_auc_ci, choose_threshold, evaluate  # Eigene Metriken: 95%-KI, F1-Schwelle, AUC/F1/TPR
from tfidf import make_tfidf_vectorizer  # Eigener Helfer: erzeugt den TF-IDF-Vektorisierer (Zeichen-3–5-Gramme)

# Zielordner für alle erzeugten Ergebnis-CSVs (<Repo-Root>/results/week2)
RESULTS = Path(__file__).resolve().parent.parent / "results" / "week2"

# Anzahl der zufälligen Bootstrap-Wiederholungen für das 95%-Konfidenzintervall der ROC-AUC
N_BOOT = 1000


def _eval_with_ci(y, scores, threshold: float) -> dict:
    """Berechnet alle Metriken (ROC-AUC, F1, TPR@1%FPR) plus 95%-Konfidenzintervall für die ROC-AUC."""
    res = evaluate(y, scores, threshold)  # Berechnet ROC-AUC (ohne Schwelle), F1 (mit Schwelle) und TPR@1%FPR
    lo, hi = bootstrap_auc_ci(y, scores, n_boot=N_BOOT, seed=SEED)  # Schätzt untere & obere Grenze des 95%-KI
    res["roc_auc_ci_lo"] = float(lo)  # Untere Grenze des 95%-Konfidenzintervalls speichern
    res["roc_auc_ci_hi"] = float(hi)  # Obere Grenze des 95%-Konfidenzintervalls speichern
    return res  # Wörterbuch mit allen Metriken zurückgeben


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
            OneHotEncoder(handle_unknown="ignore"),  # Wandelt jeden Prompt-Namen in eine eigene 0/1-Spalte um
            LogisticRegression(max_iter=1000, random_state=SEED),  # Lernt, welche Prompts häufiger KI oder Mensch sind
        )
        X_tr, X_va, X_te = train[["prompt_name"]], val[["prompt_name"]], test[["prompt_name"]]  # Feature: Prompt-Name
    else:
        raise ValueError(f"Unknown shortcut kind: {kind}")  # Sicherheitsfehler bei unbekanntem Namen

    model.fit(X_tr, train["label"])  # Shortcut-Modell auf den Trainingsdaten trainieren
    s_va = model.predict_proba(X_va)[:, 1]  # KI-Wahrscheinlichkeit auf Val berechnen
    s_te = model.predict_proba(X_te)[:, 1]  # KI-Wahrscheinlichkeit auf Test berechnen
    thr = choose_threshold(val["label"], s_va)  # Beste F1-Schwelle auf Val bestimmen (genau wie bei der Baseline)
    return thr, s_te  # Schwelle und Test-Scores zurückgeben


def run_all() -> dict[str, pd.DataFrame]:
    RESULTS.mkdir(parents=True, exist_ok=True)  # Ausgabeordner results/week2/ anlegen, falls er noch nicht existiert
    df = load_splits()  # Bereinigte Essays inkl. aller Split-Spalten (random, logo_*) laden
    logo_cols = sorted(c for c in df.columns if c.startswith("logo_"))  # Alle LOGO-Spalten alphabetisch sammeln
    generators = [c.removeprefix("logo_") for c in logo_cols]  # Generator-Namen extrahieren (z. B. "logo_gpt" -> "gpt")

    baseline_rows = []  # Sammelt Ergebniszeilen für baseline_results.csv (Random + 6 LOGO)
    paired_rows = []  # Sammelt Vergleichszeilen für paired_comparison.csv (Random vs. LOGO pro Generator)
    shortcut_rows = []  # Sammelt Ergebniszeilen für shortcut_results.csv (Länge & Prompt)
    score_frames = []  # Sammelt die einzelnen Essay-Scores pro Split für test_scores.csv.gz

    # ------------------------------------------------------------------
    # 1. Random-Split: TF-IDF + LR (gesamt + gepaart pro Generator)
    # ------------------------------------------------------------------
    tr_r, va_r, te_r = get_fold(df, "random")  # Daten in Train (70%), Val (10%) und Test (20%) aufteilen
    vec_r, clf_r, thr_r, _, s_te_r, dt_r = fit_predict_tfidf_lr(tr_r, va_r, te_r)  # Baseline auf Random-Split trainieren
    res_r = _eval_with_ci(te_r["label"], s_te_r, thr_r)  # Metriken + 95%-KI auf dem gesamten Random-Testset berechnen
    # Zeile mit Split-Namen, Laufzeit und allen Kennzahlen anhängen
    baseline_rows.append({"split": "random", "setting": "random_all", "runtime_s": round(dt_r, 2), **res_r})
    print(f"[random]      AUC={res_r['roc_auc']:.4f} [{res_r['roc_auc_ci_lo']:.4f}, {res_r['roc_auc_ci_hi']:.4f}]  "
          f"F1={res_r['f1']:.4f}  TPR@1%FPR={res_r['tpr@1%fpr']:.4f}  thr={thr_r:.3f}  ({dt_r:.1f}s)")

    # Vorhergesagte Test-Scores des Random-Modells sichern (z. B. für spätere Fehleranalyse)
    score_frames.append(pd.DataFrame({
        "split": "random",  # Kennzeichnung, zu welchem Split diese Scores gehören
        "essay_id": te_r["essay_id"].values,  # Eindeutige ID jedes Test-Essays
        "label": te_r["label"].values,  # Wahres Label (0 = Mensch, 1 = KI)
        "generator": te_r["generator"].values,  # Generator-Familie bzw. "human"
        "score": s_te_r.astype(np.float32),  # KI-Score platzsparend als 32-Bit-Float
        "threshold": thr_r,  # Zugehörige F1-Schwelle vom Validierungs-Split
    }))

    # Top Zeichen-n-Gramme aus dem Random-Split-Modell auslesen (was deutet stark auf KI bzw. Mensch hin?)
    feat_names = vec_r.get_feature_names_out()  # Liste aller gelernten Zeichen-3–5-Gramme
    coefs = clf_r.coef_[0]  # Zugehörige Regressionsgewichte (+ = spricht für KI, - = spricht für Mensch)
    top_ai_idx = np.argsort(coefs)[-20:][::-1]  # Indizes der 20 größten positiven Gewichte (absteigend sortiert)
    top_hu_idx = np.argsort(coefs)[:20]  # Indizes der 20 negativsten Gewichte (aufsteigend sortiert)
    top_ngrams = pd.DataFrame([  # Beide Top-20-Listen zu einer übersichtlichen Tabelle zusammenbauen
        *[{"direction": "AI (+)", "rank": r + 1, "ngram": feat_names[i], "weight": float(coefs[i])}
          for r, i in enumerate(top_ai_idx)],
        *[{"direction": "Human (-)", "rank": r + 1, "ngram": feat_names[i], "weight": float(coefs[i])}
          for r, i in enumerate(top_hu_idx)],
    ])

    # Gepaarte Random-Ergebnisse pro Generator (wertet das Random-Modell auf denselben Testzeilen wie LOGO aus!)
    rand_by_gen = {}  # Speichert für jeden Generator g die Metriken des Random-Modells auf {human, g}
    for g in generators:
        mask = te_r["generator"].isin(["human", g]).values  # Filter: nur menschliche Test-Essays + Test-Essays von g
        sub = te_r[mask]  # Gefilterte Test-Essays (exakt dieselben Zeilen wie im LOGO-Testset von g)
        sub_s = s_te_r[mask]  # Zugehörige Scores des Random-Modells für genau diese Essays
        rand_by_gen[g] = _eval_with_ci(sub["label"], sub_s, thr_r)  # Metriken des Random-Modells auf dieser Teilmenge

    # ------------------------------------------------------------------
    # 2. Alle 6 LOGO-Folds: TF-IDF + LR
    # ------------------------------------------------------------------
    for col, g in zip(logo_cols, generators):  # Schleife über jeden zurückgehaltenen Generator (z. B. logo_llama2, llama2)
        tr, va, te = get_fold(df, col)  # Train/Val OHNE Generator g; Test enthält NUR {human, g}
        _, _, thr, _, s_te, dt = fit_predict_tfidf_lr(tr, va, te)  # Baseline komplett neu trainieren (ohne g!)
        res = _eval_with_ci(te["label"], s_te, thr)  # Metriken + 95%-KI auf dem ungesehenen Generator g berechnen
        baseline_rows.append({"split": col, "setting": "logo", "runtime_s": round(dt, 2), **res})  # Gesamttabelle füllen

        r_g = rand_by_gen[g]  # Zum Vergleich: wie gut war das Random-Modell auf exakt denselben Test-Essays?
        paired_rows.append({  # Direkten Vorher/Nachher-Vergleich (gesehen vs. ungesehen) speichern
            "generator": g,  # Name des zurückgehaltenen Generators
            "n_test_human": int((te["label"] == 0).sum()),  # Anzahl menschlicher Essays im Testset
            "n_test_ai": int((te["label"] == 1).sum()),  # Anzahl KI-Essays dieses Generators im Testset
            "auc_random": r_g["roc_auc"],  # ROC-AUC, wenn Generator g im Training war
            "auc_random_ci_lo": r_g["roc_auc_ci_lo"],  # Untere 95%-KI-Grenze (Random)
            "auc_random_ci_hi": r_g["roc_auc_ci_hi"],  # Obere 95%-KI-Grenze (Random)
            "auc_logo": res["roc_auc"],  # ROC-AUC, wenn Generator g NICHT im Training war
            "auc_logo_ci_lo": res["roc_auc_ci_lo"],  # Untere 95%-KI-Grenze (LOGO)
            "auc_logo_ci_hi": res["roc_auc_ci_hi"],  # Obere 95%-KI-Grenze (LOGO)
            "delta_auc": res["roc_auc"] - r_g["roc_auc"],  # Verlust in ROC-AUC (negativ = schlechter bei LOGO)
            "f1_random": r_g["f1"],  # F1-Score, wenn g bekannt war
            "f1_logo": res["f1"],  # F1-Score, wenn g unbekannt war
            "delta_f1": res["f1"] - r_g["f1"],  # Verlust im F1-Score
            "tpr1_random": r_g["tpr@1%fpr"],  # Erkennungsrate bei max. 1% Fehlalarmen (Random)
            "tpr1_logo": res["tpr@1%fpr"],  # Erkennungsrate bei max. 1% Fehlalarmen (LOGO)
            "delta_tpr1": res["tpr@1%fpr"] - r_g["tpr@1%fpr"],  # Verlust bei TPR@1%FPR
            "thr_random": r_g["threshold"],  # Val-Schwelle des Random-Modells
            "thr_logo": res["threshold"],  # Blinde Val-Schwelle des LOGO-Modells (ohne g gewählt)
        })

        # Einzelne Test-Scores dieses LOGO-Folds für spätere Analysen sichern
        score_frames.append(pd.DataFrame({
            "split": col,
            "essay_id": te["essay_id"].values,
            "label": te["label"].values,
            "generator": te["generator"].values,
            "score": s_te.astype(np.float32),
            "threshold": thr,
        }))

        # Fortschritt und wichtigsten Vergleich (LOGO vs. Random + Delta) im Terminal ausgeben
        print(f"[{col:12s}] AUC={res['roc_auc']:.4f} (rand={r_g['roc_auc']:.4f}, Δ={res['roc_auc'] - r_g['roc_auc']:+.4f})  "
              f"F1={res['f1']:.4f}  TPR@1%FPR={res['tpr@1%fpr']:.4f}  thr={thr:.3f}  ({dt:.1f}s)")

    # ------------------------------------------------------------------
    # 3. Shortcuts: Länge (linear & nicht-linear) + Prompt auf allen Splits
    # ------------------------------------------------------------------
    for kind in ("length_linear", "length_tree", "prompt"):  # Alle 3 Shortcut-Arten nacheinander prüfen
        thr_s, s_te_s = fit_predict_shortcut(kind, tr_r, va_r, te_r)  # Shortcut auf Random-Split trainieren & testen
        res_s = _eval_with_ci(te_r["label"], s_te_s, thr_s)  # Metriken des Shortcuts auf Random-Testset berechnen
        shortcut_rows.append({"model": kind, "split": "random", **res_s})  # Ergebnis für Random speichern

        for col, g in zip(logo_cols, generators):  # Denselben Shortcut auch auf jedem der 6 LOGO-Folds testen
            tr, va, te = get_fold(df, col)  # Train/Val/Test für diesen LOGO-Fold holen
            thr_l, s_te_l = fit_predict_shortcut(kind, tr, va, te)  # Shortcut trainieren (ohne Generator g)
            res_l = _eval_with_ci(te["label"], s_te_l, thr_l)  # Metriken des Shortcuts auf dem LOGO-Testset berechnen
            shortcut_rows.append({"model": kind, "split": col, **res_l})  # Ergebnis für diesen LOGO-Fold speichern

    # Gesammelte Zeilenlisten in pandas DataFrames (Tabellen) umwandeln
    baseline_df = pd.DataFrame(baseline_rows)
    paired_df = pd.DataFrame(paired_rows)

    # Macro-Durchschnitt über die 6 LOGO-Folds ergänzen (jeder Generator zählt gleich viel, unabhängig von seiner Größe)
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

    # Alle 5 Ergebnisdateien im Ordner results/week2/ als CSV speichern
    baseline_df.to_csv(RESULTS / "baseline_results.csv", index=False)
    paired_df.to_csv(RESULTS / "paired_comparison.csv", index=False)
    shortcut_df.to_csv(RESULTS / "shortcut_results.csv", index=False)
    top_ngrams.to_csv(RESULTS / "top_ngrams.csv", index=False)
    scores_df.to_csv(RESULTS / "test_scores.csv.gz", index=False, compression="gzip")  # Gzip-komprimiert, da groß

    # Kompakte Übersichtstabelle für den gepaarten Vergleich (Random vs. LOGO) im Terminal ausgeben
    print("\n--- Gepaarter Vergleich (TF-IDF + LR) ---")
    cols_show = ["generator", "auc_random", "auc_logo", "delta_auc", "f1_random", "f1_logo", "tpr1_random", "tpr1_logo"]
    print(paired_df[cols_show].round(4).to_string(index=False))

    # Kompakte Pivot-Tabelle: ROC-AUC der 3 Shortcuts direkt neben TF-IDF + LR ausgeben
    print("\n--- Shortcut-Vergleich (ROC-AUC) ---")
    piv = shortcut_df.pivot(index="split", columns="model", values="roc_auc")  # Zeilen = Splits, Spalten = Shortcut-Modelle
    piv["tfidf_lr"] = baseline_df.set_index("split")["roc_auc"]  # TF-IDF-Baseline als Vergleichsspalte daneben setzen
    order = ["random"] + logo_cols  # Feste Reihenfolge: erst Random, dann die 6 LOGO-Folds
    print(piv.loc[order].round(4).to_string())

    # Alle Ergebnis-Tabellen zurückgeben (praktisch, wenn run_all() aus einem Notebook importiert wird)
    return {
        "baseline": baseline_df,
        "paired": paired_df,
        "shortcuts": shortcut_df,
        "top_ngrams": top_ngrams,
    }


if __name__ == "__main__":  # Wird nur ausgeführt, wenn die Datei direkt gestartet wird (nicht beim Importieren)
    run_all()  # Gesamten Week-2-Lauf starten
