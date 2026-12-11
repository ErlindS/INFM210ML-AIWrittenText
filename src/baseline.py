"""Week 2: TF-IDF-Baseline, LOGO-Folds, Shortcut-Checks & Label-Permutationstest.

Ausführung (aus dem Repo-Root oder aus src/):
    python src/baseline.py                 # Random + alle LOGO-Folds + Shortcuts (speichert nach results/week2/)
    python src/baseline.py --quick         # Minimaler TF-IDF-Check auf dem Random-Split
    python src/baseline.py --permutation   # Sanity-Check: Trainingslabels zufällig mischen (~0.50 AUC)
    python src/baseline.py --all           # Volle Baseline + Label-Permutationstest
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from logistic_classifier import make_logistic_classifier
    from tfidf import make_tfidf_vectorizer
    from utils.metrics import bootstrap_auc_ci, choose_threshold, evaluate
except ImportError:
    from src.logistic_classifier import make_logistic_classifier
    from src.tfidf import make_tfidf_vectorizer
    from src.utils.metrics import bootstrap_auc_ci, choose_threshold, evaluate

SEED = 42
SPLITS_CSV = Path(__file__).resolve().parent / "data" / "splits.csv"
RESULTS = Path(__file__).resolve().parent.parent / "results" / "week2"

# Anzahl der zufälligen Bootstrap-Wiederholungen für das 95%-Konfidenzintervall der ROC-AUC
N_BOOT = 1000
VALID_PARTITIONS = ("train", "val", "test", "unused")


def load_splits(csv_path: Path = SPLITS_CSV) -> pd.DataFrame:
    """Lädt die vorbereiteten Splits inkl. Volltext aus `src/data/splits.csv`."""
    return pd.read_csv(csv_path)


def get_fold(df: pd.DataFrame, split: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Gibt `(train, val, test)` für eine Split-Spalte (`random` oder `logo_*`) zurück."""
    return (
        df[df[split] == "train"],
        df[df[split] == "val"],
        df[df[split] == "test"],
    )


def _eval_with_ci(y, scores, threshold: float) -> dict:
    """Berechnet Evaluationsmetriken + 95%-Bootstrap-KI für ROC-AUC."""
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
    t0 = time.perf_counter()
    vec = make_tfidf_vectorizer()
    X_tr = vec.fit_transform(train["text"])
    X_va = vec.transform(val["text"])
    X_te = vec.transform(test["text"])

    clf = make_logistic_classifier()
    clf.fit(X_tr, train["label"])

    s_va = clf.predict_proba(X_va)[:, 1]
    s_te = clf.predict_proba(X_te)[:, 1]
    thr = choose_threshold(val["label"], s_va)
    elapsed = time.perf_counter() - t0
    return vec, clf, thr, s_va, s_te, elapsed


def fit_predict_shortcut(kind: str, train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame):
    """Shortcut-Modelle auf exakt denselben Splits + Val-Schwelle."""
    if kind == "length_linear":
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=SEED))
        X_tr, X_va, X_te = train[["n_words"]], val[["n_words"]], test[["n_words"]]
    elif kind == "length_tree":
        model = HistGradientBoostingClassifier(max_depth=3, random_state=SEED)
        X_tr, X_va, X_te = train[["n_words"]], val[["n_words"]], test[["n_words"]]
    elif kind == "prompt":
        model = make_pipeline(
            OneHotEncoder(handle_unknown="ignore"),
            make_logistic_classifier(),
        )
        X_tr, X_va, X_te = train[["prompt_name"]], val[["prompt_name"]], test[["prompt_name"]]
    else:
        raise ValueError(f"Unknown shortcut kind: {kind}")

    model.fit(X_tr, train["label"])
    s_va = model.predict_proba(X_va)[:, 1]
    s_te = model.predict_proba(X_te)[:, 1]
    thr = choose_threshold(val["label"], s_va)
    return thr, s_te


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
        print(
            f"[random]      AUC={res_r['roc_auc']:.4f} "
            f"[{res_r['roc_auc_ci_lo']:.4f}, {res_r['roc_auc_ci_hi']:.4f}]  "
            f"F1={res_r['f1']:.4f}  TPR@1%FPR={res_r['tpr@1%fpr']:.4f}  thr={thr_r:.3f}  ({dt_r:.1f}s)"
        )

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
            print(
                f"[{col:12s}] AUC={res['roc_auc']:.4f} "
                f"(rand={r_g['roc_auc']:.4f}, Δ={res['roc_auc'] - r_g['roc_auc']:+.4f})  "
                f"F1={res['f1']:.4f}  TPR@1%FPR={res['tpr@1%fpr']:.4f}  thr={thr:.3f}  ({dt:.1f}s)"
            )

    # ------------------------------------------------------------------
    # 3. Shortcuts: Länge (linear & nicht-linear) + Prompt auf allen Splits
    # ------------------------------------------------------------------
    for kind in ("length_linear", "length_tree", "prompt"):
        thr_s, s_te_s = fit_predict_shortcut(kind, tr_r, va_r, te_r)
        res_s = _eval_with_ci(te_r["label"], s_te_s, thr_s)
        shortcut_rows.append({"model": kind, "split": "random", **res_s})
        if verbose:
            print(f"[shortcut:{kind:13s} | random]       AUC={res_s['roc_auc']:.4f}  F1={res_s['f1']:.4f}")

        for col in logo_cols:
            tr, va, te = get_fold(essays, col)
            thr_l, s_te_l = fit_predict_shortcut(kind, tr, va, te)
            res_l = _eval_with_ci(te["label"], s_te_l, thr_l)
            shortcut_rows.append({"model": kind, "split": col, **res_l})
            if verbose:
                print(f"[shortcut:{kind:13s} | {col:12s}] AUC={res_l['roc_auc']:.4f}  F1={res_l['f1']:.4f}")

    baseline_df = pd.DataFrame(baseline_rows)
    paired_df = pd.DataFrame(paired_rows)

    # Macro-Durchschnitt über alle LOGO-Folds ergänzen
    macro = {
        "generator": "macro_avg",
        "n_test_human": int(paired_df["n_test_human"].mean()),
        "n_test_ai": int(paired_df["n_test_ai"].mean()),
    }
    for c in [
        "auc_random", "auc_logo", "delta_auc",
        "f1_random", "f1_logo", "delta_f1",
        "tpr1_random", "tpr1_logo", "delta_tpr1",
        "thr_random", "thr_logo",
    ]:
        macro[c] = float(paired_df[c].mean())
    paired_df = pd.concat([paired_df, pd.DataFrame([macro])], ignore_index=True)

    shortcut_df = pd.DataFrame(shortcut_rows)
    scores_df = pd.concat(score_frames, ignore_index=True)

    return {
        "baseline_results": baseline_df,
        "paired_comparison": paired_df,
        "shortcut_results": shortcut_df,
        "top_ngrams": top_ngrams,
        "test_scores": scores_df,
    }


def save_results(results: dict[str, pd.DataFrame], out_dir: Path = RESULTS) -> None:
    """Speichert alle Baseline-Tabellen und Test-Scores nach `results/week2/`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ("baseline_results", "paired_comparison", "shortcut_results", "top_ngrams"):
        results[name].to_csv(out_dir / f"{name}.csv", index=False)
    results["test_scores"].to_csv(out_dir / "test_scores.csv.gz", index=False, compression="gzip")


def run_tfidf(split_col: str = "random") -> float:
    """Minimaler TF-IDF + LR Durchlauf auf einem einzelnen Split."""
    df = load_splits()
    train, val, test = get_fold(df, split_col)

    # 1. TF-IDF NUR auf train fitten
    vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), lowercase=False, min_df=2)
    X_train = vec.fit_transform(train["text"])
    X_val = vec.transform(val["text"])
    X_test = vec.transform(test["text"])

    # 2. Modell auf train trainieren
    clf = LogisticRegression(C=1.0, max_iter=1000)
    clf.fit(X_train, train["label"])

    # 3. ROC-AUC
    val_scores = clf.predict_proba(X_val)[:, 1]
    test_scores = clf.predict_proba(X_test)[:, 1]

    val_auc = roc_auc_score(val["label"], val_scores)
    test_auc = roc_auc_score(test["label"], test_scores)

    print(f"[{split_col}] Val ROC-AUC:  {val_auc:.4f}")
    print(f"[{split_col}] Test ROC-AUC: {test_auc:.4f}")
    return float(test_auc)


def run_label_permutation_test(
    split_col: str = "random",
    n_repeats: int = 5,
    seed: int = SEED,
) -> list[float]:
    """Sanity-Check: Trainingslabels zufällig mischen -> Test-AUC muss ~0.50 sein."""
    df = load_splits()
    train, _, test = get_fold(df, split_col)

    # TF-IDF ist unüberwacht (sieht keine Labels) -> einmal auf train fitten
    vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), lowercase=False, min_df=2)
    X_train = vec.fit_transform(train["text"])
    X_test = vec.transform(test["text"])

    y_train = train["label"].to_numpy()
    y_test = test["label"].to_numpy()
    rng = np.random.default_rng(seed)

    aucs: list[float] = []
    for i in range(n_repeats):
        y_perm = rng.permutation(y_train)
        clf = LogisticRegression(C=1.0, max_iter=1000)
        clf.fit(X_train, y_perm)
        test_scores = clf.predict_proba(X_test)[:, 1]
        auc = float(roc_auc_score(y_test, test_scores))
        aucs.append(auc)
        print(f"[{split_col} | perm {i + 1}/{n_repeats}] Test ROC-AUC: {auc:.4f}")

    mean_auc = float(np.mean(aucs))
    std_auc = float(np.std(aucs))
    print(f"[{split_col} | permutation summary] Mean ROC-AUC = {mean_auc:.4f} ± {std_auc:.4f}")
    return aucs


def main() -> None:
    parser = argparse.ArgumentParser(description="Week 2 TF-IDF Baseline, LOGO-Folds & Shortcuts")
    parser.add_argument("--quick", action="store_true", help="Nur minimaler TF-IDF-Run auf dem Random-Split")
    parser.add_argument("--permutation", action="store_true", help="Nur Label-Permutationstest ausführen")
    parser.add_argument("--all", action="store_true", help="Volle Baseline (Random + LOGO + Shortcuts) + Permutationstest")
    parser.add_argument("--split", default="random", help="Split-Spalte für --quick / --permutation")
    parser.add_argument("--no-save", action="store_true", help="Ergebnisse nicht nach results/week2/ schreiben")
    args = parser.parse_args()

    if args.quick:
        run_tfidf(args.split)
        return
    if args.permutation:
        run_label_permutation_test(args.split)
        return

    essays = load_splits()
    results = evaluate_baseline(essays, verbose=True)
    if not args.no_save:
        save_results(results)
        print(f"\nErgebnisse gespeichert unter: {RESULTS}")

    if args.all:
        print()
        run_label_permutation_test(args.split)


if __name__ == "__main__":
    main()
