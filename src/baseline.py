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
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data_utils import SEED, get_fold, load_splits
from metrics import bootstrap_auc_ci, choose_threshold, evaluate

RESULTS = Path(__file__).resolve().parent.parent / "results" / "week2"

# Feste Hyperparameter für die transparente Baseline (kein Tuning auf Test)
TFIDF_PARAMS = dict(
    analyzer="char_wb",
    ngram_range=(3, 5),
    min_df=5,
    sublinear_tf=True,
    max_features=200_000,
    dtype=np.float32,
)
LR_PARAMS = dict(
    C=1.0,
    max_iter=1000,
    random_state=SEED,
)
N_BOOT = 1000


def _eval_with_ci(y, scores, threshold: float) -> dict:
    res = evaluate(y, scores, threshold)
    lo, hi = bootstrap_auc_ci(y, scores, n_boot=N_BOOT, seed=SEED)
    res["roc_auc_ci_lo"] = float(lo)
    res["roc_auc_ci_hi"] = float(hi)
    return res


def fit_predict_tfidf_lr(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame):
    """Fittet TF-IDF ausschließlich auf `train` (kein Leakage), trainiert LR,
    wählt Schwelle auf `val` und liefert Scores auf `val` und `test`."""
    t0 = time.perf_counter()
    vec = TfidfVectorizer(**TFIDF_PARAMS)
    X_tr = vec.fit_transform(train["text"])
    X_va = vec.transform(val["text"])
    X_te = vec.transform(test["text"])

    clf = LogisticRegression(**LR_PARAMS)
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
            LogisticRegression(max_iter=1000, random_state=SEED),
        )
        X_tr, X_va, X_te = train[["prompt_name"]], val[["prompt_name"]], test[["prompt_name"]]
    else:
        raise ValueError(f"Unknown shortcut kind: {kind}")

    model.fit(X_tr, train["label"])
    s_va = model.predict_proba(X_va)[:, 1]
    s_te = model.predict_proba(X_te)[:, 1]
    thr = choose_threshold(val["label"], s_va)
    return thr, s_te


def run_all() -> dict[str, pd.DataFrame]:
    RESULTS.mkdir(parents=True, exist_ok=True)
    df = load_splits()
    logo_cols = sorted(c for c in df.columns if c.startswith("logo_"))
    generators = [c.removeprefix("logo_") for c in logo_cols]

    baseline_rows = []
    paired_rows = []
    shortcut_rows = []
    score_frames = []

    # ------------------------------------------------------------------
    # 1. Random-Split: TF-IDF + LR (gesamt + gepaart pro Generator)
    # ------------------------------------------------------------------
    tr_r, va_r, te_r = get_fold(df, "random")
    vec_r, clf_r, thr_r, _, s_te_r, dt_r = fit_predict_tfidf_lr(tr_r, va_r, te_r)
    res_r = _eval_with_ci(te_r["label"], s_te_r, thr_r)
    baseline_rows.append({"split": "random", "setting": "random_all", "runtime_s": round(dt_r, 2), **res_r})
    print(f"[random]      AUC={res_r['roc_auc']:.4f} [{res_r['roc_auc_ci_lo']:.4f}, {res_r['roc_auc_ci_hi']:.4f}]  "
          f"F1={res_r['f1']:.4f}  TPR@1%FPR={res_r['tpr@1%fpr']:.4f}  thr={thr_r:.3f}  ({dt_r:.1f}s)")

    score_frames.append(pd.DataFrame({
        "split": "random",
        "essay_id": te_r["essay_id"].values,
        "label": te_r["label"].values,
        "generator": te_r["generator"].values,
        "score": s_te_r.astype(np.float32),
        "threshold": thr_r,
    }))

    # Top Zeichen-n-Gramme aus dem Random-Split-Modell
    feat_names = vec_r.get_feature_names_out()
    coefs = clf_r.coef_[0]
    top_ai_idx = np.argsort(coefs)[-20:][::-1]
    top_hu_idx = np.argsort(coefs)[:20]
    top_ngrams = pd.DataFrame([
        *[{"direction": "AI (+)", "rank": r + 1, "ngram": feat_names[i], "weight": float(coefs[i])}
          for r, i in enumerate(top_ai_idx)],
        *[{"direction": "Human (-)", "rank": r + 1, "ngram": feat_names[i], "weight": float(coefs[i])}
          for r, i in enumerate(top_hu_idx)],
    ])

    # Gepaarte Random-Ergebnisse pro Generator (identische Testzeilen wie LOGO!)
    rand_by_gen = {}
    for g in generators:
        mask = te_r["generator"].isin(["human", g]).values
        sub = te_r[mask]
        sub_s = s_te_r[mask]
        rand_by_gen[g] = _eval_with_ci(sub["label"], sub_s, thr_r)

    # ------------------------------------------------------------------
    # 2. Alle 6 LOGO-Folds: TF-IDF + LR
    # ------------------------------------------------------------------
    for col, g in zip(logo_cols, generators):
        tr, va, te = get_fold(df, col)
        _, _, thr, _, s_te, dt = fit_predict_tfidf_lr(tr, va, te)
        res = _eval_with_ci(te["label"], s_te, thr)
        baseline_rows.append({"split": col, "setting": "logo", "runtime_s": round(dt, 2), **res})

        r_g = rand_by_gen[g]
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

        score_frames.append(pd.DataFrame({
            "split": col,
            "essay_id": te["essay_id"].values,
            "label": te["label"].values,
            "generator": te["generator"].values,
            "score": s_te.astype(np.float32),
            "threshold": thr,
        }))

        print(f"[{col:12s}] AUC={res['roc_auc']:.4f} (rand={r_g['roc_auc']:.4f}, Δ={res['roc_auc'] - r_g['roc_auc']:+.4f})  "
              f"F1={res['f1']:.4f}  TPR@1%FPR={res['tpr@1%fpr']:.4f}  thr={thr:.3f}  ({dt:.1f}s)")

    # ------------------------------------------------------------------
    # 3. Shortcuts: Länge (linear & nicht-linear) + Prompt auf allen Splits
    # ------------------------------------------------------------------
    for kind in ("length_linear", "length_tree", "prompt"):
        thr_s, s_te_s = fit_predict_shortcut(kind, tr_r, va_r, te_r)
        res_s = _eval_with_ci(te_r["label"], s_te_s, thr_s)
        shortcut_rows.append({"model": kind, "split": "random", **res_s})

        for col, g in zip(logo_cols, generators):
            tr, va, te = get_fold(df, col)
            thr_l, s_te_l = fit_predict_shortcut(kind, tr, va, te)
            res_l = _eval_with_ci(te["label"], s_te_l, thr_l)
            shortcut_rows.append({"model": kind, "split": col, **res_l})

    baseline_df = pd.DataFrame(baseline_rows)
    paired_df = pd.DataFrame(paired_rows)

    # Macro-Durchschnitt über die 6 LOGO-Folds ergänzen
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

    baseline_df.to_csv(RESULTS / "baseline_results.csv", index=False)
    paired_df.to_csv(RESULTS / "paired_comparison.csv", index=False)
    shortcut_df.to_csv(RESULTS / "shortcut_results.csv", index=False)
    top_ngrams.to_csv(RESULTS / "top_ngrams.csv", index=False)
    scores_df.to_csv(RESULTS / "test_scores.csv.gz", index=False, compression="gzip")

    print("\n--- Gepaarter Vergleich (TF-IDF + LR) ---")
    cols_show = ["generator", "auc_random", "auc_logo", "delta_auc", "f1_random", "f1_logo", "tpr1_random", "tpr1_logo"]
    print(paired_df[cols_show].round(4).to_string(index=False))

    print("\n--- Shortcut-Vergleich (ROC-AUC) ---")
    piv = shortcut_df.pivot(index="split", columns="model", values="roc_auc")
    piv["tfidf_lr"] = baseline_df.set_index("split")["roc_auc"]
    order = ["random"] + logo_cols
    print(piv.loc[order].round(4).to_string())

    return {
        "baseline": baseline_df,
        "paired": paired_df,
        "shortcuts": shortcut_df,
        "top_ngrams": top_ngrams,
    }


if __name__ == "__main__":
    run_all()
