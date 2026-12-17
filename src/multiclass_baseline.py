"""Multi-Class Generator-Familien-Klassifikation mit TF-IDF + Logistischer Regression.

Untersucht, wie gut ein lineares Modell nicht nur Mensch vs. KI, sondern direkt
die einzelnen Modellfamilien (claude, cohere, falcon, gpt, llama2, mistral, palm)
unterscheiden kann – inklusive Vergleich gegen einen reinen Prompt-Shortcut.

Ausführung (aus Repo-Root oder src/):
    python src/multiclass_baseline.py

Eingaben:
    src/data/splits.csv  (nutzt den bestehenden random train/val/test Split)

Ausgaben in results/week4/multiclass/:
    summary.csv              – Accuracy, Macro-F1, Weighted-F1, OvR-AUC (All-8 & AI-only-7 + Prompt-Shortcut)
    per_class_all.csv        – Precision, Recall, F1, Support je Klasse (8 Klassen inkl. human)
    per_class_ai_only.csv    – Precision, Recall, F1, Support je KI-Familie (7 Klassen ohne human)
    confusion_all.csv        – Konfusionsmatrix (8×8, Testsplit)
    confusion_ai_only.csv    – Konfusionsmatrix (7×7, Testsplit)
    top_ngrams_per_class.csv – Top-10 positiv gewichtete Zeichen-n-Gramme je Familie
    test_predictions_all.csv.gz – Testvorhersagen + Klassenwahrscheinlichkeiten (All-8)
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

try:
    from tfidf import make_tfidf_vectorizer
except ImportError:
    from src.tfidf import make_tfidf_vectorizer

SEED = 42
ROOT = Path(__file__).resolve().parent.parent
SPLITS_CSV = ROOT / "src" / "data" / "splits.csv"
OUT = ROOT / "results" / "week4" / "multiclass"


def _evaluate_setting(
    df: pd.DataFrame,
    setting: str,
    exclude_human: bool = False,
) -> dict[str, object]:
    """Trainiert TF-IDF + Multinomial LR + Prompt-Shortcut auf einem Setting."""
    sub = df[df["generator"] != "human"].copy() if exclude_human else df.copy()
    train = sub[sub["random"] == "train"]
    val = sub[sub["random"] == "val"]
    test = sub[sub["random"] == "test"]
    classes = sorted(train["generator"].unique())

    # 1. TF-IDF (Zeichen-3–5-Gramme) strikt auf train fitten
    t0 = time.perf_counter()
    vec = make_tfidf_vectorizer()
    X_tr = vec.fit_transform(train["text"])
    X_va = vec.transform(val["text"])
    X_te = vec.transform(test["text"])

    clf = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)
    clf.fit(X_tr, train["generator"])
    runtime_s = time.perf_counter() - t0

    val_pred = clf.predict(X_va)
    test_pred = clf.predict(X_te)
    test_proba = clf.predict_proba(X_te)
    clf_classes = list(clf.classes_)

    y_va = val["generator"].to_numpy()
    y_te = test["generator"].to_numpy()

    summary_tfidf = {
        "setting": setting,
        "model": "TF-IDF + LR",
        "n_classes": len(classes),
        "n_train": len(train),
        "n_test": len(test),
        "val_accuracy": float(accuracy_score(y_va, val_pred)),
        "val_macro_f1": float(f1_score(y_va, val_pred, average="macro")),
        "test_accuracy": float(accuracy_score(y_te, test_pred)),
        "test_macro_f1": float(f1_score(y_te, test_pred, average="macro")),
        "test_weighted_f1": float(f1_score(y_te, test_pred, average="weighted")),
        "test_ovr_auc_macro": float(
            roc_auc_score(y_te, test_proba, multi_class="ovr", average="macro", labels=clf_classes)
        ),
        "test_log_loss": float(log_loss(y_te, np.clip(test_proba, 1e-6, 1 - 1e-6), labels=clf_classes)),
        "runtime_s": round(runtime_s, 2),
    }

    # 2. Prompt-only Shortcut zum Vergleich (wie viel verrät allein der Prompt?)
    prompt_clf = make_pipeline(
        OneHotEncoder(handle_unknown="ignore"),
        LogisticRegression(C=1.0, max_iter=1000, random_state=SEED),
    )
    prompt_clf.fit(train[["prompt_name"]], train["generator"])
    p_val_pred = prompt_clf.predict(val[["prompt_name"]])
    p_te_pred = prompt_clf.predict(test[["prompt_name"]])
    p_te_proba = prompt_clf.predict_proba(test[["prompt_name"]])
    p_classes = list(prompt_clf.named_steps["logisticregression"].classes_)

    summary_prompt = {
        "setting": setting,
        "model": "Prompt shortcut",
        "n_classes": len(classes),
        "n_train": len(train),
        "n_test": len(test),
        "val_accuracy": float(accuracy_score(y_va, p_val_pred)),
        "val_macro_f1": float(f1_score(y_va, p_val_pred, average="macro")),
        "test_accuracy": float(accuracy_score(y_te, p_te_pred)),
        "test_macro_f1": float(f1_score(y_te, p_te_pred, average="macro")),
        "test_weighted_f1": float(f1_score(y_te, p_te_pred, average="weighted")),
        "test_ovr_auc_macro": float(
            roc_auc_score(y_te, p_te_proba, multi_class="ovr", average="macro", labels=p_classes)
        ),
        "test_log_loss": float(log_loss(y_te, np.clip(p_te_proba, 1e-6, 1 - 1e-6), labels=p_classes)),
        "runtime_s": 0.0,
    }

    # 3. Per-Class Report (inkl. OvR ROC-AUC & OvR PR-AUC) & Konfusionsmatrix
    rep = classification_report(y_te, test_pred, labels=clf_classes, output_dict=True, zero_division=0)
    per_class = pd.DataFrame([
        {
            "generator": c,
            "ovr_roc_auc": float(roc_auc_score((y_te == c).astype(int), test_proba[:, i])),
            "ovr_pr_auc": float(average_precision_score((y_te == c).astype(int), test_proba[:, i])),
            "precision": rep[c]["precision"],
            "recall": rep[c]["recall"],
            "f1": rep[c]["f1-score"],
            "support": int(rep[c]["support"]),
        }
        for i, c in enumerate(clf_classes)
    ])

    cm = pd.DataFrame(
        confusion_matrix(y_te, test_pred, labels=clf_classes),
        index=pd.Index(clf_classes, name="true"),
        columns=clf_classes,
    )

    # 4. Top-10 Zeichen-n-Gramme pro Modellfamilie
    feat_names = vec.get_feature_names_out()
    ngram_rows = []
    for idx_c, c in enumerate(clf_classes):
        coefs = clf.coef_[idx_c]
        top_idx = np.argsort(coefs)[-10:][::-1]
        for rank, fi in enumerate(top_idx, start=1):
            ngram_rows.append({
                "setting": setting,
                "generator": c,
                "rank": rank,
                "ngram": feat_names[fi],
                "weight": float(coefs[fi]),
            })

    preds_df = pd.DataFrame({
        "essay_id": test["essay_id"].values,
        "true_generator": y_te,
        "pred_generator": test_pred,
        "correct": (y_te == test_pred),
        "max_prob": test_proba.max(axis=1).astype(np.float32),
        **{f"prob_{c}": test_proba[:, i].astype(np.float32) for i, c in enumerate(clf_classes)},
    })

    return {
        "summaries": [summary_tfidf, summary_prompt],
        "per_class": per_class,
        "confusion": cm,
        "top_ngrams": pd.DataFrame(ngram_rows),
        "predictions": preds_df,
    }


def run_all() -> dict[str, pd.DataFrame]:
    df = pd.read_csv(SPLITS_CSV, usecols=["essay_id", "text", "label", "generator", "prompt_name", "random"])

    res_all = _evaluate_setting(df, setting="all_8_classes", exclude_human=False)
    res_ai = _evaluate_setting(df, setting="ai_only_7_classes", exclude_human=True)

    summary_df = pd.DataFrame([*res_all["summaries"], *res_ai["summaries"]])
    top_ngrams_df = pd.concat([res_all["top_ngrams"], res_ai["top_ngrams"]], ignore_index=True)

    OUT.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(OUT / "summary.csv", index=False)
    res_all["per_class"].to_csv(OUT / "per_class_all.csv", index=False)
    res_ai["per_class"].to_csv(OUT / "per_class_ai_only.csv", index=False)
    res_all["confusion"].to_csv(OUT / "confusion_all.csv")
    res_ai["confusion"].to_csv(OUT / "confusion_ai_only.csv")
    top_ngrams_df.to_csv(OUT / "top_ngrams_per_class.csv", index=False)
    res_all["predictions"].to_csv(OUT / "test_predictions_all.csv.gz", index=False, compression="gzip")

    print("=== Multi-Class Summary (TF-IDF + LR vs. Prompt-Shortcut) ===")
    print(
        summary_df[
            ["setting", "model", "n_classes", "test_accuracy", "test_macro_f1", "test_ovr_auc_macro", "test_log_loss", "runtime_s"]
        ].to_string(index=False, float_format=lambda x: f"{x:.4f}")
    )

    print("\n=== Per-Class Test Metrics: All 8 Classes (inkl. human) ===")
    print(res_all["per_class"].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n=== Per-Class Test Metrics: AI-only 7 Classes (ohne human) ===")
    print(res_ai["per_class"].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n=== Confusion Matrix (All 8 Classes, Zeilen=True, Spalten=Pred) ===")
    print(res_all["confusion"].to_string())

    print("\n=== Confusion Matrix (AI-only 7 Classes, Zeilen=True, Spalten=Pred) ===")
    print(res_ai["confusion"].to_string())

    print(f"\nGespeichert nach: {OUT}")
    return {
        "summary": summary_df,
        "per_class_all": res_all["per_class"],
        "per_class_ai_only": res_ai["per_class"],
        "confusion_all": res_all["confusion"],
        "confusion_ai_only": res_ai["confusion"],
    }


if __name__ == "__main__":
    run_all()
