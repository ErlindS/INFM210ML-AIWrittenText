"""Week 4: LOGO-Evaluation, schärfere Metriken, Kalibrierung & Fehleranalyse.

Ausführung (aus Repo-Root oder src/):
    python src/analyze_week4.py

Eingaben:
    results/week2/test_scores.csv.gz              – TF-IDF + LR Test-Scores (random + 6 LOGO)
    results/week3/distilroberta_test_scores.csv.gz – DistilRoBERTa Test-Scores (random + 6 LOGO)
    src/data/splits.csv                           – bereinigte Essays (text, prompt_name, n_words)
    src/data/daigt_v2/train_v2_drcat_02.csv       – Rohdaten (für exakte Sub-Sources)

Ausgaben in results/week4/:
    sharper_metrics.csv      – ROC-AUC, PR-AUC, F1, TPR@1%/0.1%FPR, Log-Loss, Brier, ECE + Konfusion
    logo_summary.csv         – gepaarter Vergleich random(g) vs. logo_g für alle 6 Generatoren + Macro
    error_overlap.csv        – Fehlerüberlappung LR vs. RoBERTa (FP, FN, gesamt) je Split
    errors_by_length.csv     – Leistung & Fehlerraten nach Wortlängen-Bins (Truncation-Check)
    errors_by_subsource.csv  – FN-Raten pro exakter LLM-Sub-Source in den LOGO-Folds
    errors_by_prompt.csv     – FP-/FN-Raten pro Prompt (Random & LOGO)
    hard_errors_examples.csv – Konkrete schwierige FP/FN-Beispiele für die qualitative Fehleranalyse
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    roc_auc_score,
    roc_curve,
)

ROOT = Path(__file__).resolve().parent.parent
LR_SCORES = ROOT / "results" / "week2" / "test_scores.csv.gz"
ROB_SCORES = ROOT / "results" / "week3" / "distilroberta_test_scores.csv.gz"
SPLITS_CSV = ROOT / "src" / "data" / "splits.csv"
RAW_CSV = ROOT / "src" / "data" / "daigt_v2" / "train_v2_drcat_02.csv"
OUT = ROOT / "results" / "week4"

SPLITS = [
    "random",
    "logo_claude",
    "logo_falcon",
    "logo_gpt",
    "logo_llama2",
    "logo_mistral",
    "logo_palm",
]
LOGO_SPLITS = SPLITS[1:]

_TRAILING_WS = re.compile(r"[ \t]+\n")
_MANY_NEWLINES = re.compile(r"\n{3,}")


def _clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ")
    text = _TRAILING_WS.sub("\n", text)
    text = _MANY_NEWLINES.sub("\n\n", text)
    return text.strip()


def tpr_at_fpr(y: np.ndarray, score: np.ndarray, max_fpr: float) -> float:
    fpr, tpr, _ = roc_curve(y, score)
    return float(tpr[fpr <= max_fpr].max())


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """ECE mit gleichbreiten Wahrscheinlichkeits-Bins in [0, 1]."""
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (p >= lo) & (p <= hi if hi == 1.0 else p < hi)
        if mask.any():
            ece += (mask.sum() / n) * abs(y[mask].mean() - p[mask].mean())
    return float(ece)


def compute_metrics(y: np.ndarray, score: np.ndarray, thr: float) -> dict[str, float | int]:
    """Berechnet alle Metriken + Konfusionsmatrix für ein Modell."""
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    p_clip = np.clip(score, 1e-6, 1.0 - 1e-6)
    pred = score >= thr

    tp = int(np.sum(pred & (y == 1)))
    fn = int(np.sum((~pred) & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    tn = int(np.sum((~pred) & (y == 0)))

    return {
        "roc_auc": float(roc_auc_score(y, score)),
        "pr_auc": float(average_precision_score(y, score)),
        "f1": float(f1_score(y, pred)),
        "tpr@1%fpr": tpr_at_fpr(y, score, 0.01),
        "tpr@0.1%fpr": tpr_at_fpr(y, score, 0.001),
        "log_loss": float(log_loss(y, p_clip, labels=[0, 1])),
        "brier": float(brier_score_loss(y, p_clip)),
        "ece": expected_calibration_error(y, p_clip, n_bins=10),
        "threshold": float(thr),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "total_errors": fp + fn,
        "fn_rate": float(fn / (tp + fn)) if (tp + fn) else 0.0,
        "fp_rate": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "n": int(len(y)),
        "n_ai": int(y.sum()),
    }


def _load_source_map() -> pd.Series | None:
    """Ordnet jeder `essay_id` die exakte Roh-`source` aus DAIGT v2 zu."""
    if not RAW_CSV.exists():
        return None
    raw = pd.read_csv(RAW_CSV, usecols=["text", "source"])
    ids = raw["text"].map(lambda t: hashlib.sha1(_clean_text(str(t)).encode("utf-8")).hexdigest()[:16])
    raw = raw.assign(essay_id=ids).drop_duplicates("essay_id")
    return raw.set_index("essay_id")["source"]


def load_paired_with_meta() -> pd.DataFrame:
    """Verknüpft LR- und RoBERTa-Test-Scores mit Essay-Metadaten (splits.csv + source)."""
    lr = pd.read_csv(LR_SCORES)
    rob = pd.read_csv(ROB_SCORES)
    df = lr.merge(rob, on=["split", "essay_id"], suffixes=("_lr", "_rob"), validate="one_to_one")
    assert len(df) == len(lr) == len(rob), "Testzeilen von LR und RoBERTa weichen ab"
    assert (df["label_lr"] == df["label_rob"]).all()
    assert (df["generator_lr"] == df["generator_rob"]).all()
    df = df.rename(columns={"label_lr": "label", "generator_lr": "generator"}).drop(
        columns=["label_rob", "generator_rob"]
    )

    meta = pd.read_csv(SPLITS_CSV, usecols=["essay_id", "text", "prompt_name", "n_words"])
    df = df.merge(meta, on="essay_id", how="left", validate="many_to_one")
    assert df["text"].notna().all(), "Fehlende Texte nach Join mit splits.csv"

    source_map = _load_source_map()
    if source_map is not None:
        df["source"] = df["essay_id"].map(source_map).fillna("unknown")
    else:
        df["source"] = df["generator"]

    df["pred_lr"] = (df["score_lr"] >= df["threshold_lr"]).astype(int)
    df["pred_rob"] = (df["score_rob"] >= df["threshold_rob"]).astype(int)
    df["err_lr"] = df["pred_lr"] != df["label"]
    df["err_rob"] = df["pred_rob"] != df["label"]
    return df


def build_sharper_metrics(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for split in SPLITS:
        d = df[df["split"] == split]
        y = d["label"].to_numpy()
        for model, s_col, t_col in (
            ("TF-IDF + LR", "score_lr", "threshold_lr"),
            ("DistilRoBERTa", "score_rob", "threshold_rob"),
        ):
            m = compute_metrics(y, d[s_col].to_numpy(), float(d[t_col].iloc[0]))
            rows.append({"split": split, "model": model, **m})
    res = pd.DataFrame(rows)

    # Macro-Durchschnitt über die 6 LOGO-Folds pro Modell ergänzen
    metric_cols = [
        "roc_auc", "pr_auc", "f1", "tpr@1%fpr", "tpr@0.1%fpr",
        "log_loss", "brier", "ece", "threshold", "fn_rate", "fp_rate",
    ]
    sum_cols = ["tp", "fp", "fn", "tn", "total_errors", "n", "n_ai"]
    macro_rows = []
    for model in ("TF-IDF + LR", "DistilRoBERTa"):
        sub = res[(res["model"] == model) & (res["split"].isin(LOGO_SPLITS))]
        row: dict[str, object] = {"split": "logo_macro", "model": model}
        for c in metric_cols:
            row[c] = float(sub[c].mean())
        for c in sum_cols:
            row[c] = int(sub[c].sum())
        macro_rows.append(row)
    return pd.concat([res, pd.DataFrame(macro_rows)], ignore_index=True)


def build_logo_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Gepaarter Vergleich random(g) vs. logo_g für alle 6 Generatoren + Macro-Mittel."""
    rows = []
    keys = ["roc_auc", "pr_auc", "f1", "tpr@1%fpr", "tpr@0.1%fpr", "log_loss", "brier", "ece"]
    for split in LOGO_SPLITS:
        g = split.removeprefix("logo_")
        logo = df[df["split"] == split].set_index("essay_id")
        rand = df[(df["split"] == "random") & df["generator"].isin(["human", g])].set_index("essay_id")
        rand = rand.loc[logo.index]
        y = logo["label"].to_numpy()

        m_rlr = compute_metrics(y, rand["score_lr"].to_numpy(), float(rand["threshold_lr"].iloc[0]))
        m_llr = compute_metrics(y, logo["score_lr"].to_numpy(), float(logo["threshold_lr"].iloc[0]))
        m_rrob = compute_metrics(y, rand["score_rob"].to_numpy(), float(rand["threshold_rob"].iloc[0]))
        m_lrob = compute_metrics(y, logo["score_rob"].to_numpy(), float(logo["threshold_rob"].iloc[0]))

        row: dict[str, object] = {
            "generator": g,
            "n_human": int((y == 0).sum()),
            "n_ai": int(y.sum()),
            "err_logo_lr": m_llr["total_errors"],
            "err_logo_rob": m_lrob["total_errors"],
            "fn_logo_lr": m_llr["fn"],
            "fn_logo_rob": m_lrob["fn"],
            "fp_logo_lr": m_llr["fp"],
            "fp_logo_rob": m_lrob["fp"],
        }
        for k in keys:
            row[f"{k}_rand_lr"] = m_rlr[k]
            row[f"{k}_logo_lr"] = m_llr[k]
            row[f"gap_{k}_lr"] = m_llr[k] - m_rlr[k]
            row[f"{k}_rand_rob"] = m_rrob[k]
            row[f"{k}_logo_rob"] = m_lrob[k]
            row[f"gap_{k}_rob"] = m_lrob[k] - m_rrob[k]
            row[f"delta_logo_{k}"] = m_lrob[k] - m_llr[k]
        rows.append(row)

    out = pd.DataFrame(rows)
    macro: dict[str, object] = {"generator": "macro_avg"}
    for c in out.columns:
        if c == "generator":
            continue
        if c.startswith(("n_", "err_", "fn_", "fp_")):
            macro[c] = int(out[c].sum())
        else:
            macro[c] = float(out[c].mean())
    return pd.concat([out, pd.DataFrame([macro])], ignore_index=True)


def build_error_overlap(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for split in SPLITS:
        d = df[df["split"] == split]
        for subset, mask in (
            ("all", np.ones(len(d), dtype=bool)),
            ("ai_fn", (d["label"] == 1).to_numpy()),
            ("human_fp", (d["label"] == 0).to_numpy()),
        ):
            sub = d[mask]
            el = sub["err_lr"].to_numpy()
            er = sub["err_rob"].to_numpy()
            n_lr = int(el.sum())
            n_rob = int(er.sum())
            rows.append({
                "split": split,
                "subset": subset,
                "n": int(len(sub)),
                "both_wrong": int((el & er).sum()),
                "only_lr_wrong": int((el & ~er).sum()),
                "only_rob_wrong": int((~el & er).sum()),
                "both_right": int((~el & ~er).sum()),
                "n_lr_wrong": n_lr,
                "n_rob_wrong": n_rob,
                "error_reduction_pct": float(100.0 * (n_rob - n_lr) / n_lr) if n_lr else 0.0,
            })
    return pd.DataFrame(rows)


def build_errors_by_length(df: pd.DataFrame) -> pd.DataFrame:
    """Prüft Längen- & 512-Token-Truncation-Effekt (~400 Wörter ≈ 512 RoBERTa-Tokens)."""
    bins = [0, 250, 400, 550, 10_000]
    labels = ["<250w", "250-399w", "400-549w", "550+w"]

    rows = []
    subsets = [
        ("random", df[df["split"] == "random"]),
        ("logo_pooled", df[df["split"].isin(LOGO_SPLITS)]),
    ]
    for scope, sub in subsets:
        sub = sub.copy()
        sub["length_bin"] = pd.cut(sub["n_words"], bins=bins, labels=labels, right=False)
        # Zusätzlich binärer Truncation-Proxy: <=400w (passt i. d. R. in 512 Tokens) vs. >400w (abgeschnitten)
        groups = [(str(b), sub[sub["length_bin"] == b]) for b in labels]
        groups += [
            ("<=400w (untruncated)", sub[sub["n_words"] <= 400]),
            (">400w (likely truncated)", sub[sub["n_words"] > 400]),
        ]
        for grp_name, gdf in groups:
            y = gdf["label"].to_numpy()
            n_ai = int((y == 1).sum())
            n_hu = int((y == 0).sum())
            has_both = n_ai > 0 and n_hu > 0
            for model, s_col, p_col in (
                ("TF-IDF + LR", "score_lr", "pred_lr"),
                ("DistilRoBERTa", "score_rob", "pred_rob"),
            ):
                pred = gdf[p_col].to_numpy()
                fn = int(((y == 1) & (pred == 0)).sum())
                fp = int(((y == 0) & (pred == 1)).sum())
                rows.append({
                    "scope": scope,
                    "length_bin": grp_name,
                    "model": model,
                    "n": int(len(gdf)),
                    "n_human": n_hu,
                    "n_ai": n_ai,
                    "roc_auc": float(roc_auc_score(y, gdf[s_col])) if has_both else np.nan,
                    "f1": float(f1_score(y, pred)) if has_both else np.nan,
                    "fn": fn,
                    "fp": fp,
                    "fn_rate": float(fn / n_ai) if n_ai else np.nan,
                    "fp_rate": float(fp / n_hu) if n_hu else np.nan,
                    "error_rate": float((fn + fp) / len(gdf)) if len(gdf) else np.nan,
                })
    return pd.DataFrame(rows)


def build_errors_by_subsource(df: pd.DataFrame) -> pd.DataFrame:
    """Schlüsselt verpasste KI-Essays (FN) in den LOGO-Folds nach Roh-`source` auf."""
    logo_ai = df[df["split"].isin(LOGO_SPLITS) & (df["label"] == 1)]
    rows = []
    for (split, gen, src), grp in logo_ai.groupby(["split", "generator", "source"], sort=True):
        n = len(grp)
        fn_lr = int(grp["err_lr"].sum())
        fn_rob = int(grp["err_rob"].sum())
        rows.append({
            "split": split,
            "generator": gen,
            "source": src,
            "n_ai": int(n),
            "mean_words": float(grp["n_words"].mean()),
            "fn_lr": fn_lr,
            "fn_rate_lr": float(fn_lr / n),
            "mean_score_lr": float(grp["score_lr"].mean()),
            "fn_rob": fn_rob,
            "fn_rate_rob": float(fn_rob / n),
            "mean_score_rob": float(grp["score_rob"].mean()),
        })
    return pd.DataFrame(rows).sort_values(["fn_rob", "fn_lr"], ascending=False).reset_index(drop=True)


def build_errors_by_prompt(df: pd.DataFrame) -> pd.DataFrame:
    """FP- und FN-Raten nach Prompt (Random & gepoolte LOGO-Folds)."""
    rows = []
    for scope, sub in (("random", df[df["split"] == "random"]), ("logo_pooled", df[df["split"].isin(LOGO_SPLITS)])):
        for prompt, grp in sub.groupby("prompt_name", sort=True):
            ai = grp[grp["label"] == 1]
            hu = grp[grp["label"] == 0]
            rows.append({
                "scope": scope,
                "prompt_name": prompt,
                "n_human": int(len(hu)),
                "n_ai": int(len(ai)),
                "fn_lr": int(ai["err_lr"].sum()),
                "fn_rate_lr": float(ai["err_lr"].mean()) if len(ai) else np.nan,
                "fp_lr": int(hu["err_lr"].sum()),
                "fp_rate_lr": float(hu["err_lr"].mean()) if len(hu) else np.nan,
                "fn_rob": int(ai["err_rob"].sum()),
                "fn_rate_rob": float(ai["err_rob"].mean()) if len(ai) else np.nan,
                "fp_rob": int(hu["err_rob"].sum()),
                "fp_rate_rob": float(hu["err_rob"].mean()) if len(hu) else np.nan,
            })
    return pd.DataFrame(rows)


def build_hard_error_examples(df: pd.DataFrame, top_k: int = 15) -> pd.DataFrame:
    """Extrahiert die deutlichsten LOGO-Fehler (FN und FP) beider Modelle."""
    logo = df[df["split"].isin(LOGO_SPLITS)].copy()
    logo["snippet"] = logo["text"].str.replace(r"\s+", " ", regex=True).str.slice(0, 220)

    fn_rob = logo[(logo["label"] == 1) & logo["err_rob"]].sort_values("score_rob").head(top_k).assign(
        category="LOGO_FN_RoBERTa"
    )
    fp_rob = logo[(logo["label"] == 0) & logo["err_rob"]].sort_values("score_rob", ascending=False).head(top_k).assign(
        category="LOGO_FP_RoBERTa"
    )
    fn_both = logo[(logo["label"] == 1) & logo["err_rob"] & logo["err_lr"]].sort_values("score_rob").head(top_k).assign(
        category="LOGO_FN_Both"
    )

    cols = [
        "category", "split", "essay_id", "label", "generator", "source",
        "prompt_name", "n_words", "score_lr", "score_rob", "snippet",
    ]
    return pd.concat([fn_rob[cols], fp_rob[cols], fn_both[cols]], ignore_index=True)


def run_all() -> dict[str, pd.DataFrame]:
    df = load_paired_with_meta()
    outputs = {
        "sharper_metrics": build_sharper_metrics(df),
        "logo_summary": build_logo_summary(df),
        "error_overlap": build_error_overlap(df),
        "errors_by_length": build_errors_by_length(df),
        "errors_by_subsource": build_errors_by_subsource(df),
        "errors_by_prompt": build_errors_by_prompt(df),
        "hard_errors_examples": build_hard_error_examples(df),
    }

    OUT.mkdir(parents=True, exist_ok=True)
    for name, table in outputs.items():
        table.to_csv(OUT / f"{name}.csv", index=False)

    print("=== Week 4: Schärfere Metriken (Random & LOGO Macro) ===")
    sm = outputs["sharper_metrics"]
    show = sm[sm["split"].isin(["random", "logo_macro", "logo_llama2", "logo_mistral"])][
        ["split", "model", "roc_auc", "pr_auc", "f1", "tpr@1%fpr", "tpr@0.1%fpr", "log_loss", "brier", "ece", "total_errors"]
    ]
    print(show.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n=== LOGO-Fehler nach Generator (FN / FP an Val-Schwelle) ===")
    ls = outputs["logo_summary"][
        ["generator", "n_ai", "roc_auc_logo_lr", "roc_auc_logo_rob", "tpr@0.1%fpr_logo_lr", "tpr@0.1%fpr_logo_rob", "fn_logo_lr", "fn_logo_rob", "fp_logo_lr", "fp_logo_rob"]
    ]
    print(ls.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n=== Top Sub-Sources nach LOGO-FN (RoBERTa) ===")
    print(outputs["errors_by_subsource"].head(10).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n=== Truncation-Check (<=400w vs. >400w, LOGO pooled) ===")
    el = outputs["errors_by_length"]
    el_sub = el[(el["scope"] == "logo_pooled") & el["length_bin"].str.contains("truncated")][
        ["length_bin", "model", "n_human", "n_ai", "roc_auc", "fn_rate", "fp_rate"]
    ]
    print(el_sub.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nGespeichert nach: {OUT}")
    return outputs


if __name__ == "__main__":
    run_all()
