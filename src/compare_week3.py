"""Week 3: Vergleich DistilRoBERTa vs. TF-IDF + LR auf identischen Testzeilen.

Ausführung (aus Repo-Root oder src/):
    python src/compare_week3.py

Eingaben:
    results/week2/test_scores.csv.gz            – TF-IDF + LR (split, essay_id, label, generator, score, threshold)
    results/week3/distilroberta_test_scores.csv.gz – DistilRoBERTa (gleiches Schema)

Ausgaben in results/week3/:
    model_comparison.csv    – pro Split: LR vs. RoBERTa für AUC, F1, TPR@1%FPR
                              + Δ (RoBERTa − LR) mit gepaartem 95%-Bootstrap-KI
    generalization_gap.csv  – pro Generator g: random(g) vs. logo_g für beide Modelle,
                              Gap = logo_g − random(g) und ΔGap = Gap_RoBERTa − Gap_LR mit 95%-KI

Bootstrap: 1000 Wiederholungen, stratifiziert nach Label, identische Indizes für alle
Score-Vektoren einer Zeile (gepaart). F1 nutzt die fixe Val-Schwelle des jeweiligen Modells.
Ein Δ gilt als signifikant, wenn sein 95%-KI die 0 nicht enthält.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import auc as area_under, roc_curve

from data_utils import SEED
from metrics import evaluate

ROOT = Path(__file__).resolve().parent.parent
LR_SCORES = ROOT / "results" / "week2" / "test_scores.csv.gz"
ROB_SCORES = ROOT / "results" / "week3" / "distilroberta_test_scores.csv.gz"
OUT = ROOT / "results" / "week3"

N_BOOT = 1000
ALPHA = 0.05
METRICS = ("auc", "f1", "tpr1")  # tpr1 = TPR @ 1 % FPR
SPLITS = ["random", "logo_claude", "logo_falcon", "logo_gpt", "logo_llama2", "logo_mistral", "logo_palm"]


# ----------------------------------------------------------------------
# Metriken (schnell, identisch zu src/metrics.py)
# ----------------------------------------------------------------------
def fast_metrics(y: np.ndarray, s: np.ndarray, thr: float) -> np.ndarray:
    """[ROC-AUC, F1 @ thr, TPR @ 1 % FPR] – eine roc_curve für AUC und TPR."""
    fpr, tpr, _ = roc_curve(y, s)
    pred = s >= thr
    tp = np.sum(pred & (y == 1))
    f1 = 2 * tp / (pred.sum() + y.sum()) if (pred.sum() + y.sum()) else 0.0
    return np.array([area_under(fpr, tpr), f1, tpr[fpr <= 0.01].max()])


def boot_indices(y: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED):
    """Stratifizierte Bootstrap-Indizes (wie metrics.bootstrap_auc_ci)."""
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    for _ in range(n_boot):
        yield np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]


def ci(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.quantile(samples, ALPHA / 2, axis=0), np.quantile(samples, 1 - ALPHA / 2, axis=0)


# ----------------------------------------------------------------------
# Daten
# ----------------------------------------------------------------------
def load_paired() -> pd.DataFrame:
    """Join beider Score-Dateien über (split, essay_id); prüft identische Testzeilen + Labels."""
    lr = pd.read_csv(LR_SCORES)
    rob = pd.read_csv(ROB_SCORES)
    df = lr.merge(rob, on=["split", "essay_id"], suffixes=("_lr", "_rob"), validate="one_to_one")
    assert len(df) == len(lr) == len(rob), "Testzeilen von LR und RoBERTa unterscheiden sich"
    assert (df["label_lr"] == df["label_rob"]).all() and (df["generator_lr"] == df["generator_rob"]).all()
    return df.rename(columns={"label_lr": "label", "generator_lr": "generator"}).drop(
        columns=["label_rob", "generator_rob"])


# ----------------------------------------------------------------------
# 1. Modellvergleich pro Split
# ----------------------------------------------------------------------
def model_comparison(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for split in SPLITS:
        d = df[df["split"] == split]
        y = d["label"].to_numpy()
        s_lr, s_rob = d["score_lr"].to_numpy(), d["score_rob"].to_numpy()
        t_lr, t_rob = d["threshold_lr"].iloc[0], d["threshold_rob"].iloc[0]

        point_lr, point_rob = fast_metrics(y, s_lr, t_lr), fast_metrics(y, s_rob, t_rob)
        # Konsistenz-Check gegen src/metrics.py
        ref = evaluate(y, s_rob, t_rob)
        assert np.allclose(point_rob, [ref["roc_auc"], ref["f1"], ref["tpr@1%fpr"]])

        deltas = np.array([fast_metrics(y[i], s_rob[i], t_rob) - fast_metrics(y[i], s_lr[i], t_lr)
                           for i in boot_indices(y)])
        lo, hi = ci(deltas)

        row = {"split": split, "n": len(y), "n_ai": int(y.sum())}
        for k, m in enumerate(METRICS):
            delta = point_rob[k] - point_lr[k]
            row |= {f"{m}_lr": point_lr[k], f"{m}_rob": point_rob[k], f"delta_{m}": delta,
                    f"delta_{m}_ci_lo": lo[k], f"delta_{m}_ci_hi": hi[k],
                    f"sig_{m}": bool(lo[k] > 0 or hi[k] < 0)}
        row |= {"thr_lr": t_lr, "thr_rob": t_rob}
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# 2. Generalisierungs-Gap: random(g) vs. logo_g, beide Modelle
# ----------------------------------------------------------------------
def generalization_gap(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for split in SPLITS[1:]:
        g = split.removeprefix("logo_")
        logo = df[df["split"] == split].set_index("essay_id")
        rand = df[(df["split"] == "random") & df["generator"].isin(["human", g])].set_index("essay_id")
        assert set(logo.index) == set(rand.index), f"Testzeilen random({g}) ≠ {split}"
        rand = rand.loc[logo.index]
        y = logo["label"].to_numpy()

        vecs = {  # (Scores, Schwelle) – Random-Modell nutzt die Random-Schwelle
            "random_lr": (rand["score_lr"].to_numpy(), rand["threshold_lr"].iloc[0]),
            "logo_lr": (logo["score_lr"].to_numpy(), logo["threshold_lr"].iloc[0]),
            "random_rob": (rand["score_rob"].to_numpy(), rand["threshold_rob"].iloc[0]),
            "logo_rob": (logo["score_rob"].to_numpy(), logo["threshold_rob"].iloc[0]),
        }

        def all_metrics(idx):
            m = {k: fast_metrics(y[idx], s[idx], t) for k, (s, t) in vecs.items()}
            gap_lr = m["logo_lr"] - m["random_lr"]
            gap_rob = m["logo_rob"] - m["random_rob"]
            return m, gap_lr, gap_rob, gap_rob - gap_lr

        point, gap_lr, gap_rob, dgap = all_metrics(np.arange(len(y)))
        boots = [all_metrics(i)[1:] for i in boot_indices(y)]
        (glr_lo, glr_hi), (grob_lo, grob_hi), (dg_lo, dg_hi) = (
            ci(np.array([b[j] for b in boots])) for j in range(3))

        row = {"generator": g, "n_test_human": int((y == 0).sum()), "n_test_ai": int(y.sum())}
        for k, m in enumerate(METRICS):
            row |= {
                f"{m}_random_lr": point["random_lr"][k], f"{m}_logo_lr": point["logo_lr"][k],
                f"gap_{m}_lr": gap_lr[k], f"gap_{m}_lr_ci_lo": glr_lo[k], f"gap_{m}_lr_ci_hi": glr_hi[k],
                f"{m}_random_rob": point["random_rob"][k], f"{m}_logo_rob": point["logo_rob"][k],
                f"gap_{m}_rob": gap_rob[k], f"gap_{m}_rob_ci_lo": grob_lo[k], f"gap_{m}_rob_ci_hi": grob_hi[k],
                f"dgap_{m}": dgap[k], f"dgap_{m}_ci_lo": dg_lo[k], f"dgap_{m}_ci_hi": dg_hi[k],
                f"sig_dgap_{m}": bool(dg_lo[k] > 0 or dg_hi[k] < 0),
            }
        rows.append(row)
    return pd.DataFrame(rows)


def run_all() -> dict[str, pd.DataFrame]:
    df = load_paired()
    comp = model_comparison(df)
    gap = generalization_gap(df)
    OUT.mkdir(parents=True, exist_ok=True)
    comp.to_csv(OUT / "model_comparison.csv", index=False)
    gap.to_csv(OUT / "generalization_gap.csv", index=False)

    pd.set_option("display.width", 200)
    print("Modellvergleich (Δ = RoBERTa − LR, * = 95%-KI ohne 0):")
    for _, r in comp.iterrows():
        print(f"  {r['split']:<13}" + "  ".join(
            f"Δ{m}={r[f'delta_{m}']:+.4f} [{r[f'delta_{m}_ci_lo']:+.4f}, {r[f'delta_{m}_ci_hi']:+.4f}]"
            f"{'*' if r[f'sig_{m}'] else ' '}" for m in METRICS))
    print("\nGeneralisierungs-Gap (logo − random; ΔGap = Gap_RoBERTa − Gap_LR):")
    for _, r in gap.iterrows():
        print(f"  {r['generator']:<8}" + "  ".join(
            f"{m}: LR {r[f'gap_{m}_lr']:+.4f} | RoB {r[f'gap_{m}_rob']:+.4f} | "
            f"ΔGap {r[f'dgap_{m}']:+.4f}{'*' if r[f'sig_dgap_{m}'] else ' '}" for m in METRICS))
    print(f"\n-> {OUT / 'model_comparison.csv'}, {OUT / 'generalization_gap.csv'}")
    return {"model_comparison": comp, "generalization_gap": gap}


if __name__ == "__main__":
    run_all()
