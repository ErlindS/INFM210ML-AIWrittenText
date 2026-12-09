#!/usr/bin/env python
# coding: utf-8

# # AI Lab – Week 3: DistilRoBERTa-Fine-Tuning vs. TF-IDF-Baseline (Random-Split)
#
# **Gruppe GlEr** · *Can we detect AI-written text?* · Check-in 11.12.2026
#
# Milestone Week 3 (Kick-off-Folie 16):
# 1. **Fine-Tuning von DistilRoBERTa** (`distilbert/distilroberta-base`, max. 512 Tokens) – `src/transformer.py`, DACHS-Cluster (NVIDIA L40S)
# 2. **Vergleich mit der Baseline auf dem Random-Split:** gefinetuntes DistilRoBERTa vs. TF-IDF + LR (Week 2, kein Fine-Tuning) auf identischen Testzeilen, gepaarter Bootstrap (`src/compare_week3.py`)
# 3. **Trainingskurven und Laufzeit**
#
# Die LOGO-Läufe des Transformers liegen bereits in `results/week3/` (inkl. `generalization_gap.csv`), werden aber erst in **Week 4** ausgewertet. Dieses Notebook lädt nur CSVs aus `results/week3/` und `results/week2/` und speichert die Abbildungen unter `docs/slides/week3/figures/`.

# In[1]:

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

location = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
root = next(
    parent for parent in (location, *location.parents)
    if (parent / "src" / "data_utils.py").is_file()
)
sys.path.insert(0, str(root))
sys.path.insert(0, str(root / "src"))

RESULTS = root / "results" / "week3"
RESULTS_W2 = root / "results" / "week2"
FIGURES = root / "docs" / "slides" / "week3" / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

# Vergleich bei Bedarf neu berechnen (braucht results/week2 + results/week3/distilroberta_*)
if not (RESULTS / "model_comparison.csv").exists():
    from compare_week3 import run_all
    run_all()

SPLIT = "random"
rob_run = pd.read_csv(RESULTS / "distilroberta_results.csv").query("split == @SPLIT").iloc[0]
lr_run = pd.read_csv(RESULTS_W2 / "baseline_results.csv").query("split == @SPLIT").iloc[0]
comp = pd.read_csv(RESULTS / "model_comparison.csv").query("split == @SPLIT").iloc[0]
log = pd.read_csv(RESULTS / "runs" / SPLIT / "train_log.csv")
scores = {
    "TF-IDF + LR": pd.read_csv(RESULTS_W2 / "test_scores.csv.gz").query("split == @SPLIT"),
    "DistilRoBERTa": pd.read_csv(RESULTS / "distilroberta_test_scores.csv.gz").query("split == @SPLIT"),
}

HKA_BLUE = "#114F8E"   # DistilRoBERTa
HKA_LIGHT = "#8A93A3"  # TF-IDF + LR
HKA_GRAY = "#495467"
INK = "#1E2936"
COLORS = {"TF-IDF + LR": HKA_LIGHT, "DistilRoBERTa": HKA_BLUE}

plt.rcParams["font.size"] = 8.5
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False


# ## 1. Fine-Tuning-Setup
#
# | | TF-IDF + LR (Week 2) | DistilRoBERTa (Week 3) |
# |---|---|---|
# | Eingabe | Zeichen-3–5-Gramme, ganzer Text | Subword-Tokens, Head-Truncation auf 512 Tokens |
# | Training | LR (`C=1.0`, L2), kein Fine-Tuning | Fine-Tuning des vortrainierten Encoders (82 M Parameter) + Klassifikationskopf |
# | Hyperparameter | – | AdamW, lr 2e-5, Batch 16, 2 Epochen, 10 % Warmup, Weight Decay 0.01, fp16, Seed 42 |
# | Modellauswahl | – | bester Checkpoint nach Val-AUC (pro Epoche) |
# | Schwelle für F1 | max. F1 auf `val` | max. F1 auf `val` |
# | Hardware | CPU (Laptop) | NVIDIA L40S (DACHS) |
#
# **Warum DistilRoBERTa statt DeBERTa-v3-small:** etwa doppelt so schnell, stabil mit fp16 und für den Zeitplan ausreichend (Kick-off erlaubt beide).
#
# **Kein Subsampling nötig:** der volle Random-Split (30 481 Train-Essays) läuft in unter 3 Minuten.

# In[2]:

runtime = pd.DataFrame({
    "Modell": ["TF-IDF + LR", "DistilRoBERTa"],
    "Hardware": ["CPU", rob_run["device"].removeprefix("cuda:")],
    "n_train": [int(rob_run["n_train"])] * 2,
    "Laufzeit_s": [lr_run["runtime_s"], rob_run["runtime_s"]],
    "Epochen": ["–", int(rob_run["epochs"])],
    "beste_Epoche": ["–", int(rob_run["best_epoch"])],
})
runtime


# Laufzeit = Training + Vorhersage auf Val/Test (RoBERTa inkl. Tokenisierung, ohne Modell-Download). Die Zahlen sind wegen unterschiedlicher Hardware nur grob vergleichbar: Der Transformer braucht trotz GPU etwa 2,5× so lange wie die Baseline auf der CPU.
#
# **Truncation:** Auf dem Random-Test sind 38 % der menschlichen, aber nur 10 % der KI-Essays länger als 512 Tokens. Das Modell sieht bei langen menschlichen Essays also nur den Anfang – ob „Text füllt 512 Tokens“ als Längen-Shortcut wirkt, prüfen wir in Week 4.

# ## 2. Ergebnis auf dem Random-Split (gepaart)
#
# Beide Modelle werden auf **denselben 8 709 Testzeilen** (5 212 Mensch, 3 497 KI) ausgewertet. Δ = RoBERTa − LR; das 95 %-KI stammt aus einem gepaarten, nach Label stratifizierten Bootstrap (1 000 Wiederholungen, identische Indizes für beide Modelle). F1 nutzt die eigene Val-Schwelle jedes Modells.

# In[3]:

table = pd.DataFrame([
    {"Metrik": name,
     "TF-IDF + LR": comp[f"{m}_lr"], "DistilRoBERTa": comp[f"{m}_rob"],
     "Δ": comp[f"delta_{m}"], "Δ 95%-KI": f"[{comp[f'delta_{m}_ci_lo']:+.4f}, {comp[f'delta_{m}_ci_hi']:+.4f}]",
     "signifikant": comp[f"sig_{m}"]}
    for m, name in [("auc", "ROC-AUC"), ("f1", "F1 (Val-Schwelle)"), ("tpr1", "TPR @ 1 % FPR")]
])
table.round(4)


# In[4]:

# Konfusionsmatrix an der Val-Schwelle + welche Generatoren übersehen werden
rows, missed = [], {}
for name, d in scores.items():
    pred = d["score"] >= d["threshold"].iloc[0]
    ai = d["label"] == 1
    rows.append({"Modell": name, "Schwelle": d["threshold"].iloc[0],
                 "TP": int((pred & ai).sum()), "FN (KI übersehen)": int((~pred & ai).sum()),
                 "FP (Mensch als KI)": int((pred & ~ai).sum()), "TN": int((~pred & ~ai).sum()),
                 "Fehler gesamt": int((pred != ai).sum())})
    missed[name] = d.loc[~pred & ai, "generator"].value_counts()
confusion = pd.DataFrame(rows)
display(confusion) if "display" in globals() else print(confusion)
pd.DataFrame(missed).fillna(0).astype(int).rename_axis("FN nach Generator")


# In[5]:

# Plot 1: Fehlerraten (links) und Fehleranzahl (rechts), beide Modelle
err = pd.DataFrame({
    name: [1 - comp[f"auc_{k}"], 1 - comp[f"f1_{k}"], 1 - comp[f"tpr1_{k}"]]
    for name, k in [("TF-IDF + LR", "lr"), ("DistilRoBERTa", "rob")]
}, index=["1 − ROC-AUC", "1 − F1", "FNR @ 1 % FPR"])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 2.5), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.45})
y = np.arange(len(err))[::-1]
h = 0.36
for j, name in enumerate(COLORS):
    vals = err[name].to_numpy()
    ax1.barh(y + (h / 2 if j == 0 else -h / 2), vals, height=h, color=COLORS[name], label=name)
    for yi, v in zip(y, vals):
        ax1.text(v + 0.00015, yi + (h / 2 if j == 0 else -h / 2), f"{v:.4f}", va="center", fontsize=7.2, color=INK)
ax1.set_yticks(y, err.index)
ax1.set_xlim(0, err.to_numpy().max() * 1.3)
ax1.set_xlabel("Error rate (lower is better)")
ax1.set_title("Error rates on the random test split", fontsize=9, fontweight="bold", color=HKA_BLUE, pad=6)

cats = ["FN (KI übersehen)", "FP (Mensch als KI)"]
labels = ["Missed AI essays (FN)", "Humans flagged as AI (FP)"]
y2 = np.arange(len(cats))[::-1]
for j, (_, r) in enumerate(confusion.iterrows()):
    vals = r[cats].to_numpy(dtype=float)
    ax2.barh(y2 + (h / 2 if j == 0 else -h / 2), vals, height=h, color=COLORS[r["Modell"]])
    for yi, v in zip(y2, vals):
        ax2.text(v + 0.8, yi + (h / 2 if j == 0 else -h / 2), f"{int(v)}", va="center", fontsize=7.2, color=INK)
ax2.set_yticks(y2, labels)
ax2.set_xlim(0, confusion[cats].to_numpy().max() * 1.2)
ax2.set_xlabel("Count (of 3 497 AI / 5 212 human)")
ax2.set_title("Errors at val threshold", fontsize=9, fontweight="bold", color=HKA_BLUE, pad=6)
for ax in (ax1, ax2):
    ax.grid(axis="x", alpha=0.3)
    ax.set_axisbelow(True)
fig.legend(*ax1.get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False, fontsize=8,
           bbox_to_anchor=(0.5, 1.08))
fig.savefig(FIGURES / "random_errors.pdf", bbox_inches="tight", transparent=True)
plt.show()


# ## 3. Trainingskurven (Random-Split)
#
# Train-Loss alle 50 Schritte (gleitendes Mittel über 5 Logs), Val-Loss und Val-AUC nach jeder Epoche.

# In[6]:

# Plot 2: Trainingskurven
tr = log.dropna(subset=["train_loss"])
ev = log.dropna(subset=["val_auc"])
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 2.5), gridspec_kw={"wspace": 0.3})
ax1.plot(tr["epoch"], tr["train_loss"], color=HKA_LIGHT, linewidth=0.8, label="Train loss (raw)")
ax1.plot(tr["epoch"], tr["train_loss"].rolling(5, min_periods=1).mean(), color=HKA_BLUE, linewidth=1.8,
         label="Train loss (rolling mean)")
ax1.plot(ev["epoch"], ev["val_loss"], color=INK, linestyle="none", marker="o", markersize=5, label="Val loss")
ax1.set_yscale("log")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Cross-entropy loss (log)")
ax1.set_title("Loss", fontsize=9, fontweight="bold", color=HKA_BLUE, pad=6)
ax1.legend(frameon=False, fontsize=7.5, loc="lower left")

ax2.plot(ev["epoch"], ev["val_auc"], color=HKA_BLUE, linewidth=1.8, marker="o", markersize=5)
for _, r in ev.iterrows():
    ax2.text(r["epoch"] - 0.07, r["val_auc"], f"{r['val_auc']:.4f}", ha="right", va="center", fontsize=7.5, color=INK)
ax2.set_xticks([1, 2])
ax2.set_xlim(0.5, 2.3)
ax2.set_ylim(ev["val_auc"].min() - 0.0002, 1.0001)
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Validation ROC-AUC")
ax2.set_title("Validation AUC (best checkpoint: epoch %d)" % int(rob_run["best_epoch"]),
              fontsize=9, fontweight="bold", color=HKA_BLUE, pad=6)
for ax in (ax1, ax2):
    ax.grid(alpha=0.3)
    ax.set_axisbelow(True)
fig.savefig(FIGURES / "training_curves_random.pdf", bbox_inches="tight", transparent=True)
plt.show()
ev[["epoch", "val_loss", "val_auc"]]


# ## 4. Befunde
#
# **Transformer vs. Baseline (Random-Split, identische Testzeilen):**
# - Das gefinetunte DistilRoBERTa ist in **allen drei Metriken signifikant besser** als TF-IDF + LR: ROC-AUC `0.9992` → `0.9998` (Δ `+0.0006` [`+0.0002`, `+0.0011`]), F1 `0.9905` → `0.9966` (Δ `+0.0060` [`+0.0040`, `+0.0083`]), TPR @ 1 % FPR `0.9931` → `0.9980` (Δ `+0.0049` [`+0.0026`, `+0.0083`]).
# - Absolut klein, weil beide Modelle nahe der Decke liegen – relativ aber deutlich: **Fehler an der Val-Schwelle sinken von 66 auf 24** (übersehene KI-Essays 47 → 17, fälschlich markierte Menschen 19 → 7), also um ~64 %.
# - Die übrigen Fehler sind ungleich verteilt: 13 der 17 übersehenen KI-Essays stammen von **Mistral** (LR: 18 Mistral, 15 Llama 2). Llama-2-Essays erkennt der Transformer fast vollständig (1 FN statt 15).
#
# **Training und Laufzeit:**
# - Der Train-Loss fällt innerhalb der ersten ~0,2 Epochen von `0.69` auf ~`0.05` und liegt am Ende bei ~`1e-2`. Der beste Checkpoint ist Epoche 2 (Val-AUC `0.9994` → `0.9999`).
# - Auffällig: Der **Val-Loss nach Epoche 1 ist mit `0.35` hoch**, obwohl die Val-AUC schon `0.9994` beträgt – das Ranking stimmt bereits, die Wahrscheinlichkeiten sind aber noch schlecht kalibriert (Cross-Entropy bestraft selbstsichere Fehlklassifikationen stark). Nach Epoche 2 sinkt der Val-Loss auf `0.03`.
# - Laufzeit: **~3 min auf einer L40S** (Training + Vorhersage) vs. ~70 s für TF-IDF + LR auf der CPU. Subsampling ist nicht nötig.
#
# **Einschränkungen / Week 4:**
# - Ein Seed – Seed-Varianz ist noch offen.
# - Sehr selbstsichere Scores: Die F1-Schwelle liegt bei `0.9998` (15 % der KI-Essays mit Score ≈ 1, kein menschlicher).
# - Truncation-Asymmetrie (38 % der menschlichen vs. 10 % der KI-Test-Essays > 512 Tokens) → Längen-Shortcut prüfen.
# - Die LOGO-Läufe des Transformers sind bereits fertig (`results/week3/runs/logo_*`, `generalization_gap.csv`) und werden in Week 4 ausgewertet.
