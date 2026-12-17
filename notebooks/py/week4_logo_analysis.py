#!/usr/bin/env python
# coding: utf-8

# # AI Lab – Week 4: Leave-One-Generator-Out (LOGO), schärfere Metriken & Fehleranalyse
#
# **Gruppe GlEr** · *Can we detect AI-written text?* · Check-in 18.12.2026
#
# Milestone Week 4 / Check-in 5 (*Second main experiment and analysis: errors, plots*):
# 1. **Vollständiger LOGO-Vergleich (6 ungesehene Generatoren):** DistilRoBERTa vs. TF-IDF + LR auf identischen Testzeilen inkl. Generalisierungs-Gap (`random(g)` vs. `logo_g`, 95%-Bootstrap-KIs).
# 2. **Schärfere Metriken & Kalibrierung** (aus Week-3-Diskussion): `PR-AUC`, `TPR @ 1% / 0.1% FPR`, `Log-Loss`, `Brier Score` und `ECE`.
# 3. **Fehleranalyse:** Fehlerüberlappung, Aufschlüsselung nach LLM-Sub-Source (`llama_70b_v1`, `mistral7binstruct_v2`, `claude`), **512-Token-Truncation-Check** (Längen-Bins) sowie qualitative Inspektion der schwierigsten FP/FN-Essays.
#
# Die Berechnungen liegen in `src/analyze_week4.py` (`results/week4/`). Dieses Notebook lädt die Ergebnisse, erzeugt die vier Abbildungen für `docs/slides/week4/figures/` und fasst die wichtigsten Befunde zusammen.

# In[1]:

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

location = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
root = next(
    parent for parent in (location, *location.parents)
    if (parent / "src" / "analyze_week4.py").is_file()
)
sys.path.insert(0, str(root))
sys.path.insert(0, str(root / "src"))

RESULTS_W2 = root / "results" / "week2"
RESULTS_W3 = root / "results" / "week3"
RESULTS_W4 = root / "results" / "week4"
FIGURES = root / "docs" / "slides" / "week4" / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

if not (RESULTS_W4 / "sharper_metrics.csv").exists():
    from analyze_week4 import run_all
    run_all()

sharper = pd.read_csv(RESULTS_W4 / "sharper_metrics.csv")
logo_sum = pd.read_csv(RESULTS_W4 / "logo_summary.csv")
overlap = pd.read_csv(RESULTS_W4 / "error_overlap.csv")
by_len = pd.read_csv(RESULTS_W4 / "errors_by_length.csv")
by_src = pd.read_csv(RESULTS_W4 / "errors_by_subsource.csv")
hard_err = pd.read_csv(RESULTS_W4 / "hard_errors_examples.csv")
gap = pd.read_csv(RESULTS_W3 / "generalization_gap.csv")

lr_scores = pd.read_csv(RESULTS_W2 / "test_scores.csv.gz")
rob_scores = pd.read_csv(RESULTS_W3 / "distilroberta_test_scores.csv.gz")
paired = lr_scores.merge(rob_scores, on=["split", "essay_id", "label", "generator"], suffixes=("_lr", "_rob"))
LOGO_SPLITS = [s for s in paired["split"].unique() if s.startswith("logo_")]

NAMES = {
    "claude": "Claude",
    "falcon": "Falcon",
    "gpt": "GPT",
    "llama2": "Llama 2",
    "mistral": "Mistral",
    "palm": "PaLM",
    "macro_avg": "Macro avg",
}

HKA_BLUE = "#114F8E"   # DistilRoBERTa
HKA_LIGHT = "#8A93A3"  # TF-IDF + LR
HKA_GRAY = "#495467"
ACCENT = "#C7201A"
GOOD = "#1E7A46"
INK = "#1E2936"

plt.rcParams["font.size"] = 8.5
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False


# ## 1. Vollständiger LOGO-Vergleich & schärfere Metriken
#
# Auf den 6 LOGO-Folds (ungesehene Generatoren) liegt die ROC-AUC beider Modelle sehr nahe an 1,0 (Ceiling-Effekt: 0,9966 vs. 0,9985). Schärfere Metriken — insbesondere **F1 an der blinden Val-Schwelle** und **TPR @ 0,1% FPR** (höchstens 1 falsch beschuldigter Mensch pro 1 000 Essays) — machen die großen Unterschiede sichtbar.

# In[2]:

macro_table = sharper[sharper["split"].isin(["random", "logo_macro"])][
    ["split", "model", "roc_auc", "pr_auc", "f1", "tpr@1%fpr", "tpr@0.1%fpr", "log_loss", "brier", "ece", "total_errors"]
]
macro_table.round(4)


# In[3]:

# Plot 1: LOGO F1 und TPR @ 0.1% FPR über alle 6 Generatoren + Macro avg
order = ["llama2", "palm", "claude", "falcon", "mistral", "gpt", "macro_avg"]
d = logo_sum.set_index("generator").loc[order]
ylabels = [NAMES[g] for g in order]
y = np.arange(len(order))[::-1]
h = 0.36

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.3), sharey=True, gridspec_kw={"wspace": 0.16})

for ax, col_lr, col_rob, title, xlim in [
    (ax1, "f1_logo_lr", "f1_logo_rob", "LOGO F1 (val threshold)", (0.78, 1.035)),
    (ax2, "tpr@0.1%fpr_logo_lr", "tpr@0.1%fpr_logo_rob", "LOGO TPR @ 0.1% FPR", (0.52, 1.07)),
]:
    v_lr = d[col_lr].to_numpy()
    v_rob = d[col_rob].to_numpy()
    ax.barh(y + h / 2, v_lr, height=h, color=HKA_LIGHT, label="TF-IDF + LR")
    ax.barh(y - h / 2, v_rob, height=h, color=HKA_BLUE, label="DistilRoBERTa")
    for yi, vl, vr in zip(y, v_lr, v_rob):
        ax.text(vl + 0.004, yi + h / 2, f"{vl:.3f}", va="center", fontsize=6.8, color=HKA_GRAY)
        ax.text(vr + 0.004, yi - h / 2, f"{vr:.3f}", va="center", fontsize=6.8, fontweight="bold", color=HKA_BLUE)
    ax.axhline(0.5, color="#D8DEE6", linewidth=0.9, linestyle="--")
    ax.set_xlim(*xlim)
    ax.set_title(title, fontsize=9.2, fontweight="bold", color=HKA_BLUE, pad=7)
    ax.grid(axis="x", color="#E5E9F0", linewidth=0.6)
    ax.set_axisbelow(True)

ax1.set_yticks(y, ylabels)
ax1.set_xlabel("Score (higher is better)")
ax2.set_xlabel("True Positive Rate (higher is better)")

handles, labels = ax1.get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.04))
fig.savefig(FIGURES / "logo_comparison.pdf", bbox_inches="tight")
plt.show()


# ## 2. Gepaarter Generalisierungs-Gap (`logo_g − random(g)`)
#
# Für jeden Generator $g$ wird derselbe Test-Satz (5 212 menschliche Essays + alle Test-Essays von Generator $g$) sowohl mit dem **Random-Modell** (Generator $g$ im Training gesehen) als auch mit dem **LOGO-Modell** (Generator $g$ komplett zurückgehalten) bewertet.

# In[4]:

# Plot 2: Generalisierungs-Gap (logo - random) mit 95%-Bootstrap-KI für F1 und TPR @ 1% FPR
gen_order = ["llama2", "palm", "claude", "falcon", "mistral", "gpt"]
g = gap.set_index("generator").loc[gen_order]
y = np.arange(len(gen_order))[::-1]
off = 0.16

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.0), sharey=True, gridspec_kw={"wspace": 0.14})

for ax, m, title in [
    (ax1, "f1", "Generalization gap: Δ F1 (LOGO − Random)"),
    (ax2, "tpr1", "Generalization gap: Δ TPR @ 1% FPR (LOGO − Random)"),
]:
    ax.axvline(0.0, color=INK, linewidth=0.8, linestyle="--", alpha=0.6)
    for model_key, color, dy, label in [
        ("lr", HKA_LIGHT, +off, "TF-IDF + LR"),
        ("rob", HKA_BLUE, -off, "DistilRoBERTa"),
    ]:
        vals = g[f"gap_{m}_{model_key}"].to_numpy() * 100
        lo = vals - g[f"gap_{m}_{model_key}_ci_lo"].to_numpy() * 100
        hi = g[f"gap_{m}_{model_key}_ci_hi"].to_numpy() * 100 - vals
        ax.errorbar(
            vals, y + dy, xerr=[np.clip(lo, 0, None), np.clip(hi, 0, None)],
            fmt="o", color=color, ecolor=color, elinewidth=1.4, capsize=2.8, markersize=5, label=label,
        )
    ax.set_title(title, fontsize=9.0, fontweight="bold", color=HKA_BLUE, pad=7)
    ax.set_xlabel("Percentage points (closer to 0 = better generalization)")
    ax.grid(axis="x", color="#E5E9F0", linewidth=0.6)
    ax.set_axisbelow(True)

ax1.set_yticks(y, [NAMES[k] for k in gen_order])
handles, labels = ax1.get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.05))
fig.savefig(FIGURES / "logo_gap_vs_random.pdf", bbox_inches="tight")
plt.show()


# ## 3. Kalibrierung & Overconfidence-Paradoxon (Log-Loss vs. ECE)
#
# DistilRoBERTa reduziert die Gesamtfehlerzahl über alle 6 LOGO-Folds um **−67%** (442 → 147) und senkt die ECE um fast den Faktor 3 (`0.0361` → `0.0128`). Trotzdem steigt der LOGO-Macro-Log-Loss (`0.0604` → `0.0723`), weil Fehlklassifikationen des Transformers mit extremer Konfidenz (`p ≈ 0.0001` bzw. `p ≈ 0.9999`) passieren.

# In[5]:

# Plot 3: Reliability Diagram (links) + Score-Verteilung verpasster KI-Essays (FN) auf LOGO (rechts)
logo_df = paired[paired["split"].isin(LOGO_SPLITS)].copy()
y_logo = logo_df["label"].to_numpy()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.0), gridspec_kw={"wspace": 0.30})

# Links: Reliability Diagram (10 gleichbreite Bins)
edges = np.linspace(0.0, 1.0, 11)
ax1.plot([0, 1], [0, 1], "--", color=HKA_GRAY, linewidth=0.9)
ax1.text(0.56, 0.50, "ideal", fontsize=6.8, color=HKA_GRAY, rotation=37)
for name, col, color, marker in [
    ("TF-IDF + LR", "score_lr", HKA_LIGHT, "s"),
    ("DistilRoBERTa", "score_rob", HKA_BLUE, "o"),
]:
    p = np.clip(logo_df[col].to_numpy(), 0.0, 1.0)
    xs, ys = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (p >= lo) & (p <= hi if hi == 1.0 else p < hi)
        if mask.sum() >= 10:
            xs.append(p[mask].mean())
            ys.append(y_logo[mask].mean())
    m_row = sharper[(sharper["split"] == "logo_macro") & (sharper["model"] == name)].iloc[0]
    ax1.plot(
        xs, ys, marker=marker, linewidth=1.6, markersize=5, color=color,
        label=f"{name} (ECE={m_row['ece']:.3f}, LL={m_row['log_loss']:.3f})",
    )

ax1.set_xlim(-0.02, 1.02)
ax1.set_ylim(-0.02, 1.12)
ax1.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax1.set_xlabel("Mean predicted AI probability")
ax1.set_ylabel("Empirical AI fraction")
ax1.set_title("LOGO reliability diagram (pooled)", fontsize=9.0, fontweight="bold", color=HKA_BLUE, pad=7)
ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#D8DEE6", fontsize=6.6)
ax1.grid(color="#E5E9F0", linewidth=0.6)

# Rechts: Predicted probability of missed AI essays (FN) in LOGO folds
fn_lr = logo_df[(logo_df["label"] == 1) & (logo_df["score_lr"] < logo_df["threshold_lr"])]["score_lr"].to_numpy()
fn_rob = logo_df[(logo_df["label"] == 1) & (logo_df["score_rob"] < logo_df["threshold_rob"])]["score_rob"].to_numpy()
bins_fn = np.linspace(0.0, 1.0, 21)
ax2.hist(fn_lr, bins=bins_fn, color=HKA_LIGHT, alpha=0.75, label=f"TF-IDF + LR (n={len(fn_lr)} FN)")
ax2.hist(fn_rob, bins=bins_fn, color=HKA_BLUE, alpha=0.80, label=f"DistilRoBERTa (n={len(fn_rob)} FN)")
ax2.set_ylim(0, 60)
ax2.set_xlabel("Predicted AI probability on missed AI essays (FN)")
ax2.set_ylabel("Number of missed AI essays")
ax2.set_title("Confidence on LOGO false negatives", fontsize=9.0, fontweight="bold", color=HKA_BLUE, pad=7)
ax2.legend(loc="upper center", frameon=True, facecolor="white", edgecolor="#D8DEE6", fontsize=7.0)
ax2.grid(axis="y", color="#E5E9F0", linewidth=0.6)
ax2.set_axisbelow(True)

fig.savefig(FIGURES / "calibration_and_confidence.pdf", bbox_inches="tight")
plt.show()


# ## 4. Fehleranatomie: Sub-Sources, Truncation-Check & qualitative Beispiele
#
# Woher kommen die 103 verbleibenden KI-Fehler (FN) von DistilRoBERTa in den LOGO-Folds? Und wirkt die 512-Token-Kürzung (`> 400` Wörter) nachteilig?

# In[6]:

# Plot 4: Sub-Source FN-Raten (links) + Längen-/Truncation-Check (rechts)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.3), gridspec_kw={"width_ratios": [1.25, 1.0], "wspace": 0.36})

# Links: Top-7 Sub-Sources nach FN-Rate / Fehlerzahl
top_src = by_src.head(7).copy()
src_labels = {
    "llama_70b_v1": "llama_70b_v1",
    "llama2_chat": "llama2_chat",
    "mistral7binstruct_v2": "mistral_v2",
    "darragh_claude_v7": "claude_v7",
    "darragh_claude_v6": "claude_v6",
    "falcon_180b_v1": "falcon_180b",
    "chat_gpt_moth": "chat_gpt_moth",
}
y = np.arange(len(top_src))[::-1]
h = 0.36
fn_lr_pct = top_src["fn_rate_lr"].to_numpy() * 100
fn_rob_pct = top_src["fn_rate_rob"].to_numpy() * 100

ax1.barh(y + h / 2, fn_lr_pct, height=h, color=HKA_LIGHT, label="TF-IDF + LR")
ax1.barh(y - h / 2, fn_rob_pct, height=h, color=HKA_BLUE, label="DistilRoBERTa")
for yi, vl, vr, cl, cr in zip(y, fn_lr_pct, fn_rob_pct, top_src["fn_lr"], top_src["fn_rob"]):
    ax1.text(vl + 0.4, yi + h / 2, f"{vl:.1f}% ({cl})", va="center", fontsize=6.6, color=HKA_GRAY)
    ax1.text(vr + 0.4, yi - h / 2, f"{vr:.1f}% ({cr})", va="center", fontsize=6.6, fontweight="bold", color=HKA_BLUE)

ax1.set_yticks(y, [src_labels.get(s, s) for s in top_src["source"]])
ax1.set_xlim(0, 38.0)
ax1.set_xlabel("False Negative Rate in % (count)")
ax1.set_title("LOGO missed AI by sub-source", fontsize=9.0, fontweight="bold", color=HKA_BLUE, pad=7)
ax1.grid(axis="x", color="#E5E9F0", linewidth=0.6)
ax1.set_axisbelow(True)

# Rechts: Längen-Bins (Truncation-Check: >400w ≈ >512 Tokens)
len_bins = ["<250w", "250-399w", "400-549w", "550+w"]
dl = by_len[(by_len["scope"] == "logo_pooled") & (by_len["length_bin"].isin(len_bins))]
x = np.arange(len(len_bins))
w = 0.35
lr_err = dl[dl["model"] == "TF-IDF + LR"].set_index("length_bin").loc[len_bins, "error_rate"].to_numpy() * 100
rob_err = dl[dl["model"] == "DistilRoBERTa"].set_index("length_bin").loc[len_bins, "error_rate"].to_numpy() * 100

ax2.bar(x - w / 2, lr_err, width=w, color=HKA_LIGHT, label="TF-IDF + LR")
ax2.bar(x + w / 2, rob_err, width=w, color=HKA_BLUE, label="DistilRoBERTa")
for xi, vl, vr in zip(x, lr_err, rob_err):
    ax2.text(xi - w / 2, vl + 0.06, f"{vl:.2f}%", ha="center", va="bottom", fontsize=6.6, color=HKA_GRAY)
    ax2.text(xi + w / 2, vr + 0.06, f"{vr:.2f}%", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=HKA_BLUE)
ax2.axvline(1.5, color=ACCENT, linestyle="--", linewidth=0.9, alpha=0.8)
ax2.text(1.56, max(lr_err) * 0.92, "≈ 512-token\ntruncation", fontsize=6.8, color=ACCENT, va="top")
ax2.set_xticks(x, len_bins)
ax2.set_ylim(0, max(lr_err) * 1.22)
ax2.set_ylabel("LOGO error rate (%)")
ax2.set_xlabel("Essay length (words)")
ax2.set_title("Truncation check: errors by length", fontsize=9.0, fontweight="bold", color=HKA_BLUE, pad=7)
ax2.grid(axis="y", color="#E5E9F0", linewidth=0.6)
ax2.set_axisbelow(True)

handles, labels = ax1.get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.04))
fig.savefig(FIGURES / "error_anatomy.pdf", bbox_inches="tight")
plt.show()


# In[7]:

# Fehlerüberlappung (Random & LOGO)
overlap[overlap["subset"] == "all"][
    ["split", "n_lr_wrong", "n_rob_wrong", "both_wrong", "only_lr_wrong", "only_rob_wrong", "error_reduction_pct"]
].round(1)


# In[8]:

# Qualitative Beispiele: schwierigste LOGO-Fehler (FN und FP)
hard_err[hard_err["category"].isin(["LOGO_FN_RoBERTa", "LOGO_FP_RoBERTa"])].groupby("category").head(5)[
    ["category", "split", "source", "n_words", "score_lr", "score_rob", "snippet"]
]


# ## 5. Erweiterung: Multi-Class Modellfamilien-Klassifikation (TF-IDF + LR)
#
# Da die binäre ROC-AUC nahe 1,0 saturiert, prüfen wir zusätzlich, wie gut TF-IDF + Multinomial LR direkt alle **8 Klassen** (`human` + 7 KI-Familien) bzw. nur die **7 KI-Familien untereinander** unterscheiden kann — inklusive Prompt-Shortcut-Kontrolle (`src/multiclass_baseline.py`).

# In[9]:

MC_DIR = RESULTS_W4 / "multiclass"
if not (MC_DIR / "summary.csv").exists():
    from multiclass_baseline import run_all as run_multiclass
    run_multiclass()

mc_sum = pd.read_csv(MC_DIR / "summary.csv")
mc_pc_all = pd.read_csv(MC_DIR / "per_class_all.csv")
mc_pc_ai = pd.read_csv(MC_DIR / "per_class_ai_only.csv")
mc_cm = pd.read_csv(MC_DIR / "confusion_all.csv", index_col=0)

mc_sum[["setting", "model", "n_classes", "test_accuracy", "test_macro_f1", "test_ovr_auc_macro", "test_log_loss"]].round(4)


# In[10]:

# Plot 5: Multi-Class Konfusionsmatrix (zeilennormiert, links) + Per-Class F1 (rechts)
MC_NAMES = {
    "human": "Human",
    "claude": "Claude",
    "palm": "PaLM",
    "gpt": "GPT",
    "mistral": "Mistral",
    "llama2": "Llama 2",
    "falcon": "Falcon",
    "cohere": "Cohere",
}
cls_order = ["human", "claude", "palm", "gpt", "mistral", "llama2", "falcon", "cohere"]
cm_ord = mc_cm.loc[cls_order, cls_order]
cm_pct = cm_ord.div(cm_ord.sum(axis=1), axis=0) * 100.0

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.6), gridspec_kw={"width_ratios": [1.35, 1.0], "wspace": 0.34})

# Links: zeilennormierte Konfusionsmatrix (8x8)
im = ax1.imshow(cm_pct.to_numpy(), cmap="Blues", vmin=0, vmax=100, aspect="auto")
labels_8 = [MC_NAMES[c] for c in cls_order]
ax1.set_xticks(np.arange(len(cls_order)), labels_8, rotation=35, ha="right", fontsize=7.3)
ax1.set_yticks(np.arange(len(cls_order)), labels_8, fontsize=7.5)
ax1.set_xlabel("Predicted family")
ax1.set_ylabel("True family")
ax1.set_title("Confusion matrix (row-normalized %, 8 classes)", fontsize=8.9, fontweight="bold", color=HKA_BLUE, pad=7)
for spine in ax1.spines.values():
    spine.set_visible(True)
    spine.set_color("#D8DEE6")

for i in range(len(cls_order)):
    for j in range(len(cls_order)):
        pct = cm_pct.iat[i, j]
        cnt = int(cm_ord.iat[i, j])
        if cnt == 0:
            continue
        txt_color = "white" if pct >= 55 else INK
        txt = f"{pct:.0f}%" if i == j else f"{cnt}"
        weight = "bold" if i == j else "normal"
        ax1.text(j, i, txt, ha="center", va="center", fontsize=6.6, fontweight=weight, color=txt_color)

# Rechts: Per-Class F1 (All-8 vs. AI-only-7)
pc_all = mc_pc_all.set_index("generator").loc[cls_order]
pc_ai = mc_pc_ai.set_index("generator")
y = np.arange(len(cls_order))[::-1]
h = 0.36

v_all = pc_all["f1"].to_numpy()
ax2.barh(y + h / 2, v_all, height=h, color=HKA_BLUE, label="All 8 classes (Macro-F1 0.873)")
for idx_c, (yi, c) in enumerate(zip(y, cls_order)):
    ax2.text(v_all[idx_c] + 0.012, yi + h / 2, f"{v_all[idx_c]:.2f}", va="center", fontsize=6.6, fontweight="bold", color=HKA_BLUE)
    if c in pc_ai.index:
        va = float(pc_ai.loc[c, "f1"])
        ax2.barh(yi - h / 2, va, height=h, color=HKA_LIGHT, label="AI-only 7 classes (Macro-F1 0.884)" if c == "claude" else None)
        ax2.text(va + 0.012, yi - h / 2, f"{va:.2f}", va="center", fontsize=6.5, color=HKA_GRAY)

ax2.axvline(0.1368, color=ACCENT, linestyle="--", linewidth=0.9, alpha=0.85)
ax2.text(0.165, 6.62, "Prompt shortcut (0.14)", fontsize=6.4, color=ACCENT, va="center")
ax2.set_yticks(y, labels_8, fontsize=7.5)
ax2.set_xlim(0, 1.13)
ax2.set_xlabel("Test F1 score")
ax2.set_title("Per-family F1 (TF-IDF + LR)", fontsize=8.9, fontweight="bold", color=HKA_BLUE, pad=7)
ax2.grid(axis="x", color="#E5E9F0", linewidth=0.6)
ax2.set_axisbelow(True)

handles, labels = ax2.get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.55, 1.05), fontsize=7.4)
fig.savefig(FIGURES / "multiclass_tfidf.pdf", bbox_inches="tight")
plt.show()

