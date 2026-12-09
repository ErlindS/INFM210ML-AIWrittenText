#!/usr/bin/env python
# coding: utf-8

# # AI Lab – Week 2: TF-IDF-Baseline, LOGO-Generalisierung & Shortcuts
#
# **Gruppe GlEr** · *Can we detect AI-written text?* · Check-in 04.12.2026
#
# Milestone Week 2 (Kick-off-Folie 15):
# 1. GPU-Umgebung für Week 3+ vorbereiten (`requirements-gpu.txt`, `src/check_gpu.py` für DACHS-Cluster / Colab)
# 2. Baseline: **TF-IDF auf Zeichen-3–5-Grammen + Logistische Regression** (`src/tfidf.py`, `src/logistic_classifier.py`, `src/baseline.py`)
# 3. Auswertung auf dem **Random-Split** und **allen 6 LOGO-Folds** (gepaarter Vergleich auf identischen Testzeilen)
# 4. **Shortcut-Check:** Wie weit kommt man mit Textlänge allein (und Prompt allein)?
#
# Die modulare Trainings-, Validierungs- und Bootstrap-Pipeline liegt in `src/baseline.py` (`evaluate_baseline`, `save_results`) und speichert alle Tabellen in `results/week2/`. Dieses Notebook lädt gespeicherte Ergebnisse (oder berechnet sie mit `RECOMPUTE = True` bzw. für einen eigenen DataFrame neu), fasst alle Metriken zusammen und erzeugt die Abbildungen für `docs/slides/week2/figures/`.

# In[1]:

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

location = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
root = next(
    parent for parent in (location, *location.parents)
    if (parent / "src" / "data_utils.py").is_file()
)
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

from src.baseline import evaluate_baseline, save_results
from src.data_utils import load_splits

RESULTS = root / "results" / "week2"
FIGURES = root / "docs" / "slides" / "week2" / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

# Auf True setzen, um TF-IDF + LR, Bootstrap-KIs und Shortcuts vollständig neu zu berechnen
RECOMPUTE = False

NAMES = {
    "random": "Random (all)",
    "claude": "Claude", "falcon": "Falcon", "gpt": "GPT",
    "llama2": "Llama 2", "mistral": "Mistral", "palm": "PaLM",
    "logo_claude": "LOGO Claude", "logo_falcon": "LOGO Falcon",
    "logo_gpt": "LOGO GPT", "logo_llama2": "LOGO Llama 2",
    "logo_mistral": "LOGO Mistral", "logo_palm": "LOGO PaLM",
    "macro_avg": "Macro avg (6 LOGO)",
}

HKA_BLUE = "#114F8E"
HKA_LIGHT = "#8A93A3"
HKA_GRAY = "#495467"
ACCENT = "#C7201A"

plt.rcParams["font.size"] = 8.5
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

# ## 1. Baseline-Setup & Ausführung (TF-IDF + Logistische Regression)
#
# Die Baseline kombiniert die beiden Module `src/tfidf.py` und `src/logistic_classifier.py`
# und wird über `evaluate_baseline()` in `src/baseline.py` auf dem Random-Split sowie allen `logo_*`-Folds ausgewertet:
#
# - **Features (`src/tfidf.py`):** `TfidfVectorizer(analyzer="char", ngram_range=(3, 5), lowercase=False, min_df=2)`
# - **Klassifikator (`src/logistic_classifier.py`):** `LogisticRegression(C=1.0, l1_ratio=0.0, max_iter=1000)` (L2-Regularisierung)
# - **Kein Leakage:** Das Vokabular, die TF-IDF-Gewichte und die Regressionskoeffizienten werden pro Fold **ausschließlich auf `train`** gefittet.
# - **Schwelle für F1:** Wird auf `val` gewählt (max. F1), nie auf `test`. In jedem LOGO-Fold ist der zurückgehaltene Generator weder in `train` noch in `val` → realistische „blinde“ Schwelle.
# - **Gepaarter Vergleich (per `essay_id`):** Das Random-Modell wird auf den exakten Test-`essay_id`s jedes LOGO-Folds ausgewertet. Der einzige Unterschied zwischen `random(g)` und `logo_<g>` ist, ob Generator *g* im Training gesehen wurde.
# - **Wiederverwendbarkeit auf anderen Datensätzen:** `load_splits()` lädt die vorbereiteten DAIGT-v2-Daten. Für einen anderen Datensatz genügt ein DataFrame mit `essay_id`, `text`, `label` (`0` = Mensch, `1` = KI), `prompt_name`, `random` und mindestens einer `logo_*`-Spalte (Werte: `train`, `val`, `test`, `unused`; LOGO-Testessays müssen Teilmenge des Random-Testsplits sein) – `validate_essays()` prüft diese Bedingungen automatisch.

# In[2]:

REQUIRED_RESULTS = (
    "baseline_results.csv",
    "paired_comparison.csv",
    "shortcut_results.csv",
    "top_ngrams.csv",
)

if RECOMPUTE or not all((RESULTS / name).exists() for name in REQUIRED_RESULTS):
    essays = load_splits()
    tables = evaluate_baseline(essays)
    save_results(tables, RESULTS)
    baseline_df = tables["baseline_results"]
    paired_df = tables["paired_comparison"]
    shortcut_df = tables["shortcut_results"]
    top_ngrams = tables["top_ngrams"]
else:
    baseline_df = pd.read_csv(RESULTS / "baseline_results.csv")
    paired_df = pd.read_csv(RESULTS / "paired_comparison.csv")
    shortcut_df = pd.read_csv(RESULTS / "shortcut_results.csv")
    top_ngrams = pd.read_csv(RESULTS / "top_ngrams.csv")

baseline_df[["split", "roc_auc", "roc_auc_ci_lo", "roc_auc_ci_hi", "f1", "tpr@1%fpr", "threshold", "runtime_s"]].round(4)

# ## 2. Gepaarter Vergleich: Random-Split vs. Leave-One-Generator-Out (LOGO)
#
# Auf dem Random-Split erreicht die TF-IDF-Baseline **ROC-AUC = 0.9992** (95 %-CI `[0.9987, 0.9996]`), **F1 = 0.9905** und **TPR @ 1 % FPR = 0.9931** (~70 s Laufzeit pro Fold auf CPU).
#
# Entscheidend ist der **gepaarte Vergleich pro zurückgehaltenem Generator** (ein negativer Wert bei `delta_*` bedeutet einen Rückgang beim Wechsel zum LOGO-Modell):

# In[3]:

cols = ["generator", "n_test_ai", "auc_random", "auc_logo", "delta_auc",
        "f1_random", "f1_logo", "delta_f1", "tpr1_random", "tpr1_logo", "delta_tpr1"]
paired_df[cols].round(4)

# In[4]:

# Plot 1: Random vs. LOGO pro Generator (ROC-AUC links, F1 rechts)
gens = paired_df[paired_df["generator"] != "macro_avg"].sort_values("auc_logo", ascending=True).reset_index(drop=True)
y = np.arange(len(gens))
labels = [NAMES.get(g, g) for g in gens["generator"]]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 2.85), sharey=True,
                               gridspec_kw={"width_ratios": [1.05, 1.05], "wspace": 0.14})

# --- Links: ROC-AUC (gezoomt, mit 95%-Bootstrap-KI) ---
h = 0.34
b_rand = ax1.barh(y + h/2, gens["auc_random"], height=h, color="#BFD3E6", label="Random split (seen)")
b_logo = ax1.barh(y - h/2, gens["auc_logo"], height=h, color=HKA_BLUE, label="LOGO fold (unseen)")
err_lo = gens["auc_logo"] - gens["auc_logo_ci_lo"]
err_hi = gens["auc_logo_ci_hi"] - gens["auc_logo"]
ax1.errorbar(gens["auc_logo"], y - h/2, xerr=[err_lo, err_hi], fmt="none",
             ecolor="#1E2936", elinewidth=1.0, capsize=2)
for i, row in gens.iterrows():
    # Links vom linken KI-Whisker platzieren -> keine Überlappung mit Error-Bars
    x_txt = row["auc_logo_ci_lo"] - 0.0012
    ax1.text(x_txt, i - h/2, f"{row['auc_logo']:.4f}",
             va="center", ha="right", color="white", fontsize=7.2, fontweight="bold")
ax1.set_yticks(y, labels)
ax1.set_xlim(0.958, 1.003)
ax1.set_xlabel("ROC-AUC (zoomed: 0.96–1.00)")
ax1.set_title("Ranking quality (ROC-AUC)", fontsize=9, fontweight="bold", color=HKA_BLUE, pad=8)
ax1.grid(axis="x", alpha=0.3)
ax1.set_axisbelow(True)

# --- Rechts: F1 (mit Val-Schwelle) ---
ax2.barh(y + h/2, gens["f1_random"], height=h, color="#BFD3E6")
ax2.barh(y - h/2, gens["f1_logo"], height=h, color=HKA_BLUE)
for i, row in gens.iterrows():
    val = row["f1_logo"]
    ax2.text(val + 0.008, i - h/2, f"{val:.3f}", va="center", ha="left",
             color=ACCENT if val < 0.90 else "#1E2936", fontsize=7.5,
             fontweight="bold" if val < 0.90 else "normal")
ax2.set_xlim(0.70, 1.07)
ax2.set_xlabel("F1 score (val threshold)")
ax2.set_title("Classification quality (F1)", fontsize=9, fontweight="bold", color=HKA_BLUE, pad=8)
ax2.grid(axis="x", alpha=0.3)
ax2.set_axisbelow(True)

fig.legend(handles=[b_rand, b_logo], loc="upper center", ncol=2, frameon=False,
           fontsize=8, bbox_to_anchor=(0.52, 1.07))

fig.savefig(FIGURES / "baseline_random_vs_logo.pdf", bbox_inches="tight", transparent=True)
plt.show()

# **Befund (Random vs. LOGO):**
# - Auf 5 von 6 Generatoren bleibt die **ROC-AUC** nahezu unverändert (`0.9964`–`0.9999`, Δ ≤ −0.0016).
# - **Llama 2 ist der klare Ausreißer:** ROC-AUC fällt um **−0.0127** (von `0.9995` auf `0.9868`), vor allem aber brechen **F1** (`0.979` → `0.844`, **−13.5 pp**) und **TPR @ 1 % FPR** (`0.992` → `0.832`, **−16.0 pp**) deutlich ein.
# - Warum fällt F1 auch bei PaLM (`0.973` → `0.919`) und Claude (`0.977` → `0.943`) stärker als die ROC-AUC?
#   1. **Starke Klassenungleichheit** im LOGO-Testset (z. B. PaLM 347 / Falcon 211 KI-Essays vs. 5 212 menschliche → wenige False Positives drücken Precision & F1 stark).
#   2. **Blinde Val-Schwelle:** Die Schwelle wird auf `val` (~37 % KI, ohne *g*) gewählt und kalibriert sich nicht auf den Score-Shift des ungesehenen Generators.

# ## 3. Shortcut-Check: Wie weit kommt Textlänge allein?
#
# Wir vergleichen zwei reine Längen-Klassifikatoren (`n_words` linear per LR und nicht-linear per Gradient-Boosting-Baum) sowie einen reinen Prompt-Klassifikator direkt gegen TF-IDF + LR auf exakt denselben Splits.

# In[5]:

auc_piv = shortcut_df.pivot(index="split", columns="model", values="roc_auc")
auc_piv["tfidf_lr"] = baseline_df.set_index("split")["roc_auc"]
order = ["random", *sorted(s for s in auc_piv.index if s.startswith("logo_"))]
auc_piv = auc_piv.loc[order, ["length_linear", "length_tree", "prompt", "tfidf_lr"]]
auc_piv.round(4)

# In[6]:

# Zusatz: TPR @ 1% FPR der Shortcuts vs. TF-IDF + LR
tpr_piv = shortcut_df.pivot(index="split", columns="model", values="tpr@1%fpr")
tpr_piv["tfidf_lr"] = baseline_df.set_index("split")["tpr@1%fpr"]
tpr_piv = tpr_piv.loc[order, ["length_linear", "length_tree", "prompt", "tfidf_lr"]]
tpr_piv.round(4)

# In[7]:

# Plot 2: Shortcut-AUC (Länge linear, Länge nicht-linear, Prompt) vs. TF-IDF + LR
plot_df = auc_piv.copy()
y = np.arange(len(plot_df))
row_labels = [NAMES.get(s, s) for s in plot_df.index]

fig, ax = plt.subplots(figsize=(6.8, 2.9))
h = 0.19
# Mit invert_yaxis() steht -1.5*h optisch ganz oben in jeder Gruppe -> passt zur Legende
ax.barh(y - 1.5*h, plot_df["tfidf_lr"],      height=h, color=HKA_BLUE,  label="TF-IDF + LR (baseline)")
ax.barh(y - 0.5*h, plot_df["length_tree"],   height=h, color="#5B8DB8", label="Length only (tree, non-linear)")
ax.barh(y + 0.5*h, plot_df["length_linear"], height=h, color="#B8C4D0", label="Length only (linear LR)")
ax.barh(y + 1.5*h, plot_df["prompt"],        height=h, color="#E09F3E", label="Prompt only (One-Hot + LR)")

ax.axvline(0.5, color=ACCENT, linestyle="--", linewidth=1.0, alpha=0.85, label="Random chance (0.50)")
ax.set_yticks(y, row_labels)
ax.invert_yaxis()
ax.set_xlim(0.38, 1.05)
ax.set_xlabel("ROC-AUC on test split")
ax.grid(axis="x", alpha=0.3)
ax.set_axisbelow(True)
ax.legend(frameon=False, ncol=3, loc="lower center", fontsize=7.2,
          bbox_to_anchor=(0.48, 1.02))

fig.savefig(FIGURES / "shortcuts_vs_baseline.pdf", bbox_inches="tight", transparent=True)
plt.show()

# **Befund (Shortcuts):**
# - **Länge allein** erreicht auf dem Random-Split **ROC-AUC = 0.611** (linear) bzw. **0.716** (nicht-linearer Baum, weil KI enger um 250–380 Wörter streut als Menschen).
# - Auf ungesehenen Generatoren **bricht der Längen-Shortcut instabil weg**:
#   - Bei `logo_gpt` kippt der Längen-Baum auf **0.435** (< Zufall!), weil GPT deutlich kürzer schreibt als die Trainings-LLMs.
#   - Bei `logo_palm` kippt die lineare Längenregel auf **0.487** (< Zufall!), weil PaLM im Median *länger* schreibt als Menschen (385 vs. 374 Wörter).
# - Bei **TPR @ 1 % FPR** ist Länge allein praktisch unbrauchbar (`0.000`–`0.039`, nur `0.213` linear bei GPT). Prompt allein erreicht überall `0.000`.
# - **TF-IDF + LR (`0.987`–`1.000`)** übertrifft alle Shortcuts massiv (+0.28 AUC auf Random) und lernt echte Stil-/Oberflächenmerkmale.

# ## 4. Was lernt TF-IDF + LR? (Stärkste Zeichen-n-Gramme)

# In[8]:

pd.concat([
    top_ngrams[top_ngrams["direction"] == "AI (+)"].head(8).reset_index(drop=True)[["ngram", "weight"]].rename(columns={"ngram": "AI (+)", "weight": "w_AI"}),
    top_ngrams[top_ngrams["direction"] == "Human (-)"].head(8).reset_index(drop=True)[["ngram", "weight"]].rename(columns={"ngram": "Human (-)", "weight": "w_Human"}),
], axis=1).round(3)

# Typische KI-Signale sind formelhafte Konstruktionen und Groß-/Kleinschreibungs- bzw. Zeichensetzungsmuster (`t's`, `, I `, `ike,`, `'s`), während menschliche Schüler-Essays auffällig häufig *the* und *because* nutzen.
#
# ## 5. GPU-Umgebung für Week 3 (DeBERTa-v3-small)
#
# - Abhängigkeiten für GPU-Fine-Tuning sind in `requirements-gpu.txt` hinterlegt (`torch`, `transformers`, `datasets`, `accelerate`, `sentencepiece`).
# - `src/check_gpu.py` prüft PyTorch, CUDA, GPU-Modell/VRAM und optional einen Forward-Pass mit `microsoft/deberta-v3-small` (`--check-model`) — identisch nutzbar auf dem **HKA DACHS-Cluster** oder in **Google Colab**.
