#!/usr/bin/env python
# coding: utf-8

# # AI Lab – Week 4: LOGO-Auswertung, Fehlerbeispiele & Multi-Class-Klassifikation
#
# **Gruppe GlEr** · *Can we detect AI-written text?* · Check-in 18.12.2026
#
# Dieses Notebook fasst die Ergebnisse für die Week-4-Folien zusammen:
# 1. **LOGO-Macro-Ergebnisse (6 ungesehene Generatoren):** DistilRoBERTa vs. TF-IDF + LR auf identischen Testzeilen (`src/analyze_week4.py`)
# 2. **Qualitative LOGO-Fehler:** Konkrete FN- und FP-Beispiele aus `results/week4/hard_errors_examples.csv`
# 3. **Multi-Class Modellfamilien-Klassifikation (TF-IDF + Multinomial LR):** 8 Klassen (`human` + 7 KI-Familien) & 7 KI-Klassen, Prompt-Shortcut-Vergleich, Per-Family-Metriken (`OvR ROC-AUC`, `PR-AUC`, `F1`) sowie Konfusionsmatrix (`docs/slides/week4/figures/multiclass_tfidf.pdf`).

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

RESULTS_W4 = root / "results" / "week4"
MC_DIR = RESULTS_W4 / "multiclass"
FIGURES = root / "docs" / "slides" / "week4" / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

if not (RESULTS_W4 / "sharper_metrics.csv").exists():
    from analyze_week4 import run_all as run_week4
    run_week4()

if not (MC_DIR / "summary.csv").exists():
    from multiclass_baseline import run_all as run_multiclass
    run_multiclass()

sharper = pd.read_csv(RESULTS_W4 / "sharper_metrics.csv")
hard_err = pd.read_csv(RESULTS_W4 / "hard_errors_examples.csv")
mc_sum = pd.read_csv(MC_DIR / "summary.csv")
mc_pc_all = pd.read_csv(MC_DIR / "per_class_all.csv")
mc_pc_ai = pd.read_csv(MC_DIR / "per_class_ai_only.csv")
mc_cm = pd.read_csv(MC_DIR / "confusion_all.csv", index_col=0)


# ## 1. LOGO-Fine-Tuning (DistilRoBERTa) & Macro-Ergebnisse
#
# Schlichte Kern-Implementierung für das Fine-Tuning von DistilRoBERTa über alle 6 LOGO-Folds (läuft mit `RUN_FINETUNING = True` auf einer GPU; standardmäßig `False`, da die DACHS-Ergebnisse bereits in `results/week3/` bzw. `results/week4/` vorliegen).

# In[2]:

RUN_FINETUNING = False  # Auf True setzen, um DistilRoBERTa auf einer GPU neu über alle 6 LOGO-Folds zu trainieren

if RUN_FINETUNING:
    from datasets import Dataset
    from sklearn.metrics import f1_score, roc_auc_score
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments

    MODEL = "distilbert/distilroberta-base"
    df_splits = pd.read_csv(root / "src" / "data" / "splits.csv")
    tok = AutoTokenizer.from_pretrained(MODEL)

    def to_ds(sub):
        ds = Dataset.from_pandas(sub[["text", "label"]], preserve_index=False)
        return ds.map(lambda b: tok(b["text"], truncation=True, max_length=512), batched=True)

    for col in [c for c in df_splits.columns if c.startswith("logo_")]:
        tr_ds = to_ds(df_splits[df_splits[col] == "train"])
        te_df = df_splits[df_splits[col] == "test"]
        te_ds = to_ds(te_df)

        model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=2)
        args = TrainingArguments(
            output_dir=str(root / "checkpoints" / col),
            num_train_epochs=2,
            per_device_train_batch_size=16,
            learning_rate=2e-5,
            fp16=True,
            save_strategy="no",
            report_to="none",
        )
        trainer = Trainer(model=model, args=args, train_dataset=tr_ds, processing_class=tok)
        trainer.train()

        logits = trainer.predict(te_ds).predictions
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = exp[:, 1] / exp.sum(axis=1)
        print(col, "AUC:", round(roc_auc_score(te_df["label"], probs), 4),
              "F1:", round(f1_score(te_df["label"], probs >= 0.5), 4))


# Ungewichteter Mittelwert über alle 6 LOGO-Folds (`claude`, `falcon`, `gpt`, `llama2`, `mistral`, `palm`); `total_errors`, `fn` und `fp` sind über die 6 LOGO-Testsets summiert.

# In[3]:

logo_macro = sharper[sharper["split"] == "logo_macro"][
    ["model", "roc_auc", "pr_auc", "f1", "tpr@1%fpr", "tpr@0.1%fpr", "log_loss", "brier", "ece", "fn", "fp", "total_errors"]
]
logo_macro.round(4)


# ## 2. Qualitative LOGO-Fehler (FN & FP)
#
# Verpasste KI-Essays (FN) stammen überwiegend aus Sub-Sources mit bewussten Tippfehlern bzw. Schülerstil (`llama_70b_v1`, `mistral7binstruct_v2`); falsch markierte menschliche Essays (FP) sind besonders formale, fehlerfreie Schüleraufsätze (`persuade_corpus`).

# In[4]:

hard_err[hard_err["category"].isin(["LOGO_FN_RoBERTa", "LOGO_FP_RoBERTa"])].groupby("category").head(5)[
    ["category", "split", "source", "n_words", "score_lr", "score_rob", "snippet"]
]


# ## 3. Multi-Class Modellfamilien-Klassifikation (TF-IDF + Multinomial LR)
#
# Statt binär (`Mensch` vs. `KI`) sagt das Modell per Softmax direkt die wahrscheinlichste Modellfamilie voraus — einmal über alle **8 Klassen** (`human` + 7 KI-Familien) und einmal nur über die **7 KI-Familien** (`ai_only_7_classes`), jeweils im Vergleich zu einem reinen Prompt-Shortcut.

# In[5]:

mc_sum[["setting", "model", "n_classes", "test_accuracy", "test_macro_f1", "test_ovr_auc_macro", "test_log_loss"]].round(4)


# In[6]:

# Per-Class-Auswertung (All 8 Classes): OvR ROC-AUC vs. PR-AUC & F1
mc_pc_all.sort_values("f1", ascending=False).round(4)


# In[7]:

# Plot: Multi-Class Konfusionsmatrix (zeilennormiert) + Per-Family F1
cls_order = ["human", "claude", "palm", "gpt", "mistral", "llama2", "falcon", "cohere"]
cm_ord = mc_cm.loc[cls_order, cls_order]
cm_pct = cm_ord.div(cm_ord.sum(axis=1), axis=0) * 100.0

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

# Links: zeilennormierte Konfusionsmatrix (8x8)
ax1.imshow(cm_pct.to_numpy(), cmap="Blues", vmin=0, vmax=100, aspect="auto")
ax1.set_xticks(np.arange(len(cls_order)), cls_order, rotation=35, ha="right")
ax1.set_yticks(np.arange(len(cls_order)), cls_order)
ax1.set_xlabel("Predicted family")
ax1.set_ylabel("True family")
ax1.set_title("Confusion matrix (row-normalized %, 8 classes)")

for i in range(len(cls_order)):
    for j in range(len(cls_order)):
        cnt = int(cm_ord.iat[i, j])
        if cnt == 0:
            continue
        txt = f"{cm_pct.iat[i, j]:.0f}%" if i == j else f"{cnt}"
        ax1.text(j, i, txt, ha="center", va="center")

# Rechts: Per-Class F1 (All-8 vs. AI-only-7)
pc_all = mc_pc_all.set_index("generator").loc[cls_order]
pc_ai = mc_pc_ai.set_index("generator")
y = np.arange(len(cls_order))[::-1]
h = 0.35

ax2.barh(y + h / 2, pc_all["f1"].to_numpy(), height=h, label="All 8 classes")
ai_vals = [float(pc_ai.loc[c, "f1"]) if c in pc_ai.index else 0.0 for c in cls_order]
ax2.barh(y - h / 2, ai_vals, height=h, label="AI-only 7 classes")

ax2.axvline(0.1368, linestyle="--", label="Prompt shortcut (0.14)")
ax2.set_yticks(y, cls_order)
ax2.set_xlim(0, 1.05)
ax2.set_xlabel("Test F1 score")
ax2.set_title("Per-family F1 (TF-IDF + LR)")
ax2.legend()

fig.tight_layout()
fig.savefig(FIGURES / "multiclass_tfidf.pdf")
plt.show()
