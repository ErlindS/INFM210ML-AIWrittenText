# INFM210ML – Can we detect AI-written text?

AI Lab WS 26/27 · Gruppe **GlEr** (Gleb Janickij, Erlind S.)

**Forschungsfrage:** Erkennt ein Detektor für KI-generierte Essays auch Texte eines
Sprachmodells, das er im Training nie gesehen hat? Dazu vergleichen wir den Random-Split
mit Leave-One-Generator-Out (LOGO) auf identischen Testzeilen.

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
python src/data/KaggleDataDownloader.py      # DAIGT v2 -> src/data/daigt_v2/
```

Datensatz: Kaggle `thedrcat/daigt-v2-train-dataset`, Datei `train_v2_drcat_02.csv`
(SHA-256 `f0c81260…65e565c`, 44 868 Essays).

## Pipeline (Week 1)

```bash
cd src
python splits.py      # Bereinigung + Random-Split + LOGO-Folds -> data/splits.csv
```

Danach `notebooks/week1_data_analysis.ipynb` ausführen: Statistiken -> `results/week1/`,
Abbildungen für die Folien -> `docs/slides/week1/figures/`.

| Datei | Inhalt |
|---|---|
| `src/data_utils.py` | Laden, Text-Normalisierung, Generator-Familien, Near-Duplicate-Entfernung, `load_splits()` / `get_fold()` |
| `src/splits.py` | Random 70/10/20 (stratifiziert nach Generator) und 6 LOGO-Folds |
| `src/metrics.py` | ROC-AUC (primär), F1 mit Val-Schwelle, TPR@1 %FPR, Bootstrap-KI |
| `src/data/splits.csv` | Split-Zuordnung pro `essay_id` (Hash des normalisierten Texts) |
| `src/data/near_duplicates.csv` | Gefundene Near-Duplicate-Paare (Cache, wird bei Bedarf neu berechnet, ~3 min) |
| `notebooks/week1_data_analysis.ipynb` | Week-1-Analyse: Zählungen, Längen, Shortcut-Checks, Plots; Export ohne Ausgaben unter `notebooks/py/` |
| `docs/slides/week1/week1.pdf` | Folien für den Check-in am 27.11. |

## Baseline (Week 2)

```bash
.venv/bin/python src/baseline.py   # TF-IDF (Zeichen-3–5-Gramme) + LR + Shortcuts -> results/week2/
.venv/bin/python src/check_gpu.py  # GPU-Check für DACHS-Cluster / Colab (Week 3+)
```

| Datei | Inhalt |
|---|---|
| `src/tfidf.py` | TF-IDF-Vektorisierer (`char`, 3–5-Gramme, `lowercase=False`, `min_df=2`) |
| `src/logistic_classifier.py` | Logistische Regression (`C=1.0`, L2, `max_iter=1000`) |
| `src/baseline.py` | Auswertung der Baseline (`src/tfidf.py` + `src/logistic_classifier.py`) auf Random & allen 6 LOGO-Folds + Längen-/Prompt-Shortcuts |
| `src/check_gpu.py` | Verifikation der GPU-Umgebung (PyTorch, CUDA, optional `distilroberta-base` Forward-Pass) |
| `requirements-gpu.txt` | GPU-Abhängigkeiten für Week 3+ (`torch`, `transformers`, `datasets`, `accelerate`) |
| `notebooks/week2_baseline.ipynb` | Week-2-Auswertung & Plots (`notebooks/py/week2_baseline.py` als `.py`-Export) |
| `results/week2/` | Tabellen (`baseline_results.csv`, `paired_comparison.csv`, `shortcut_results.csv`, `top_ngrams.csv`, `test_scores.csv.gz`) |
| `docs/slides/week2/week2.pdf` | Folien für den Check-in am 04.12. |

## Fine-Tuning (Week 3)

DistilRoBERTa (`distilbert/distilroberta-base`, max. 512 Tokens, Head-Truncation) wird auf dem
Random-Split und allen 6 LOGO-Folds feinjustiert: lr 2e-5, Batch 16, 2 Epochen, 10 % Warmup,
Weight Decay 0.01, fp16 (nur CUDA), bester Checkpoint nach Val-AUC. Schwelle und Metriken wie in
Week 2 (`src/metrics.py`), ausgewertet auf identischen Testzeilen.

**Lokal (Smoke-Test, MPS/CPU):**

```bash
.venv/bin/pip install -r requirements-gpu.txt
.venv/bin/python src/transformer.py --split random --smoke   # 200/100/100 Essays, 1 Epoche -> results/week3/smoke_runs/
```

**DACHS-Cluster (SLURM-Array, ein Task pro Split):**

```bash
# einmalig auf dem Login-Node (mit Internet): venv + Modell in den Cache laden
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt -r requirements-gpu.txt
HF_HOME=$PWD/hf_cache .venv/bin/python src/transformer.py --download

# Partition in scripts/week3_train.sbatch anpassen (sinfo), dann:
sbatch scripts/week3_train.sbatch                                # alle 7 Splits parallel
sbatch --export=ALL,SUBSAMPLE=10000 scripts/week3_train.sbatch   # falls ein Lauf zu lange dauert
squeue -u $USER                                                  # Status

# wenn alle Tasks fertig sind:
.venv/bin/python src/transformer.py --merge
```

**Vergleich mit der Baseline (lokal, ~40 s):**

```bash
.venv/bin/python src/compare_week3.py   # gepaarter Bootstrap RoBERTa vs. TF-IDF + LR -> results/week3/
```

Danach `notebooks/week3_transformer.ipynb` ausführen: Tabellen + Abbildungen für die Folien
(`docs/slides/week3/figures/`).

| Datei | Inhalt |
|---|---|
| `src/transformer.py` | Fine-Tuning pro Split (`--split`, `--subsample N` = stratifiziert nur Train, `--output-dir`, `--smoke`), `--merge`, `--download` |
| `scripts/week3_train.sbatch` | SLURM-Array 0–6 (0 random, 1 claude, 2 falcon, 3 gpt, 4 llama2, 5 mistral, 6 palm), offline über `hf_cache/` |
| `results/week3/runs/<split>/` | `metrics.csv` (Schema wie `baseline_results.csv` + `n_train`, `subsample`, `best_epoch`, `trunc_rate_*`, `device`), `test_scores.csv.gz`, `train_log.csv` |
| `results/week3/distilroberta_results.csv` | Alle Splits zusammengeführt (`--merge`) – Grundlage für den Vergleich mit TF-IDF + LR |
| `results/week3/distilroberta_test_scores.csv.gz` | Test-Scores aller Splits (gleiches Schema wie `results/week2/test_scores.csv.gz`) |
| `src/compare_week3.py` | Gepaarter Bootstrap (1000×, stratifiziert) DistilRoBERTa vs. TF-IDF + LR pro Split + Generalisierungs-Gap random(g) vs. logo_g für beide Modelle |
| `results/week3/model_comparison.csv` | Pro Split: AUC / F1 / TPR@1%FPR beider Modelle, Δ (RoBERTa − LR) mit 95%-KI und Signifikanz |
| `results/week3/generalization_gap.csv` | Pro Generator: random(g), logo_g, Gap je Modell und ΔGap (RoBERTa − LR) mit 95%-KI |
| `notebooks/week3_transformer.ipynb` | Week-3-Auswertung Random-Split (RoBERTa vs. LR, Fehler, Trainingskurven, Laufzeit) (`notebooks/py/week3_transformer.py` als `.py`-Export) |
| `checkpoints/<split>/best/` | Bester Checkpoint (`model.safetensors` + Config + Tokenizer, ≈ 330 MB), gitignored |
| `logs/` | SLURM-Ausgaben, gitignored |

Modell wiederverwenden:

```python
from transformers import AutoModelForSequenceClassification, AutoTokenizer
model = AutoModelForSequenceClassification.from_pretrained("checkpoints/random/best")
tok = AutoTokenizer.from_pretrained("checkpoints/random/best")
```

In späteren Experimenten werden die Daten so geladen:

```python
from data_utils import load_splits, get_fold
df = load_splits()
train, val, test = get_fold(df, "logo_gpt")   # oder "random"
```
