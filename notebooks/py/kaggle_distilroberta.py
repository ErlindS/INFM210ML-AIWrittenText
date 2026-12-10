#!/usr/bin/env python
# coding: utf-8

# # Kaggle Submission – Week 3: DistilRoBERTa (`distilbert/distilroberta-base`)
#
# **Gruppe GlEr** · *LLM – Detect AI Generated Text* (Late Submission / Externer Benchmark)
#
# Dieses Notebook überträgt unser **Week-3-Modell** (`src/transformer.py`: `distilbert/distilroberta-base`, max. 512 Tokens, Head-Truncation mit erhaltenem `</s>`, `lr=2e-5`, 2 Epochen, FP16) in ein **vollständig eigenständiges, offline-fähiges Kaggle-Notebook** für [`llm-detect-ai-generated-text`](https://www.kaggle.com/competitions/llm-detect-ai-generated-text).
#
# ### Zwei Betriebsmodi (automatisch erkannt)
# - **Modus A – Fine-Tuning direkt auf Kaggle-GPU (T4 / P100, ~10–15 min):**
#   Basis-Modell `distilroberta-base` als Kaggle Model/Dataset + `thedrcat/daigt-v2-train-dataset` einbinden.
# - **Modus B – Nur Inferenz (~20 s, falls du deinen fertigen DACHS-Checkpoint hochlädst):**
#   Deinen bereits trainierten Ordner `checkpoints/random/best/` als Kaggle Dataset einbinden – das Notebook erkennt den fertigen 2-Klassen-Classifier automatisch (`SKIP_TRAINING = "auto"`) und erzeugt direkt `submission.csv`.
#
# ### Kurzanleitung auf Kaggle
# 1. Auf der Competition-Seite **„Join Competition“ / „Late Submission“** akzeptieren.
# 2. Neues Kaggle-Notebook erstellen → **File → Import Notebook** → `notebooks/kaggle_distilroberta.ipynb`.
# 3. Rechts unter **Add Input** einbinden:
#    - Competition: `llm-detect-ai-generated-text`
#    - Modell: entweder `distilroberta-base` (Kaggle Model/Dataset) **oder** deinen hochgeladenen Checkpoint `checkpoints/random/best/`
#    - Trainingsdaten (nur für Modus A nötig): `thedrcat/daigt-v2-train-dataset`
# 4. In den Settings: **Accelerator: GPU T4 x2 oder P100**, **Internet: OFF**.
# 5. **Save Version → Save & Run All (Commit)** ausführen.
# 6. Danach im Output-Tab auf **Submit** klicken oder per CLI:
#    ```bash
#    kaggle competitions submit -c llm-detect-ai-generated-text -f submission.csv -k erlindsejdiu/<NOTEBOOK> -v <VERSION> -m "Week 3 DistilRoBERTa fine-tuned on DAIGT v2"
#    ```

# In[1]:

import hashlib
import inspect
import json
import math
import re
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

# Hyperparameter identisch zu src/transformer.py (Week 3)
MODEL_NAME = "distilbert/distilroberta-base"
SEED = 42
MAX_LENGTH = 512
BATCH_SIZE = 16
EVAL_BATCH_SIZE = 32
LEARNING_RATE = 2e-5
EPOCHS = 2
WEIGHT_DECAY = 0.01
VAL_FRACTION = 0.05   # 5 % stratifizierter Val-Split zur Wahl der besten Epoche

# "auto" = überspringt Training automatisch, falls ein fertiger SequenceClassification-Checkpoint
# eingebunden ist; ansonsten Fine-Tuning auf DAIGT v2. (True / False zum Erzwingen)
SKIP_TRAINING: str | bool = "auto"

set_seed(SEED)
device = f"cuda:{torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else "cpu"
print(f"PyTorch {torch.__version__} | Device: {device}")

# ## 1. Eingabedateien & Offline-Modell finden
#
# Sucht unter `/kaggle/input` automatisch nach `test_essays.csv`, einem eingebundenen `distilroberta`-Modellordner (Basis-Modell oder bereits trainierter Checkpoint) sowie `train_v2_drcat_02.csv`.

# In[2]:

def find_file(filename: str) -> Path | None:
    kaggle_input = Path("/kaggle/input")
    search_roots = [kaggle_input] if kaggle_input.exists() else [Path.cwd(), Path.cwd().parent]
    for root in search_roots:
        for candidate in root.rglob(filename):
            if candidate.is_file():
                return candidate
    return None


def find_local_model_dir() -> Path | None:
    """Findet ein lokal eingebundenes Hugging-Face-Modellverzeichnis (mit config.json + Gewichten)."""
    search_roots = []
    if Path("/kaggle/input").exists():
        search_roots.append(Path("/kaggle/input"))
    local_ckpt = Path.cwd().parent / "checkpoints"
    if local_ckpt.exists():
        search_roots.append(local_ckpt)

    candidates: list[tuple[int, Path]] = []
    for root in search_roots:
        for cfg in root.rglob("config.json"):
            model_dir = cfg.parent
            has_weights = (
                (model_dir / "model.safetensors").is_file()
                or (model_dir / "pytorch_model.bin").is_file()
            )
            if not has_weights:
                continue
            lower = str(model_dir).lower()
            prio = 0
            if "best" in lower or "checkpoint" in lower:
                prio += 2
            if "distilroberta" in lower or "roberta" in lower:
                prio += 1
            candidates.append((prio, model_dir))

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def is_finetuned_classifier(model_dir: Path) -> bool:
    """Prüft anhand config.json, ob bereits ein feingetunter SequenceClassification-Checkpoint vorliegt."""
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    archs = cfg.get("architectures") or []
    return any("ForSequenceClassification" in a for a in archs)


TEST_CSV = find_file("test_essays.csv")
TRAIN_CSV = find_file("train_v2_drcat_02.csv")
LOCAL_MODEL_DIR = find_local_model_dir()

if LOCAL_MODEL_DIR is not None:
    MODEL_SOURCE = str(LOCAL_MODEL_DIR)
    LOCAL_ONLY = True
    pretrained_is_classifier = is_finetuned_classifier(LOCAL_MODEL_DIR)
else:
    # Fallback nur möglich, wenn Internet aktiviert ist (z. B. lokaler/interaktiver Test)
    MODEL_SOURCE = MODEL_NAME
    LOCAL_ONLY = False
    pretrained_is_classifier = False

do_train = (not pretrained_is_classifier) if SKIP_TRAINING == "auto" else (not bool(SKIP_TRAINING))

print("Model source :", MODEL_SOURCE, f"(local_only={LOCAL_ONLY})")
print("Modus        :", "Fine-Tuning auf DAIGT v2 + Inferenz" if do_train else "Direkte Inferenz (fertiger Checkpoint)")
print("Train CSV    :", TRAIN_CSV)
print("Test CSV     :", TEST_CSV if TEST_CSV else "nicht gefunden -> Dummy-Testset")

# ## 2. Konservative Text-Normalisierung & Tokenisierung (identisch zu `src/transformer.py`)
#
# - Bereinigt nur Zeilenenden (`\r\n`/`\r` → `\n`), `\xa0`, Trailing-Spaces und `>= 3` Newlines.
# - **Head-Truncation auf 512 Tokens:** Abschließendes `</s>`-Token (`sep_token_id`) bleibt immer erhalten.

# In[3]:

MIN_WORDS = 50
_MANY_NEWLINES = re.compile(r"\n{3,}")
_TRAILING_WS = re.compile(r"[ \t]+\n")


def normalize_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ")
    text = _TRAILING_WS.sub("\n", text)
    text = _MANY_NEWLINES.sub("\n\n", text)
    return text.strip()


def load_and_clean_train(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["text"] = df["text"].fillna("").map(normalize_text)
    df["n_words"] = df["text"].str.split().str.len()
    df["essay_id"] = df["text"].map(
        lambda t: hashlib.sha1(t.encode("utf-8")).hexdigest()[:16]
    )
    n_raw = len(df)
    df = df[~((df["label"] == 1) & (df["n_words"] < MIN_WORDS))]
    df = df.drop_duplicates("essay_id").reset_index(drop=True)
    print(
        f"Training geladen: {n_raw:,} roh -> {len(df):,} bereinigt "
        f"(Mensch: {(df['label'] == 0).sum():,}, KI: {(df['label'] == 1).sum():,})"
    )
    return df


def tokenize_texts(tok, texts: pd.Series, max_length: int = MAX_LENGTH) -> tuple[list[list[int]], np.ndarray]:
    ids = tok(list(texts), add_special_tokens=True, truncation=False, verbose=False)["input_ids"]
    truncated = np.array([len(x) > max_length for x in ids])
    ids = [x if len(x) <= max_length else x[: max_length - 1] + [tok.sep_token_id] for x in ids]
    return ids, truncated


class EssayDataset(Dataset):
    def __init__(self, input_ids: list[list[int]], labels: np.ndarray | None = None):
        self.input_ids = input_ids
        self.labels = labels

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, i: int) -> dict:
        ids = self.input_ids[i]
        item = {"input_ids": ids, "attention_mask": [1] * len(ids)}
        if self.labels is not None:
            item["labels"] = int(self.labels[i])
        return item


def positive_proba(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return (e[:, 1] / e.sum(axis=1)).astype(np.float64)


def compute_metrics(eval_pred) -> dict:
    logits, labels = eval_pred
    return {"roc_auc": float(roc_auc_score(labels, positive_proba(logits)))}


if TEST_CSV is not None:
    test_df = pd.read_csv(TEST_CSV)
else:
    test_df = pd.DataFrame({
        "id": ["0000aaaa", "1111bbbb", "2222cccc"],
        "prompt_id": [2, 3, 4],
        "text": ["Aaa bbb ccc.", "Bbb ccc ddd.", "CCC ddd eee."],
    })
test_df["text"] = test_df["text"].fillna("").map(normalize_text)
print(f"Test geladen: {len(test_df):,} Zeilen")

# ## 3. Fine-Tuning (falls Basis-Modell) & Inferenz auf `test_essays.csv`

# In[4]:

t0 = time.perf_counter()
tok = AutoTokenizer.from_pretrained(MODEL_SOURCE, local_files_only=LOCAL_ONLY)
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_SOURCE, num_labels=2, local_files_only=LOCAL_ONLY
)

ids_te, trunc_te = tokenize_texts(tok, test_df["text"], MAX_LENGTH)
print(f"Test tokenisiert: {len(ids_te):,} Essays ({trunc_te.mean():.1%} > {MAX_LENGTH} Tokens)")

collator = DataCollatorWithPadding(tok, pad_to_multiple_of=8 if torch.cuda.is_available() else None)
ta_params = inspect.signature(TrainingArguments.__init__).parameters
trainer_params = inspect.signature(Trainer.__init__).parameters
eval_key = "eval_strategy" if "eval_strategy" in ta_params else "evaluation_strategy"
tok_kwarg = {"processing_class": tok} if "processing_class" in trainer_params else {"tokenizer": tok}

work_dir = Path("/tmp/distilroberta_run")
if do_train:
    if TRAIN_CSV is None:
        raise FileNotFoundError(
            "train_v2_drcat_02.csv nicht gefunden. Bitte 'thedrcat/daigt-v2-train-dataset' "
            "auf Kaggle einbinden oder einen bereits trainierten Checkpoint nutzen."
        )
    full_train = load_and_clean_train(TRAIN_CSV)
    strat_col = full_train["source"] if full_train["source"].value_counts().min() >= 20 else full_train["label"]
    tr_df, va_df = train_test_split(
        full_train, test_size=VAL_FRACTION, stratify=strat_col, random_state=SEED
    )
    ids_tr, trunc_tr = tokenize_texts(tok, tr_df["text"], MAX_LENGTH)
    ids_va, _ = tokenize_texts(tok, va_df["text"], MAX_LENGTH)
    y_tr, y_va = tr_df["label"].to_numpy(), va_df["label"].to_numpy()
    print(f"Split: train={len(tr_df):,} ({trunc_tr.mean():.1%} gekürzt), val={len(va_df):,}")

    n_gpus = max(1, torch.cuda.device_count())
    total_steps = math.ceil(len(tr_df) / (BATCH_SIZE * n_gpus)) * math.ceil(EPOCHS)
    warmup_steps = int(0.1 * total_steps)

    ta_kwargs = {
        "output_dir": str(work_dir),
        "num_train_epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "per_device_train_batch_size": BATCH_SIZE,
        "per_device_eval_batch_size": EVAL_BATCH_SIZE,
        "warmup_steps": warmup_steps,
        "weight_decay": WEIGHT_DECAY,
        "fp16": torch.cuda.is_available(),
        eval_key: "epoch",
        "save_strategy": "epoch",
        "save_total_limit": 1,
        "load_best_model_at_end": True,
        "metric_for_best_model": "roc_auc",
        "greater_is_better": True,
        "logging_steps": 100,
        "report_to": "none",
        "seed": SEED,
        "data_seed": SEED,
        "dataloader_num_workers": 2,
    }
    if "save_only_model" in ta_params:
        ta_kwargs["save_only_model"] = True

    trainer = Trainer(
        model=model,
        args=TrainingArguments(**ta_kwargs),
        train_dataset=EssayDataset(ids_tr, y_tr),
        eval_dataset=EssayDataset(ids_va, y_va),
        data_collator=collator,
        compute_metrics=compute_metrics,
        **tok_kwarg,
    )
    trainer.train()
    val_probs = positive_proba(trainer.predict(EssayDataset(ids_va, y_va)).predictions)
    print(f"Best-Checkpoint Val ROC-AUC: {roc_auc_score(y_va, val_probs):.5f}")
else:
    eval_args = TrainingArguments(
        output_dir=str(work_dir),
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        fp16=torch.cuda.is_available(),
        report_to="none",
        dataloader_num_workers=2,
    )
    trainer = Trainer(model=model, args=eval_args, data_collator=collator, **tok_kwarg)

test_logits = trainer.predict(EssayDataset(ids_te)).predictions
test_probs = positive_proba(test_logits)

if work_dir.exists():
    shutil.rmtree(work_dir, ignore_errors=True)
print(f"Fertig in {time.perf_counter() - t0:.1f}s")

# ## 4. `submission.csv` erzeugen & prüfen

# In[5]:

submission = pd.DataFrame({
    "id": test_df["id"].values,
    "generated": test_probs,
})

# Sanity-Checks für Kaggle-Scoring
assert list(submission.columns) == ["id", "generated"]
assert len(submission) == len(test_df)
assert submission["id"].equals(test_df["id"].reset_index(drop=True))
assert not submission["generated"].isna().any()
assert submission["generated"].between(0.0, 1.0).all()

out_path = Path("submission.csv")
submission.to_csv(out_path, index=False)
print(f"Gespeichert: {out_path.resolve()} ({len(submission):,} Zeilen)")
print(submission["generated"].describe().round(4))
submission.head()
