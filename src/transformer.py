"""Week 3: Fine-Tuning von DistilRoBERTa (max. 512 Tokens) auf Random-Split und LOGO-Folds.

Ausführung (aus dem Repo-Root):
    python src/transformer.py --download                 # Modell + Tokenizer in den HF-Cache laden (Login-Node)
    python src/transformer.py --split random --smoke     # Smoke-Test (~200 Essays, 1 Epoche) -> results/week3/smoke_runs/
    python src/transformer.py --split logo_llama2        # voller Lauf für einen Split
    python src/transformer.py --split random --subsample 10000   # nur Train subsamplen (Val/Test bleiben voll)
    python src/transformer.py --merge                    # runs/<split>/ -> Gesamt-CSVs

Ausgaben pro Split in results/week3/runs/<split>/:
    metrics.csv        – 1 Zeile, Spalten wie results/week2/baseline_results.csv + Laufinfos
    test_scores.csv.gz – split, essay_id, label, generator, score, threshold (Schema wie Week 2)
    train_log.csv      – Trainer-Log: step, epoch, train_loss, learning_rate, val_loss, val_auc

Bester Checkpoint (nach Val-AUC): <output-dir>/<split>/best/ (Default: checkpoints/, gitignored).
Nach --merge: results/week3/distilroberta_results.csv + distilroberta_test_scores.csv.gz.
"""
from __future__ import annotations

import argparse
import math
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from utils.metrics import bootstrap_auc_ci, choose_threshold, evaluate

SEED = 42
REPO = Path(__file__).resolve().parent.parent
DATA = Path(__file__).resolve().parent / "data"
RESULTS = REPO / "results" / "week3"
RUNS = RESULTS / "runs"
SMOKE_RUNS = RESULTS / "smoke_runs"
DEFAULT_OUTPUT_DIR = REPO / "checkpoints"

MODEL_NAME = "distilbert/distilroberta-base"
SPLITS = ["random", "logo_claude", "logo_falcon", "logo_gpt", "logo_llama2", "logo_mistral", "logo_palm"]

N_BOOT = 1000
SMOKE_SIZES = {"train": 200, "val": 100, "test": 100}


def load_splits() -> pd.DataFrame:
    """Lädt src/data/splits.csv (und ergänzt Text über preprocessing.DataLoader, falls nicht enthalten)."""
    splits = pd.read_csv(DATA / "splits.csv")
    if "text" in splits.columns:
        splits["text"] = splits["text"].fillna("")
        return splits
    from preprocessing import RAW_CSV, DataLoader
    essays = DataLoader(RAW_CSV).cleaning_data()
    drop_cols = [c for c in ("label", "generator", "prompt_name") if c in splits.columns]
    return essays.merge(splits.drop(columns=drop_cols), on="essay_id", validate="one_to_one")


def get_fold(df: pd.DataFrame, split_col: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return tuple(df[df[split_col] == part] for part in ("train", "val", "test"))


# ----------------------------------------------------------------------
# Daten
# ----------------------------------------------------------------------
def stratified_subsample(df: pd.DataFrame, n: int | None, seed: int = SEED) -> pd.DataFrame:
    """Zieht `n` Zeilen stratifiziert nach Generator (Generator bestimmt das Label eindeutig)."""
    if n is None or n >= len(df):
        return df
    from sklearn.model_selection import train_test_split
    sub, _ = train_test_split(df, train_size=n, stratify=df["generator"], random_state=seed)
    return sub.sort_index()


def tokenize(tok, texts: pd.Series, max_length: int) -> tuple[list[list[int]], np.ndarray]:
    """Tokenisiert ohne Padding; kürzt auf die ersten `max_length` Tokens (Head-Truncation,
    abschließendes </s> bleibt erhalten). Gibt zusätzlich eine Maske 'wurde gekürzt' zurück."""
    ids = tok(list(texts), add_special_tokens=True, truncation=False, verbose=False)["input_ids"]
    truncated = np.array([len(x) > max_length for x in ids])
    ids = [x if len(x) <= max_length else x[: max_length - 1] + [tok.sep_token_id] for x in ids]
    return ids, truncated


class EssayDataset:
    """Minimales torch-Dataset: input_ids + attention_mask + labels (Padding via DataCollator)."""

    def __init__(self, input_ids: list[list[int]], labels: np.ndarray):
        self.input_ids = input_ids
        self.labels = labels

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, i: int) -> dict:
        ids = self.input_ids[i]
        return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": int(self.labels[i])}


# ----------------------------------------------------------------------
# Hilfen
# ----------------------------------------------------------------------
def device_name() -> str:
    import torch
    if torch.cuda.is_available():
        return f"cuda:{torch.cuda.get_device_name(0)}"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def positive_proba(logits: np.ndarray) -> np.ndarray:
    """Softmax-Wahrscheinlichkeit der Klasse 1 (KI)."""
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return (e[:, 1] / e.sum(axis=1)).astype(np.float32)


def compute_metrics(eval_pred) -> dict:
    from sklearn.metrics import roc_auc_score
    logits, labels = eval_pred
    return {"roc_auc": float(roc_auc_score(labels, positive_proba(logits)))}


def tidy_log(log_history: list[dict]) -> pd.DataFrame:
    # Letzte Zeile des Trainers enthält 'train_loss' = Mittel über das ganze Training -> eigene Spalte
    log = pd.DataFrame(log_history).rename(columns={"train_loss": "train_loss_mean"}).rename(columns={
        "loss": "train_loss", "eval_loss": "val_loss", "eval_roc_auc": "val_auc"})
    cols = ["step", "epoch", "train_loss", "learning_rate", "val_loss", "val_auc", "train_loss_mean"]
    return log[[c for c in cols if c in log.columns]]


# ----------------------------------------------------------------------
# Training eines Splits
# ----------------------------------------------------------------------
def run_split(split: str, args: argparse.Namespace) -> pd.DataFrame:
    import torch
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                              Trainer, TrainingArguments, set_seed)

    set_seed(SEED)
    t0 = time.perf_counter()

    df = load_splits()
    train, val, test = get_fold(df, split)
    if args.smoke:
        train = stratified_subsample(train, SMOKE_SIZES["train"])
        val = stratified_subsample(val, SMOKE_SIZES["val"])
        test = stratified_subsample(test, SMOKE_SIZES["test"])
    train = stratified_subsample(train, args.subsample)
    print(f"[{split}] train={len(train)} val={len(val)} test={len(test)}  device={device_name()}")

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    ids_tr, trunc_tr = tokenize(tok, train["text"], args.max_length)
    ids_va, _ = tokenize(tok, val["text"], args.max_length)
    ids_te, trunc_te = tokenize(tok, test["text"], args.max_length)
    y_tr, y_va, y_te = (d["label"].to_numpy() for d in (train, val, test))
    trunc_rate = {f"trunc_rate_{name}": float(trunc_te[y_te == lab].mean()) if (y_te == lab).any() else np.nan
                  for name, lab in (("human", 0), ("ai", 1))}
    print(f"[{split}] gekürzt (>{args.max_length} Tokens): train human={trunc_tr[y_tr == 0].mean():.1%} "
          f"ai={trunc_tr[y_tr == 1].mean():.1%} | test human={trunc_rate['trunc_rate_human']:.1%} "
          f"ai={trunc_rate['trunc_rate_ai']:.1%}")

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

    run_dir = args.output_dir / ("smoke" if args.smoke else "") / split
    # 10 % Warmup als feste Schrittzahl (transformers 4.x akzeptiert nur int, 5.x auch Anteile)
    total_steps = math.ceil(len(train) / args.batch_size) * math.ceil(args.epochs)
    warmup_steps = int(0.1 * total_steps)
    train_args = TrainingArguments(
        output_dir=str(run_dir),
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        warmup_steps=warmup_steps,             # 10 % der Trainingsschritte
        weight_decay=0.01,
        fp16=torch.cuda.is_available(),
        eval_strategy="epoch",
        save_strategy="epoch",
        save_only_model=True,                  # keine Optimizer-States -> kleinere Checkpoints
        save_total_limit=1,                    # + bester bleibt immer erhalten
        load_best_model_at_end=True,
        metric_for_best_model="roc_auc",
        greater_is_better=True,
        logging_steps=5 if args.smoke else 50,
        report_to="none",
        seed=SEED,
        data_seed=SEED,
        dataloader_num_workers=args.num_workers,
    )
    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=EssayDataset(ids_tr, y_tr),
        eval_dataset=EssayDataset(ids_va, y_va),
        processing_class=tok,
        data_collator=DataCollatorWithPadding(tok),
        compute_metrics=compute_metrics,
    )
    trainer.train()

    # Bester Checkpoint (bereits geladen) nach <run_dir>/best/, Zwischenstände löschen
    best_dir = run_dir / "best"
    trainer.save_model(str(best_dir))
    for ckpt in run_dir.glob("checkpoint-*"):
        shutil.rmtree(ckpt)

    s_va = positive_proba(trainer.predict(EssayDataset(ids_va, y_va)).predictions)
    s_te = positive_proba(trainer.predict(EssayDataset(ids_te, y_te)).predictions)
    thr = choose_threshold(y_va, s_va)
    runtime = time.perf_counter() - t0

    res = evaluate(y_te, s_te, thr)
    lo, hi = bootstrap_auc_ci(y_te, s_te, n_boot=N_BOOT, seed=SEED)
    log = tidy_log(trainer.state.log_history)
    evals = log.dropna(subset=["val_auc"]) if "val_auc" in log else pd.DataFrame()
    best_epoch = float(evals.loc[evals["val_auc"].idxmax(), "epoch"]) if len(evals) else np.nan

    metrics = pd.DataFrame([{
        "split": split,
        "setting": "random_all" if split == "random" else "logo",
        "runtime_s": round(runtime, 2),
        **res,
        "roc_auc_ci_lo": float(lo),
        "roc_auc_ci_hi": float(hi),
        "model": MODEL_NAME,
        "n_train": len(train),
        "subsample": args.subsample,
        "epochs": args.epochs,
        "best_epoch": best_epoch,
        "max_length": args.max_length,
        **trunc_rate,
        "device": device_name(),
        "smoke": args.smoke,
    }])
    scores = pd.DataFrame({
        "split": split,
        "essay_id": test["essay_id"].values,
        "label": y_te,
        "generator": test["generator"].values,
        "score": s_te,
        "threshold": thr,
    })

    out = (SMOKE_RUNS if args.smoke else RUNS) / split
    out.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(out / "metrics.csv", index=False)
    scores.to_csv(out / "test_scores.csv.gz", index=False)
    log.to_csv(out / "train_log.csv", index=False)

    print(f"[{split}] AUC={res['roc_auc']:.4f} [{lo:.4f}, {hi:.4f}]  F1={res['f1']:.4f}  "
          f"TPR@1%FPR={res['tpr@1%fpr']:.4f}  thr={thr:.3f}  best_epoch={best_epoch}  ({runtime:.0f}s)")
    print(f"[{split}] Ergebnisse -> {out}  |  Modell -> {best_dir}")
    return metrics


# ----------------------------------------------------------------------
# Merge & Download
# ----------------------------------------------------------------------
def merge(runs_dir: Path = RUNS, out_dir: Path = RESULTS) -> None:
    """Führt runs/<split>/ zu distilroberta_results.csv + distilroberta_test_scores.csv.gz zusammen."""
    present = [s for s in SPLITS if (runs_dir / s / "metrics.csv").exists()]
    missing = [s for s in SPLITS if s not in present]
    if not present:
        raise SystemExit(f"Keine Läufe in {runs_dir} gefunden.")
    if missing:
        print(f"Warnung: fehlende Splits {missing}")
    results = pd.concat([pd.read_csv(runs_dir / s / "metrics.csv") for s in present], ignore_index=True)
    scores = pd.concat([pd.read_csv(runs_dir / s / "test_scores.csv.gz") for s in present], ignore_index=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(out_dir / "distilroberta_results.csv", index=False)
    scores.to_csv(out_dir / "distilroberta_test_scores.csv.gz", index=False)
    print(results[["split", "roc_auc", "f1", "tpr@1%fpr", "n_train", "best_epoch", "runtime_s"]]
          .to_string(index=False))
    print(f"-> {out_dir / 'distilroberta_results.csv'}, {out_dir / 'distilroberta_test_scores.csv.gz'}")


def download() -> None:
    """Lädt Modell + Tokenizer in den HF-Cache ($HF_HOME), z. B. auf dem DACHS-Login-Node."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    AutoTokenizer.from_pretrained(MODEL_NAME)
    AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    print(f"{MODEL_NAME} im Cache.")


def main() -> None:
    p = argparse.ArgumentParser(description="Fine-Tuning DistilRoBERTa (Week 3).")
    p.add_argument("--split", choices=SPLITS, help="Split-Spalte aus splits.csv")
    p.add_argument("--subsample", type=int, default=None, help="Anzahl Train-Essays (stratifiziert); Val/Test voll")
    p.add_argument("--epochs", type=float, default=None, help="Default 2 (Smoke: 1)")
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Ordner für Checkpoints")
    p.add_argument("--smoke", action="store_true", help="Mini-Lauf (200/100/100 Essays, Default 1 Epoche)")
    p.add_argument("--merge", action="store_true", help="runs/<split>/ zu Gesamt-CSVs zusammenführen")
    p.add_argument("--download", action="store_true", help="Modell + Tokenizer in den HF-Cache laden")
    args = p.parse_args()

    if args.download:
        download()
    elif args.merge:
        # --merge --smoke testet den Merge auf Smoke-Läufen, ohne die echten Gesamt-CSVs anzufassen
        merge(SMOKE_RUNS, SMOKE_RUNS) if args.smoke else merge()
    elif args.split:
        if args.epochs is None:
            args.epochs = 1 if args.smoke else 2
        run_split(args.split, args)
    else:
        p.error("--split, --merge oder --download angeben")


if __name__ == "__main__":
    main()
