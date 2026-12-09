#!/usr/bin/env python
# coding: utf-8

# # Kaggle Submission – TF-IDF (Zeichen-3–5-Gramme) + Logistische Regression
#
# **Gruppe GlEr** · *LLM – Detect AI Generated Text* (Late Submission / Externer Benchmark)
#
# Dieses Notebook ist **vollständig eigenständig** (keine lokalen Repo-Imports, **kein Internet nötig**) und erzeugt `submission.csv` für die Kaggle-Competition [`llm-detect-ai-generated-text`](https://www.kaggle.com/competitions/llm-detect-ai-generated-text).
#
# ### Kurzanleitung auf Kaggle
# 1. Auf der Competition-Seite **„Join Competition“ / „Late Submission“** akzeptieren.
# 2. Neues Kaggle-Notebook erstellen (oder diese `.ipynb`-Datei importieren).
# 3. Rechts unter **Add Input**:
#    - Competition-Daten: `llm-detect-ai-generated-text`
#    - Trainingsdaten: `thedrcat/daigt-v2-train-dataset`
# 4. In den Notebook-Einstellungen **Internet: OFF** stellen (CPU reicht, Laufzeit ~1–2 min).
# 5. **Save Version → Save & Run All (Commit)** ausführen.
# 6. Danach entweder direkt im Output-Tab auf **Submit** klicken oder per CLI:
#    ```bash
#    kaggle competitions submit -c llm-detect-ai-generated-text -f submission.csv -k erlindsejdiu/<NOTEBOOK> -v <VERSION> -m "TF-IDF char(3-5) + LR baseline"
#    ```

# In[1]:

import hashlib
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# ## 1. Eingabedateien finden (Kaggle & lokal kompatibel)
#
# Sucht automatisch `train_v2_drcat_02.csv` (DAIGT v2) und `test_essays.csv` (Competition-Testset) unter `/kaggle/input` bzw. lokal im Repository.

# In[2]:

def find_file(filename: str) -> Path:
    kaggle_input = Path("/kaggle/input")
    search_roots = [kaggle_input] if kaggle_input.exists() else [Path.cwd(), Path.cwd().parent]

    for root in search_roots:
        for candidate in root.rglob(filename):
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(
        f"{filename} nicht gefunden. Auf Kaggle bitte die Inputs "
        "'llm-detect-ai-generated-text' und 'daigt-v2-train-dataset' einbinden."
    )


TRAIN_CSV = find_file("train_v2_drcat_02.csv")
try:
    TEST_CSV = find_file("test_essays.csv")
except FileNotFoundError:
    TEST_CSV = None

print("Train CSV:", TRAIN_CSV)
print("Test CSV :", TEST_CSV if TEST_CSV else "nicht gefunden -> lokaler Smoke-Test mit Dummy-Testset")

# ## 2. Konservative Text-Normalisierung & Bereinigung (analog zu Week 1/2)
#
# - Vereinheitlicht Zeilenenden (`\r\n`/`\r` → `\n`), geschützte Leerzeichen (`\xa0` → `" "`), Trailing-Spaces und Mehrfach-Leerzeilen.
# - Behält Stilmerkmale (Groß-/Kleinschreibung, Zeichensetzung, Tippfehler) unverändert bei.
# - Entfernt sehr kurze KI-Texte (`< 50` Wörter) und exakte Duplikate aus dem Training.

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


train_df = load_and_clean_train(TRAIN_CSV)

if TEST_CSV is not None:
    test_df = pd.read_csv(TEST_CSV)
else:
    # Lokaler Fallback, falls test_essays.csv nicht im Ordner liegt
    test_df = pd.DataFrame({
        "id": ["0000aaaa", "1111bbbb", "2222cccc"],
        "prompt_id": [2, 3, 4],
        "text": ["Aaa bbb ccc.", "Bbb ccc ddd.", "CCC ddd eee."],
    })

test_df["text"] = test_df["text"].fillna("").map(normalize_text)
print(f"Test geladen: {len(test_df):,} Zeilen")

# ## 3. Training: TF-IDF (Zeichen-3–5-Gramme) + Logistische Regression
#
# Identische Hyperparameter wie in unserer Week-2-Baseline (`src/tfidf.py` & `src/logistic_classifier.py`), trainiert auf dem gesamten bereinigten DAIGT-v2-Datensatz.

# In[4]:

t0 = time.perf_counter()

vectorizer = TfidfVectorizer(
    analyzer="char",
    ngram_range=(3, 5),
    lowercase=False,
    min_df=2,
)
X_train = vectorizer.fit_transform(train_df["text"])
X_test = vectorizer.transform(test_df["text"])
print(f"TF-IDF Matrix: {X_train.shape[0]:,} Essays × {X_train.shape[1]:,} Features ({time.perf_counter() - t0:.1f}s)")

t1 = time.perf_counter()
clf = LogisticRegression(C=1.0, max_iter=1000)
clf.fit(X_train, train_df["label"].values)
print(f"Logistische Regression gefittet ({time.perf_counter() - t1:.1f}s)")

test_probs = clf.predict_proba(X_test)[:, 1]

# ## 4. `submission.csv` erzeugen & prüfen

# In[5]:

submission = pd.DataFrame({
    "id": test_df["id"].values,
    "generated": test_probs.astype(np.float64),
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
