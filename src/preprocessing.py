from __future__ import annotations
import hashlib
import re
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RAW_CSV = DATA / "daigt_v2" / "train_v2_drcat_02.csv"
DUP_CSV = DATA / "near_duplicates.csv"

MIN_WORDS = 50
DUP_THRESHOLD = 0.9


GENERATOR = {
    "chat_gpt_moth": "gpt", "radek_500": "gpt", "radekgpt4": "gpt",
    "llama2_chat": "llama2", "llama_70b_v1": "llama2", "NousResearch/Llama-2-7b-chat-hf": "llama2",
    "mistral7binstruct_v1": "mistral", "mistral7binstruct_v2": "mistral",
    "mistralai/Mistral-7B-Instruct-v0.1": "mistral",
    "darragh_claude_v6": "claude", "darragh_claude_v7": "claude",
    "kingki19_palm": "palm", "palm-text-bison1": "palm",
    "falcon_180b_v1": "falcon",
    "cohere-command": "cohere",
}


class DataLoader:
    raw_data: pd.DataFrame
    cleaned_data: pd.DataFrame | None

    def __init__(self, raw_csv: str | Path) -> None:
        self.raw_data = self.load_data_unsanitized(raw_csv)
        self.cleaned_data = None

    @staticmethod
    def load_data_unsanitized(raw_csv: str | Path) -> pd.DataFrame:
        return pd.read_csv(raw_csv)

    def display_raw_data(self, n: int = 5) -> None:
        df = self.raw_data
        print(f"Rohdaten: {len(df):,} Zeilen × {df.shape[1]} Spalten")
        print("Spalten & NaNs:", df.isna().sum().to_dict())
        print("\nLabel-Verteilung:")
        counts = df["label"].value_counts().sort_index()
        pct = df["label"].value_counts(normalize=True).sort_index() * 100
        print(pd.DataFrame({"count": counts, "percent": pct.round(1)}))

    @staticmethod
    def display_cleaning_steps() -> None:
        print(
            "1. Normalisierung: Newlines und Spaces bereinigen\n"
            "2. Kurze/kaputte Texte entfernen (< 50 Wörter)\n"
            "3. Exakte und Near-Duplikate entfernen"
        )

    def cleaning_data(self, raw_csv: str | Path | None = None, dedup: bool = True) -> pd.DataFrame:
        df = self.load_data_unsanitized(raw_csv) if raw_csv is not None else self.raw_data.copy()
        df = self.normalize_text(df)
        df["generator"] = df["source"].map(GENERATOR).where(df["label"] == 1, "human")
        df = df.dropna(subset=["generator"])
        df = self.remove_short_texts(df)
        df = df.drop_duplicates("essay_id").reset_index(drop=True)
        if dedup:
            df = self.remove_near_duplicates(df)
        self.cleaned_data = df
        return df

    @staticmethod
    def _clean_single_text(text: str) -> str:
        text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ")
        text = re.compile(r"[ \t]+\n").sub("\n", text)
        text = re.compile(r"\n{3,}").sub("\n\n", text)
        return text.strip()

    @classmethod
    def normalize_text(cls, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["text_raw"] = df["text"]
        df["text"] = df["text"].map(cls._clean_single_text)
        df["n_words"] = df["text"].str.split().str.len()
        df["n_chars"] = df["text"].str.len()
        df["essay_id"] = df["text"].map(
            lambda t: hashlib.sha1(t.encode("utf-8")).hexdigest()[:16]
        )
        return df

    @staticmethod
    def find_duplicates(
        df: pd.DataFrame,
        threshold: float = DUP_THRESHOLD,
        chunk: int = 1500,
    ) -> pd.DataFrame:
        from sklearn.feature_extraction.text import TfidfVectorizer

        X = TfidfVectorizer(
            ngram_range=(1, 2), min_df=2, sublinear_tf=True, dtype=np.float32
        ).fit_transform(df["text"])
        XT = X.T.tocsr()
        pairs = []
        for s in range(0, X.shape[0], chunk):
            S = (X[s:s + chunk] @ XT).toarray()
            rows, cols = np.where(S > threshold)
            keep = s + rows < cols
            pairs.append(np.c_[s + rows[keep], cols[keep], S[rows[keep], cols[keep]]])
        p = np.vstack(pairs) if pairs else np.empty((0, 3))
        return pd.DataFrame({"i": p[:, 0].astype(int), "j": p[:, 1].astype(int), "sim": p[:, 2]})

    @classmethod
    def remove_near_duplicates(
        cls,
        df: pd.DataFrame,
        threshold: float = DUP_THRESHOLD,
        cache_csv: Path = DUP_CSV,
    ) -> pd.DataFrame:
        if cache_csv.exists():
            pairs = pd.read_csv(cache_csv)
        else:
            p = cls.find_duplicates(df, threshold=threshold)
            pairs = pd.DataFrame({
                "id_a": df["essay_id"].values[p["i"]],
                "id_b": df["essay_id"].values[p["j"]],
                "src_a": df["source"].values[p["i"]],
                "src_b": df["source"].values[p["j"]],
                "sim": p["sim"].round(4),
            })
            pairs.to_csv(cache_csv, index=False)

        pos = {eid: k for k, eid in enumerate(df["essay_id"])}
        parent = list(range(len(df)))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for a, b in zip(pairs["id_a"], pairs["id_b"]):
            if a in pos and b in pos:
                ra, rb = find(pos[a]), find(pos[b])
                if ra != rb:
                    parent[rb] = ra

        root = np.array([find(k) for k in range(len(df))])
        keep = np.ones(len(df), dtype=bool)
        grouped = df.assign(
            _root=root,
            _prio=(df["source"] != "persuade_corpus").astype(int),
            _pos=np.arange(len(df)),
        )
        for _, grp in grouped[grouped.duplicated("_root", keep=False)].groupby("_root"):
            keep[grp["_pos"]] = False
            if grp["label"].nunique() == 1:
                keep[grp.sort_values(["_prio", "_pos"])["_pos"].iloc[0]] = True
        return df[keep].reset_index(drop=True)

    @staticmethod
    def remove_short_texts(
        df: pd.DataFrame,
        min_words: int = MIN_WORDS,
        ai_only: bool = True,
    ) -> pd.DataFrame:
        n_words = df["n_words"] if "n_words" in df.columns else df["text"].str.split().str.len()
        if ai_only:
            mask = ~((df["label"] == 1) & (n_words < min_words))
        else:
            mask = n_words >= min_words
        return df[mask].reset_index(drop=True)


def run_all() -> None:
    data = DataLoader(RAW_CSV)
    data.display_raw_data()
    cleaned = data.cleaning_data()
    print(f"\nBereinigt: {len(cleaned):,} Zeilen (entfernt: {len(data.raw_data) - len(cleaned):,})")



if __name__ == "__main__":
    run_all()
