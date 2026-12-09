from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from preprocessing import DATA, RAW_CSV, DataLoader

RESULTS = Path(__file__).resolve().parent.parent / "results" / "week1"
SEED = 42
TEST_SIZE = 0.20
VAL_SIZE=0.10
MIN_ESSAYS=1000

def make_splits(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    df = df.copy()


    counts = df.loc[df["label"] == 1, "generator"].value_counts()
    selected = sorted(counts[counts >= MIN_ESSAYS].index)

    rest, test = train_test_split(df.index, 
                                  test_size=TEST_SIZE,
                                  stratify=df["generator"], 
                                  random_state=SEED)
    
    train, val = train_test_split(rest, 
                                  test_size=VAL_SIZE / (1 - TEST_SIZE),
                                  stratify=df.loc[rest, "generator"], 
                                  random_state=SEED)


    df["random"] = "train"
    df.loc[val, "random"] = "val"
    df.loc[test, "random"] = "test"

    for g in selected:
        col = f"logo_{g}"
        is_g = df["generator"] == g
        df[col] = "unused"

        trainval = df["random"].isin(["train", "val"]) & ~is_g
        df.loc[trainval, col] = df.loc[trainval, "random"]

        test_rows = (df["random"] == "test") & (is_g | (df["generator"] == "human"))
        df.loc[test_rows, col] = "test"

    return df, ["random"] + [f"logo_{g}" for g in selected]

def save_splits(df: pd.DataFrame, split_cols: list[str], save_full_csvs: bool = False) -> None:
    cols = ["essay_id", "text", "label", "generator", "prompt_name", "n_words", *split_cols]
    df[cols].to_csv(DATA / "splits.csv", index=False)


if __name__ == "__main__":
    cleaned = DataLoader(RAW_CSV).cleaning_data()
    df_splits, split_cols = make_splits(cleaned)
    save_splits(df_splits, split_cols, save_full_csvs=False)
    print("Gespeichert:", DATA / "splits.csv", "mit Spalten:", split_cols)
