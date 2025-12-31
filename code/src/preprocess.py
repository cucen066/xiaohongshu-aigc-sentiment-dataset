import argparse
from pathlib import Path
from typing import List

import pandas as pd

from utils import PROCESSED_DIR, RAW_DATA_DIR, clean_text, ensure_dir, load_stopwords


def collect_comment_files(raw_dir: Path) -> List[Path]:
    return sorted(raw_dir.glob("**/Comments*.csv"))


def normalize_sentiment(label: str) -> int | None:
    if pd.isna(label):
        return None
    value = str(label).strip().lower()
    if value in {"1", "positive", "pos", "p"}:
        return 1
    if value in {"0", "negative", "neg", "n"}:
        return 0
    return None


def parse_datetime(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    return pd.to_datetime(numeric, errors="coerce", unit="ms")


def preprocess(raw_dir: Path = RAW_DATA_DIR, output_path: Path | None = None) -> pd.DataFrame:
    output_file = output_path or (PROCESSED_DIR / "processed_comments.csv")
    ensure_dir(output_file.parent)

    stopwords = load_stopwords()
    frames: list[pd.DataFrame] = []

    for csv_file in collect_comment_files(raw_dir):
        df = pd.read_csv(csv_file)
        if "content" not in df.columns or "sentiment" not in df.columns:
            continue
        df = df.copy()
        df["theme"] = csv_file.parent.name
        df["sentiment_label"] = df["sentiment"].apply(normalize_sentiment)
        df["content"] = df["content"].fillna("")
        df["text"] = df["content"].astype(str).apply(clean_text)
        frames.append(df)

    if not frames:
        raise FileNotFoundError(f"No comment files found under {raw_dir}")

    data = pd.concat(frames, ignore_index=True)
    data["text_length"] = data["text"].str.len()
    data = data[(data["text_length"] >= 2) & data["sentiment_label"].isin([0, 1])]

    data["timestamp"] = parse_datetime(data.get("create_time"))
    data["date"] = data["timestamp"].dt.date
    data = data.dropna(subset=["text", "sentiment_label"]).reset_index(drop=True)

    data = data.drop_duplicates(subset=["comment_id", "content", "timestamp"], keep="first")

    data.to_csv(output_file, index=False, encoding="utf-8")

    summary = (
        data.groupby(["theme", "sentiment_label"]).size().reset_index(name="count")
    )
    summary_file = output_file.parent / "dataset_summary.csv"
    summary.to_csv(summary_file, index=False, encoding="utf-8")

    return data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess raw comment CSV files.")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=RAW_DATA_DIR,
        help="Directory containing raw data folders.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output CSV path for processed data.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    df = preprocess(args.raw_dir, args.output)
    print(f"Processed {len(df)} rows. Saved to {args.output or (PROCESSED_DIR / 'processed_comments.csv')}")
