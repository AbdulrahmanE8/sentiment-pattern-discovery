"""Reproducible preprocessing and EDA for IMDb movie-review sentiment data."""

from __future__ import annotations

import argparse
import html
import json
import re
import tarfile
import unicodedata
import urllib.request
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
TEST_SIZE = 0.20
NEGATION_WORDS = {
    "no", "nor", "not", "never", "none", "neither", "nobody", "nothing",
    "nowhere", "without", "noone", "aint",
}
SENTIMENT_WORDS = {"very", "too", "but", "only", "enough", "well"}
STOP_WORDS = ENGLISH_STOP_WORDS.difference(NEGATION_WORDS | SENTIMENT_WORDS)
DATASET_URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Path to a CSV file containing review text and sentiment.")
    parser.add_argument("--download", action="store_true", help="Download the official Stanford IMDb corpus.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    return parser.parse_args()


def download_official_dataset(raw_dir: Path) -> Path:
    """Download and safely unpack the official IMDb archive once."""
    target = raw_dir / "aclImdb"
    if target.exists():
        return target
    raw_dir.mkdir(parents=True, exist_ok=True)
    archive = raw_dir / "aclImdb_v1.tar.gz"
    if archive.exists() and archive.stat().st_size > 0:
        print(f"Using cached archive: {archive}")
    else:
        print(f"Downloading {DATASET_URL}")
        try:
            urllib.request.urlretrieve(DATASET_URL, archive)
        except OSError as error:
            archive.unlink(missing_ok=True)
            raise RuntimeError(
                "Dataset download failed. Check network access or download the CSV manually and run with --input."
            ) from error
    root = raw_dir.resolve()
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar.getmembers():
            destination = (raw_dir / member.name).resolve()
            if root not in destination.parents and destination != root:
                raise ValueError(f"Unsafe path in archive: {member.name}")
        tar.extractall(raw_dir, filter="data")
    return target


def load_official_corpus(corpus_dir: Path) -> pd.DataFrame:
    rows: list[dict[str, str]] = []
    for split in ("train", "test"):
        for sentiment in ("pos", "neg"):
            folder = corpus_dir / split / sentiment
            if not folder.exists():
                raise FileNotFoundError(f"Expected folder not found: {folder}")
            paths = sorted(folder.glob("*.txt"))
            if len(paths) != 12500:
                raise ValueError(f"Incomplete IMDb corpus: {folder} has {len(paths):,} reviews; expected 12,500.")
            for path in paths:
                rows.append({"review": path.read_text(encoding="utf-8"), "sentiment": sentiment,
                             "orig_split": split})
    return pd.DataFrame(rows)


def select_column(columns: list[str], candidates: tuple[str, ...], kind: str) -> str:
    lookup = {column.lower().strip(): column for column in columns}
    for candidate in candidates:
        if candidate in lookup:
            return lookup[candidate]
    raise ValueError(f"Could not find a {kind} column. Available columns: {columns}")


def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Input CSV not found: {path}")
    frame = pd.read_csv(path)
    text_col = select_column(list(frame.columns), ("review", "text", "review_text", "content"), "review text")
    label_col = select_column(list(frame.columns), ("sentiment", "label", "target", "class"), "sentiment label")
    return frame.rename(columns={text_col: "review", label_col: "sentiment"})[["review", "sentiment"]]


def encode_labels(labels: pd.Series) -> pd.Series:
    normalized = labels.astype(str).str.lower().str.strip()
    mapping = {"positive": 1, "pos": 1, "1": 1, "negative": 0, "neg": 0, "0": 0}
    unknown = sorted(set(normalized) - set(mapping))
    if unknown:
        raise ValueError(f"Unsupported sentiment labels: {unknown}. Expected positive/negative or 1/0.")
    return normalized.map(mapping).astype("int8")


def normalize_review(review: str) -> str:
    """Normalize text while retaining stop words and token order."""
    text = html.unescape(str(review))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\bhttps?\b", " ", text, flags=re.IGNORECASE)
    text = text.lower().translate(str.maketrans({"’": "'", "‘": "'", "`": "'", "´": "'"}))
    text = ''.join(ch for ch in unicodedata.normalize('NFKD', text) if not unicodedata.combining(ch))
    text = re.sub(r"\b(can)not\b", r"\1 not", text)
    text = re.sub(r"\bwon't\b", "will not", text)
    text = re.sub(r"\bcan't\b", "can not", text)
    text = re.sub(r"\bshan't\b", "shall not", text)
    text = re.sub(r"\bcant\b", "can not", text)
    text = re.sub(r"\bwont\b", "will not", text)
    text = re.sub(r"\b(do|does|did|is|was|are|were|has|have|had|would|could|should|must)nt\b", r"\1 not", text)
    text = re.sub(r"n't\b", " not", text)
    text = re.sub(r"\bai not\b", "aint", text)
    for suffix, expansion in (("'m", " am"), ("'re", " are"), ("'ve", " have"), ("'ll", " will")):
        text = re.sub(re.escape(suffix) + r"\b", expansion, text)
    text = re.sub(r"'s\b|'d\b", "", text)
    return " ".join(re.findall(r"[^\W\d_]+", text))


def remove_stop_words(text: str) -> str:
    """Remove stop words from normalized text while retaining sentiment words."""
    return " ".join(token for token in text.split() if token not in STOP_WORDS)


def clean_review(review: str) -> str:
    """Remove stop words from normalized text, retaining negation."""
    return remove_stop_words(normalize_review(review))


def make_plots(frame: pd.DataFrame, output_dir: Path) -> None:
    labels = frame["sentiment"].map({0: "Negative", 1: "Positive"})
    counts = labels.value_counts().reindex(["Negative", "Positive"], fill_value=0)
    fig, ax = plt.subplots(figsize=(7, 4))
    counts.plot(kind="bar", color=["#d95f02", "#1b9e77"], ax=ax)
    ax.set(title="IMDb sentiment distribution", xlabel="Sentiment", ylabel="Reviews")
    ax.bar_label(ax.containers[0], padding=3)
    fig.tight_layout()
    fig.savefig(output_dir / "sentiment_distribution.png", dpi=160)
    plt.close(fig)

    lengths = frame["review"].str.split().str.len()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(lengths, bins=50, color="#4c78a8", edgecolor="white")
    ax.set(title="IMDb review length distribution", xlabel="Words per review", ylabel="Reviews")
    fig.tight_layout()
    fig.savefig(output_dir / "review_length_distribution.png", dpi=160)
    plt.close(fig)


def write_report(summary: dict, output_dir: Path) -> None:
    report = f"""# IMDb preprocessing report

## Dataset audit

- Records loaded: {summary['records_loaded']:,}
- Missing review or label values: {summary['missing_rows']:,}
- Exact duplicate review/label pairs removed: {summary['duplicates_removed']:,}
- Additional identical normalized reviews removed: {summary['normalized_duplicates_removed']:,}
- Records after cleaning and quality checks: {summary['records_after_cleaning']:,}
- Class distribution: negative = {summary['class_distribution']['0']:,}, positive = {summary['class_distribution']['1']:,}

## Text processing

1. HTML entities were decoded and HTML tags and URLs were removed.
2. Text was lowercased; punctuation, digits, and unneeded special characters were excluded during tokenization.
3. Accents were normalized and common negative contractions and apostrophe-less negations expanded. Ambiguous apostrophe suffixes were removed; `ain't` was retained as `aint`.
4. Scikit-learn English stop words were removed, except negations and selected sentiment words: {', '.join(sorted(NEGATION_WORDS | SENTIMENT_WORDS))}.
5. Labels were encoded as negative = `0` and positive = `1`.
6. `normalized_review` retains stop words for phrase analysis; `clean_review` removes them and may create artificial adjacent bigrams. Removing digits and punctuation loses ratings, emphasis, and emoticons.

## Split protocol

The cleaned dataset was split into {summary['train_rows']:,} training and {summary['test_rows']:,} test reviews using an 80/20 stratified split with `random_state={RANDOM_STATE}`. This random split does not preserve the official movie separation and may overestimate performance on unseen movies. Fit TF-IDF and Mutual Information within each training fold during cross-validation, and use the test set only for final evaluation.
"""
    (output_dir / "preprocessing_report.md").write_text(report, encoding="utf-8")


def main() -> None:
    args = parse_args()
    if bool(args.input) == bool(args.download):
        raise SystemExit("Provide exactly one source: --input PATH or --download.")
    raw = load_csv(args.input) if args.input else load_official_corpus(download_official_dataset(args.raw_dir))
    eda = raw.dropna(subset=["review", "sentiment"]).copy()
    eda["review"] = eda["review"].astype(str)
    eda["sentiment"] = encode_labels(eda["sentiment"])
    records_loaded = len(raw)
    missing_rows = int(raw[["review", "sentiment"]].isna().any(axis=1).sum())
    raw = raw.dropna(subset=["review", "sentiment"]).copy()
    raw["review"] = raw["review"].astype(str).str.strip()
    raw = raw[raw["review"].ne("")].copy()
    raw["sentiment"] = encode_labels(raw["sentiment"])
    if (raw.groupby("review")["sentiment"].nunique() > 1).any():
        raise ValueError("Conflicting sentiment labels for identical review text require review.")
    duplicates_removed = int(raw.duplicated(["review", "sentiment"]).sum())
    raw = raw.drop_duplicates(["review", "sentiment"]).copy()
    raw["normalized_review"] = raw["review"].map(normalize_review)
    if (raw.groupby("normalized_review")["sentiment"].nunique() > 1).any():
        raise ValueError("Conflicting sentiment labels for identical normalized text require review.")
    normalized_duplicates_removed = int(raw.duplicated("normalized_review").sum())
    raw = raw.drop_duplicates("normalized_review").copy()
    raw["clean_review"] = raw["normalized_review"].map(remove_stop_words)
    raw = raw[raw["clean_review"].ne("")].reset_index(drop=True)

    args.processed_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train, test = train_test_split(raw, test_size=TEST_SIZE, stratify=raw["sentiment"], random_state=RANDOM_STATE)
    train.to_csv(args.processed_dir / "train.csv", index=False)
    test.to_csv(args.processed_dir / "test.csv", index=False)
    train.to_csv(args.processed_dir / "train.csv.gz", index=False, compression="gzip")
    test.to_csv(args.processed_dir / "test.csv.gz", index=False, compression="gzip")

    class_counts = Counter(raw["sentiment"])
    summary = {
        "records_loaded": records_loaded,
        "missing_rows": missing_rows,
        "duplicates_removed": duplicates_removed,
        "normalized_duplicates_removed": normalized_duplicates_removed,
        "records_after_cleaning": len(raw),
        "class_distribution": {"0": class_counts[0], "1": class_counts[1]},
        "train_rows": len(train),
        "test_rows": len(test),
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
    }
    (args.output_dir / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    make_plots(eda, args.output_dir)
    write_report(summary, args.output_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
