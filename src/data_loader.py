"""
data_loader.py

Handles loading data for the sentiment analysis project.

Supports three sources:
1. "sample"  -> the small bundled CSV (data/sample_reviews.csv), good for
                quickly testing that the pipeline runs end-to-end.
2. a CSV path -> any CSV with 'text' and 'label' columns (label in
                {"positive", "negative"} or {0,1}).
3. "imdb"    -> the full 50k-review IMDB dataset via HuggingFace `datasets`.
                Requires internet access (downloads from huggingface.co).
4. "twitter" -> NLTK's twitter_samples, with the emoticons removed.

Training code should call `load_splits`, which returns train / validation /
test. Every choice (hyperparameters, checkpoint) is made on validation; the
test set is only for the final number.
"""

import os
import pandas as pd
from sklearn.model_selection import train_test_split

try:  # `src` on sys.path (scripts, tests) or imported as a package (uvicorn src.api:app)
    from preprocessing import clean_text, strip_emoticons
except ImportError:
    from .preprocessing import clean_text, strip_emoticons

LABEL_MAP = {"negative": 0, "positive": 1, 0: 0, 1: 1}


def _normalize_labels(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["label"] = df["label"].map(lambda x: LABEL_MAP.get(x, x))
    df["label"] = df["label"].astype(int)
    return df


def load_csv(path: str, test_size: float = 0.2, random_state: int = 42):
    df = pd.read_csv(path)
    assert "text" in df.columns and "label" in df.columns, \
        "CSV must have 'text' and 'label' columns"
    df = _normalize_labels(df)
    train_df, test_df = train_test_split(
        df, test_size=test_size, random_state=random_state, stratify=df["label"]
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def load_sample(test_size: float = 0.25, random_state: int = 42):
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(here, "data", "sample_reviews.csv")
    return load_csv(path, test_size=test_size, random_state=random_state)


def load_imdb(sample_size: int = None):
    """
    Loads the full IMDB dataset via HuggingFace `datasets`.
    Requires internet access to huggingface.co (not available in
    network-restricted sandboxes -- run this locally or in Colab).
    """
    from datasets import load_dataset

    ds = load_dataset("stanfordnlp/imdb")
    train_df = pd.DataFrame(ds["train"])
    test_df = pd.DataFrame(ds["test"])

    if sample_size:
        train_df = train_df.sample(n=sample_size, random_state=42).reset_index(drop=True)
        test_df = test_df.sample(n=min(sample_size // 4, len(test_df)), random_state=42).reset_index(drop=True)

    return train_df, test_df


def _drop_duplicate_texts(df: pd.DataFrame) -> pd.DataFrame:
    """
    Keep one row per distinct cleaned text, so a retweet cannot sit in both
    train and test. Texts that appear with both labels are dropped entirely.
    """
    key = df["text"].map(lambda t: clean_text(t, remove_mentions=True, remove_hashtag_symbol=True))
    df = df.assign(_key=key)
    df = df[df["_key"] != ""]
    conflicting = df.groupby("_key")["label"].transform("nunique") > 1
    return df[~conflicting].drop_duplicates("_key").drop(columns="_key").reset_index(drop=True)


def load_twitter(test_size: float = 0.2, random_state: int = 42):
    """
    Loads NLTK's `twitter_samples` corpus: 5,000 positive and 5,000 negative
    tweets. Downloads automatically on first call (requires internet access to
    raw.githubusercontent.com).

    The corpus was labelled by emoticon: positive tweets contain ":)" and
    negative ones ":(". Left in, the emoticon *is* the label, and a model that
    sees punctuation (DistilBERT) scores near 100% without reading the tweet.
    They are therefore removed, then duplicates are dropped before splitting.
    """
    import nltk
    try:
        nltk.data.find("corpora/twitter_samples")
    except LookupError:
        nltk.download("twitter_samples", quiet=True)
    from nltk.corpus import twitter_samples

    pos = twitter_samples.strings("positive_tweets.json")
    neg = twitter_samples.strings("negative_tweets.json")

    df = pd.DataFrame(
        {"text": [strip_emoticons(t) for t in pos + neg], "label": [1] * len(pos) + [0] * len(neg)}
    )
    df = _drop_duplicate_texts(df)
    train_df, test_df = train_test_split(
        df, test_size=test_size, random_state=random_state, stratify=df["label"]
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def load_data(source: str = "sample", **kwargs):
    """
    source: "sample" | "imdb" | "twitter" | "/path/to/file.csv"
    """
    if source == "sample":
        return load_sample(**kwargs)
    elif source == "imdb":
        return load_imdb(**kwargs)
    elif source == "twitter":
        return load_twitter(**kwargs)
    elif os.path.isfile(source):
        return load_csv(source, **kwargs)
    else:
        raise ValueError(f"Unknown data source: {source}")


def load_splits(source: str = "sample", val_size: float = 0.15, random_state: int = 42, **kwargs):
    """
    Returns (train_df, val_df, test_df). The baseline and the transformer both
    use this function, so they see exactly the same rows.
    """
    train_df, test_df = load_data(source, **kwargs)
    # IMDB ships with some reviews present in both its train and test files.
    train_df = train_df[~train_df["text"].isin(set(test_df["text"]))].drop_duplicates("text")
    train_df, val_df = train_test_split(
        train_df, test_size=val_size, random_state=random_state, stratify=train_df["label"]
    )
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df


if __name__ == "__main__":
    train_df, val_df, test_df = load_splits("sample")
    print(f"Train: {len(train_df)} | Validation: {len(val_df)} | Test: {len(test_df)}")
    print(train_df.head())
