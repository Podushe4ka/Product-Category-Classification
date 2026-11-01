"""Shared preprocessing for product category notebooks.

Run notebooks from the project root so data/ and cache/ resolve consistently.
"""
from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import unquote, urlparse

import pandas as pd

SEED = 42
TRAIN_PATH = Path("data/train.parquet.snappy")
TEST_PATH = Path("data/test.parquet.snappy")
TREE_PATH = Path("tree.csv")
LABEL_COL = "category_ind"
TEXT_COLS = ["name", "description", "model", "type_prefix", "vendor"]
RAW_COLS = TEXT_COLS + ["url", "image_url"]
TOKEN_RE = re.compile(r"[^0-9a-zA-Zа-яёА-ЯЁ]+")


def parse_url(value: object) -> tuple[str, str, str, str]:
    """Return normalized host, positional path segments, path tokens, query-free URL."""
    raw = "" if pd.isna(value) else str(value).strip()
    parsed = urlparse(raw)
    host = parsed.netloc.lower().split(":")[0]
    if host.startswith("www."):
        host = host[4:]
    path = unquote(parsed.path).lower()
    segments = [segment for segment in path.split("/") if segment]
    seg_tokens = [f"s{i}_{TOKEN_RE.sub('-', s).strip('-')}" for i, s in enumerate(segments[:3])]
    words = [token for token in TOKEN_RE.split(path) if token and not (token.isdigit() and len(token) >= 4)]
    url_key = parsed._replace(query="", fragment="").geturl().rstrip("?")
    return host, " ".join(seg_tokens), " ".join(words), url_key


def preprocess_frame(df: pd.DataFrame, *, labeled: bool | None = None) -> pd.DataFrame:
    """Normalize source fields and add URL-derived features without changing row order."""
    out = df.copy()
    for col in RAW_COLS:
        if col not in out:
            out[col] = ""
        out[col] = out[col].fillna("").astype(str).str.strip()
    parsed = out["url"].map(parse_url)
    out[["host", "segs", "path_text", "url_key"]] = pd.DataFrame(parsed.tolist(), index=out.index)
    if labeled is True and LABEL_COL not in out:
        raise KeyError(f"Missing target column {LABEL_COL!r}")
    if labeled is None:
        labeled = LABEL_COL in out
    if labeled:
        out[LABEL_COL] = pd.to_numeric(out[LABEL_COL], errors="raise").astype("int64")
    return out


def load_data(train_path: str | Path = TRAIN_PATH, test_path: str | Path = TEST_PATH,
              *, debug_n: int | None = None, deduplicate: bool = False,
              seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load train/test, normalize fields, optionally sample train and trim test.

    By default duplicate rows are preserved to match the full 30.10 run. Set
    deduplicate=True to reproduce the row de-duplication used in EDA_AI.
    """
    train = pd.read_parquet(train_path)
    test = pd.read_parquet(test_path)
    if deduplicate:
        train = train.drop_duplicates().reset_index(drop=True)
        test = test.drop_duplicates().reset_index(drop=True)
    if debug_n:
        if debug_n > len(train):
            raise ValueError(f"debug_n={debug_n} exceeds train rows={len(train)}")
        train = train.sample(debug_n, random_state=seed).reset_index(drop=True)
        test = test.head(debug_n).reset_index(drop=True)
    return preprocess_frame(train, labeled=True), preprocess_frame(test, labeled=False)


def tagged_text(df: pd.DataFrame) -> pd.Series:
    """Create field-aware text for the RuBERT feature branch."""
    tags = [("type_prefix", "тип"), ("name", "название"), ("model", "модель"),
            ("vendor", "бренд"), ("description", "описание")]
    texts = []
    for row in df[TEXT_COLS + ["path_text"]].itertuples(index=False, name=None):
        values = dict(zip(TEXT_COLS + ["path_text"], row))
        parts = [f"{tag}: {' '.join(str(values[col]).split())}" for col, tag in tags if str(values[col]).strip()]
        if not parts:
            parts.append("ссылка: " + str(values["path_text"]))
        texts.append(" | ".join(parts))
    return pd.Series(texts, index=df.index, name="text")
