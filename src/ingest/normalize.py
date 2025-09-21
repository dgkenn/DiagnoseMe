from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path
from typing import List

import pandas as pd

LOGGER = logging.getLogger("pubmed_normalize")


def normalize_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    df = df.copy()
    df["title"] = df["title"].apply(normalize_text)
    df["abstract"] = df["abstract"].apply(normalize_text)
    df = df[df["abstract"] != ""]
    df = df.drop_duplicates(subset=["pmid"])
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
    df["mesh"] = df["mesh"].apply(lambda x: x if isinstance(x, list) else [])
    df["publication_types"] = df["publication_types"].apply(lambda x: x if isinstance(x, list) else [])
    df["text"] = df["title"].fillna("") + "\n" + df["abstract"].fillna("")
    return df


def tag_license(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["license"] = df["text"].apply(lambda _: "abstract-only")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Normalize ingested PubMed parquet files")
    parser.add_argument("--in", dest="input_path", type=Path, required=True, help="Input parquet file")
    parser.add_argument("--out", dest="output_path", type=Path, required=True, help="Output parquet file")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO))

    if not args.input_path.exists():
        raise FileNotFoundError(args.input_path)
    LOGGER.info("Loading %s", args.input_path)
    df = pd.read_parquet(args.input_path)
    df = normalize(df)
    df = tag_license(df)
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.output_path, index=False)

    manifest = args.output_path.with_suffix(".json")
    with manifest.open("w", encoding="utf-8") as handle:
        json.dump({"records": len(df)}, handle)

    LOGGER.info("Wrote %d normalized records to %s", len(df), args.output_path)


if __name__ == "__main__":
    main()
