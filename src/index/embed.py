from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from src.config import get_settings

LOGGER = logging.getLogger("embed")


def load_model(model_name: str) -> SentenceTransformer:
    model = SentenceTransformer(model_name)
    try:
        model = model.half()
    except AttributeError:
        pass
    return model


def embed_texts(model: SentenceTransformer, texts, batch_size: int) -> np.ndarray:
    embeddings = []
    for start in tqdm(range(0, len(texts), batch_size), desc="Embedding", unit="batch"):
        batch_texts = texts[start : start + batch_size]
        emb = model.encode(batch_texts, batch_size=len(batch_texts), convert_to_numpy=True, normalize_embeddings=True)
        embeddings.append(emb)
    if not embeddings:
        return np.empty((0, model.get_sentence_embedding_dimension()), dtype="float32")
    return np.vstack(embeddings).astype("float32")


def main() -> None:
    parser = argparse.ArgumentParser(description="Embed chest-pain corpus with sentence-transformers")
    parser.add_argument("--in", dest="input_path", type=Path, required=True, help="Normalized parquet input")
    parser.add_argument("--out", dest="embedding_path", type=Path, required=True, help="Output .npy embeddings path")
    parser.add_argument("--metadata-out", dest="metadata_out", type=Path, default=None, help="Optional metadata parquet output")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO))
    settings = get_settings()
    model_name = args.model or settings.model_name
    batch_size = args.batch_size or settings.embedding_batch_size

    LOGGER.info("Loading corpus from %s", args.input_path)
    df = pd.read_parquet(args.input_path)
    texts = (df["title"].fillna("") + "\n" + df["abstract"].fillna("")).tolist()

    LOGGER.info("Loading sentence-transformer %s", model_name)
    model = load_model(model_name)

    embeddings = embed_texts(model, texts, batch_size=batch_size)
    args.embedding_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.embedding_path, embeddings)
    LOGGER.info("Saved embeddings to %s", args.embedding_path)

    metadata_out = args.metadata_out or settings.metadata_path
    metadata_out.parent.mkdir(parents=True, exist_ok=True)
    df[["pmid", "title", "year", "mesh", "query", "journal", "publication_types", "license"]].to_parquet(metadata_out, index=False)
    LOGGER.info("Saved metadata to %s", metadata_out)


if __name__ == "__main__":
    main()
