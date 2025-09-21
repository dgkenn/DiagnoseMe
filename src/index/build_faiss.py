from __future__ import annotations

import argparse
import logging
from pathlib import Path

import faiss
import numpy as np

LOGGER = logging.getLogger("build_faiss")


def build_index(embeddings: np.ndarray, index_type: str = "flat") -> faiss.Index:
    dim = embeddings.shape[1]
    if index_type == "flat":
        index = faiss.IndexFlatIP(dim)
    elif index_type == "hnsw":
        index = faiss.IndexHNSWFlat(dim, 32)
        index.hnsw.efConstruction = 200
        index.hnsw.efSearch = 64
    else:
        raise ValueError(f"Unsupported index_type: {index_type}")
    faiss.normalize_L2(embeddings)
    index.add(embeddings)
    return index


def main() -> None:
    parser = argparse.ArgumentParser(description="Build FAISS index for DiagnoseME corpus")
    parser.add_argument("--embed", dest="embedding_path", type=Path, required=True, help="Input .npy embeddings")
    parser.add_argument("--out", dest="index_path", type=Path, required=True, help="Output FAISS index path")
    parser.add_argument("--index-type", choices=["flat", "hnsw"], default="hnsw")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO))

    LOGGER.info("Loading embeddings from %s", args.embedding_path)
    embeddings = np.load(args.embedding_path)
    if embeddings.ndim != 2:
        raise ValueError("Embeddings must be 2-D")

    LOGGER.info("Building %s index for %d vectors", args.index_type.upper(), embeddings.shape[0])
    index = build_index(embeddings, index_type=args.index_type)

    index_path = args.index_path
    if index_path.is_dir() or not index_path.suffix:
        index_path.mkdir(parents=True, exist_ok=True)
        index_path = index_path / "index.faiss"
    else:
        index_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_path))
    LOGGER.info("Wrote index to %s", index_path)


if __name__ == "__main__":
    main()


