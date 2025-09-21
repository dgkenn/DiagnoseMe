from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application configuration flags and resource locations."""

    public_mode: bool = Field(default=True, alias="PUBLIC_MODE")
    data_dir: Path = Field(default=Path("data"), alias="DATA_DIR")
    parquet_dir: Path = Field(default=Path("data/parquet"), alias="PARQUET_DIR")
    index_dir: Path = Field(default=Path("data/index"), alias="INDEX_DIR")
    faiss_index_path: Path = Field(default=Path("data/index/faiss/index.faiss"), alias="FAISS_INDEX_PATH")
    embedding_path: Path = Field(default=Path("data/index/embeddings.npy"), alias="EMBEDDING_PATH")
    metadata_path: Path = Field(default=Path("data/index/metadata.parquet"), alias="METADATA_PATH")
    seed_queries_path: Path = Field(default=Path("data/seeds/queries.txt"), alias="SEED_QUERIES_PATH")

    model_name: str = Field(default="intfloat/e5-large-v2", alias="MODEL_NAME")
    embedding_batch_size: int = Field(default=64, alias="EMBED_BATCH_SIZE")
    retrieval_top_k: int = Field(default=50, alias="RETRIEVAL_TOP_K")
    hybrid_bm25_k: int = Field(default=200, alias="HYBRID_BM25_K")
    return_top_n: int = Field(default=5, alias="RETURN_TOP_N")
    red_flag_floor: float = Field(default=0.35, alias="RED_FLAG_FLOOR")

    clarification_confidence_floor: float = Field(default=0.6, alias="CLARIFY_CONFIDENCE_FLOOR")
    clarification_delta_floor: float = Field(default=0.15, alias="CLARIFY_DELTA_FLOOR")
    clarification_max_rounds: int = Field(default=3, alias="CLARIFY_MAX_ROUNDS")

    allowed_diagnoses: List[str] = Field(
        default=(
            "Acute Coronary Syndrome / MI",
            "Unstable Angina",
            "Aortic Dissection",
            "Pulmonary Embolism",
            "Tension Pneumothorax",
            "Pericarditis/Myopericarditis",
            "Esophageal Rupture (Boerhaave)",
            "Pneumonia",
            "Costochondritis/MSK chest wall pain",
            "GERD/Esophagitis",
            "Anxiety/Panic",
            "Pericardial Tamponade",
            "Heart Failure Exacerbation",
        ),
        alias="ALLOWED_DIAGNOSES",
    )

    class Config:
        env_file = ".env"
        env_prefix = ""
        case_sensitive = False

    def ensure_dirs(self) -> None:
        for path in (self.data_dir, self.parquet_dir, self.index_dir, self.faiss_index_path.parent):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    return settings


settings = get_settings()
