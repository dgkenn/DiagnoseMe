from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from rapidfuzz import fuzz

try:
    import faiss  # type: ignore
except ImportError:  # pragma: no cover
    faiss = None

try:
    import duckdb  # type: ignore
except ImportError:  # pragma: no cover
    duckdb = None

try:  # pragma: no cover - optional dependency at runtime
    from sentence_transformers import SentenceTransformer
except Exception:  # pragma: no cover
    SentenceTransformer = None  # type: ignore

from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import get_settings
from src.data_models import ParsedInput
from src.ddx.knowledge_base import DIAGNOSIS_KEYWORDS, FALLBACK_ARTICLES

LOGGER = logging.getLogger("hybrid_search")


@dataclass
class RetrievedDocument:
    pmid: str
    title: str
    abstract: str
    journal: Optional[str]
    year: Optional[int]
    score: float
    diagnosis: Optional[str]
    mesh: List[str]
    publication_types: List[str]


class HybridSearcher:
    """Hybrid FAISS + lexical search over chest pain corpus."""

    def __init__(
        self,
        metadata_path: Optional[Path] = None,
        faiss_index_path: Optional[Path] = None,
        embedding_path: Optional[Path] = None,
        model_name: Optional[str] = None,
    ) -> None:
        self.settings = get_settings()
        self.metadata_path = metadata_path or self.settings.metadata_path
        self.faiss_index_path = faiss_index_path or self.settings.faiss_index_path
        self.embedding_path = embedding_path or self.settings.embedding_path
        self.model_name = model_name or self.settings.model_name

        self.metadata = self._load_metadata()
        self.texts = (self.metadata["title"].fillna("") + "\n" + self.metadata["abstract"].fillna("")).tolist()
        self._load_embeddings()
        self._init_lexical()
        self._init_encoder()

    def _load_metadata(self) -> pd.DataFrame:
        if self.metadata_path.exists():
            LOGGER.info("Loading metadata from %s", self.metadata_path)
            df = pd.read_parquet(self.metadata_path)
        else:
            LOGGER.warning("Metadata parquet missing; falling back to bundled seed corpus")
            df = pd.DataFrame(FALLBACK_ARTICLES)
        for column in ("mesh", "publication_types"):
            if column in df.columns:
                df[column] = df[column].apply(lambda x: x if isinstance(x, list) else [])
            else:
                df[column] = [[] for _ in range(len(df))]
        if "diagnosis" not in df.columns:
            df["diagnosis"] = df["mesh"].apply(self._infer_diagnosis_from_mesh)
        return df

    def _load_embeddings(self) -> None:
        self.embeddings: Optional[np.ndarray] = None
        self.faiss_index = None
        if self.embedding_path.exists():
            LOGGER.info("Loading embeddings from %s", self.embedding_path)
            self.embeddings = np.load(self.embedding_path)
        if faiss and self.faiss_index_path.exists():
            LOGGER.info("Loading FAISS index from %s", self.faiss_index_path)
            self.faiss_index = faiss.read_index(str(self.faiss_index_path))
        elif faiss and self.embeddings is not None:
            LOGGER.info("Building in-memory FAISS index from embeddings")
            index = faiss.IndexFlatIP(self.embeddings.shape[1])
            faiss.normalize_L2(self.embeddings)
            index.add(self.embeddings)
            self.faiss_index = index

    def _init_lexical(self) -> None:
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
        self.tfidf_matrix = self.vectorizer.fit_transform(self.texts)

        self.duck_conn = None
        if duckdb is None:
            return
        try:
            conn = duckdb.connect(database=":memory:")
            conn.execute("INSTALL fts;")
            conn.execute("LOAD fts;")
            conn.register("metadata_df", self.metadata)
            conn.execute(
                """
                CREATE TABLE docs AS
                SELECT pmid, title, abstract, journal, year FROM metadata_df
                """
            )
            conn.execute("CREATE FULLTEXT INDEX docs_idx ON docs(title, abstract)")
            self.duck_conn = conn
        except Exception as exc:  # pragma: no cover
            LOGGER.warning("Failed to initialize DuckDB FTS; using TF-IDF fallback (%s)", exc)
            if conn:
                conn.close()
            self.duck_conn = None

    def _init_encoder(self) -> None:
        self.encoder = None
        if SentenceTransformer is None:
            LOGGER.warning("sentence-transformers unavailable; vector search degraded")
            return
        try:
            self.encoder = SentenceTransformer(self.model_name)
        except Exception as exc:  # pragma: no cover
            LOGGER.warning("Failed to load sentence-transformer %s (%s); using lexical only", self.model_name, exc)
            self.encoder = None

    @staticmethod
    def _infer_diagnosis_from_mesh(mesh_terms: List[str]) -> Optional[str]:
        lower_terms = {term.lower() for term in mesh_terms}
        for dx, keywords in DIAGNOSIS_KEYWORDS.items():
            if any(keyword.lower() in lower_terms for keyword in keywords):
                return dx
        return None

    def compose_summary(self, parsed: ParsedInput) -> str:
        parts: List[str] = []
        if parsed.demographics.age:
            age = parsed.demographics.age
            sex = parsed.demographics.sex or "patient"
            parts.append(f"{age}-year-old {sex}")
        else:
            parts.append("Adult patient")
        parts.append("with chest pain")
        if parsed.pain.character:
            parts.append("character: " + ", ".join(parsed.pain.character))
        if parsed.pain.radiation:
            parts.append("radiation: " + ", ".join(parsed.pain.radiation))
        if parsed.pain.exertional:
            parts.append("exertional")
        if parsed.pain.positional:
            parts.append(f"positional {parsed.pain.positional}")
        assoc = []
        if parsed.associated.dyspnea:
            assoc.append("dyspnea")
        if parsed.associated.diaphoresis:
            assoc.append("diaphoresis")
        if parsed.associated.syncope:
            assoc.append("syncope")
        if parsed.associated.cough:
            assoc.append("cough")
        if parsed.associated.fever:
            assoc.append("fever")
        if assoc:
            parts.append("associated: " + ", ".join(assoc))
        risk = []
        for field, present in parsed.risk_factors.model_dump().items():
            if present:
                risk.append(field)
        if risk:
            parts.append("risk factors: " + ", ".join(risk))
        if parsed.tests.ecg:
            parts.append(f"ECG: {parsed.tests.ecg}")
        labs = parsed.tests.labs
        for name, value in labs.model_dump(exclude_none=True).items():
            parts.append(f"{name}: {value}")
        for imp in parsed.tests.imaging:
            parts.append(f"Imaging {imp.modality}: {imp.impression}")
        return ". ".join(parts)

    def _vector_search(self, summary: str, k: int) -> Dict[int, float]:
        if self.encoder is None:
            return {}
        query_vec = self.encoder.encode([summary], convert_to_numpy=True, normalize_embeddings=True)
        if self.faiss_index is not None:
            scores, indices = self.faiss_index.search(query_vec, min(k, len(self.texts)))
            return {int(idx): float(score) for idx, score in zip(indices[0], scores[0]) if idx >= 0}
        if self.embeddings is not None:
            faiss.normalize_L2(query_vec)
            sims = np.dot(self.embeddings, query_vec.T).flatten()
            top_indices = np.argsort(sims)[::-1][:k]
            return {int(idx): float(sims[idx]) for idx in top_indices}
        return {}

    def _lexical_search(self, summary: str, k: int) -> Dict[int, float]:
        scores: Dict[int, float] = {}
        if self.duck_conn is not None:
            try:
                rows = self.duck_conn.execute(
                    "SELECT pmid, bm25(docs_idx, ?) AS score FROM docs WHERE docs MATCH ? ORDER BY score LIMIT ?",
                    [summary, summary, k],
                ).fetchall()
                pmid_to_idx = {pmid: idx for idx, pmid in enumerate(self.metadata["pmid"].astype(str).tolist())}
                for pmid, score in rows:
                    idx = pmid_to_idx.get(str(pmid))
                    if idx is not None:
                        scores[idx] = float(score)
                if scores:
                    return scores
            except Exception as exc:  # pragma: no cover
                LOGGER.warning("DuckDB BM25 query failed (%s); falling back to TF-IDF", exc)
        tfidf_vec = self.vectorizer.transform([summary])
        sims = self.tfidf_matrix @ tfidf_vec.T
        sims = np.asarray(sims.todense()).flatten()
        top_indices = np.argsort(sims)[::-1][:k]
        for idx in top_indices:
            scores[int(idx)] = float(sims[idx])
        return scores

    def search(self, parsed: ParsedInput, top_k: Optional[int] = None) -> List[RetrievedDocument]:
        top_k = top_k or self.settings.retrieval_top_k
        summary = self.compose_summary(parsed)
        vec_scores = self._vector_search(summary, top_k)
        lex_scores = self._lexical_search(summary, top_k)

        combined: Dict[int, float] = {}
        for idx, score in lex_scores.items():
            combined[idx] = combined.get(idx, 0.0) + score
        for idx, score in vec_scores.items():
            combined[idx] = combined.get(idx, 0.0) + score

        # Add fuzzy title matching as final boost for clarity when lexical is empty
        if not combined:
            for idx, text in enumerate(self.texts):
                combined[idx] = fuzz.token_set_ratio(summary, text) / 100.0

        ranked_indices = sorted(combined.items(), key=lambda item: item[1], reverse=True)[:top_k]
        results: List[RetrievedDocument] = []
        for idx, score in ranked_indices:
            row = self.metadata.iloc[idx]
            results.append(
                RetrievedDocument(
                    pmid=str(row.get("pmid")),
                    title=row.get("title", ""),
                    abstract=row.get("abstract", ""),
                    journal=row.get("journal"),
                    year=int(row.get("year")) if row.get("year") else None,
                    score=float(score),
                    diagnosis=row.get("diagnosis"),
                    mesh=list(row.get("mesh", [])),
                    publication_types=list(row.get("publication_types", [])),
                )
            )
        return results


def get_searcher() -> HybridSearcher:
    return HybridSearcher()
