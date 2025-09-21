#!/usr/bin/env python3
"""
Build search indices from the focused corpus for Phase CP-1
- Process focused corpus into metadata format
- Generate embeddings with E5-large-v2
- Build FAISS index for vector search
- Setup hybrid retrieval system
"""

import os
import sys
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Dict, Any
import faiss

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.config import get_settings
from src.ddx.knowledge_base import DIAGNOSIS_KEYWORDS

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SearchIndexBuilder:
    """Build hybrid search indices from focused corpus"""

    def __init__(self):
        self.settings = get_settings()
        self.model = None
        if SentenceTransformer:
            logger.info(f"Loading embedding model: {self.settings.model_name}")
            self.model = SentenceTransformer(self.settings.model_name)
        else:
            logger.warning("sentence-transformers not available")

    def load_focused_corpus(self) -> pd.DataFrame:
        """Load the focused corpus and transform to metadata format"""
        corpus_path = Path("data/parquet/focused_corpus.parquet")
        if not corpus_path.exists():
            raise FileNotFoundError(f"Focused corpus not found at {corpus_path}")

        logger.info(f"Loading focused corpus from {corpus_path}")
        df = pd.read_parquet(corpus_path)

        # Transform to expected metadata format
        metadata = pd.DataFrame({
            'pmid': df['pmid'].astype(str),
            'title': df['title'].fillna(''),
            'abstract': df['abstract'].fillna(''),
            'journal': df['journal'].fillna(''),
            'year': df['year'].fillna(2020).astype(int),
            'mesh_terms': df['mesh_terms'].apply(lambda x: x if isinstance(x, list) else []),
            'query_category': df['query_category'],
            'query_priority': df['query_priority'],
            'text_content': df['text_content'].fillna('')
        })

        # Rename for compatibility
        metadata = metadata.rename(columns={'mesh_terms': 'mesh'})

        # Add diagnosis inference from MeSH terms
        metadata['diagnosis'] = metadata['mesh'].apply(self._infer_diagnosis_from_mesh)

        # Add empty publication_types column for compatibility
        metadata['publication_types'] = [[] for _ in range(len(metadata))]

        logger.info(f"Processed {len(metadata)} articles")
        return metadata

    def _infer_diagnosis_from_mesh(self, mesh_terms: List[str]) -> str:
        """Infer primary diagnosis from MeSH terms"""
        if not mesh_terms:
            return "Unknown"

        lower_terms = {term.lower() for term in mesh_terms}

        # Check for specific diagnosis keywords
        for dx, keywords in DIAGNOSIS_KEYWORDS.items():
            if any(keyword.lower() in lower_terms for keyword in keywords):
                return dx

        # Fallback to first MeSH term if no specific match
        return mesh_terms[0] if mesh_terms else "Unknown"

    def generate_embeddings(self, metadata: pd.DataFrame) -> np.ndarray:
        """Generate embeddings for titles and abstracts"""
        if not self.model:
            logger.error("No embedding model available")
            return np.array([])

        # Combine title and abstract for embedding
        texts = []
        for _, row in metadata.iterrows():
            text = f"{row['title']}\n{row['abstract']}".strip()
            texts.append(text)

        logger.info(f"Generating embeddings for {len(texts)} texts...")

        # Generate embeddings in batches
        embeddings = []
        batch_size = self.settings.embedding_batch_size

        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            batch_embeddings = self.model.encode(
                batch_texts,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=True
            )
            embeddings.append(batch_embeddings)
            logger.info(f"Processed batch {i//batch_size + 1}/{(len(texts) + batch_size - 1)//batch_size}")

        # Concatenate all embeddings
        embeddings = np.vstack(embeddings)
        logger.info(f"Generated embeddings shape: {embeddings.shape}")

        return embeddings

    def build_faiss_index(self, embeddings: np.ndarray) -> faiss.IndexFlatIP:
        """Build FAISS index for vector search"""
        if embeddings.size == 0:
            logger.error("No embeddings provided")
            return None

        logger.info("Building FAISS index...")

        # Create inner product index (cosine similarity with normalized vectors)
        dimension = embeddings.shape[1]
        index = faiss.IndexFlatIP(dimension)

        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(embeddings)

        # Add embeddings to index
        index.add(embeddings)

        logger.info(f"FAISS index built with {index.ntotal} vectors")
        return index

    def save_indices(self, metadata: pd.DataFrame, embeddings: np.ndarray, faiss_index: faiss.IndexFlatIP):
        """Save all search indices to disk"""
        logger.info("Saving search indices...")

        # Ensure directories exist
        self.settings.ensure_dirs()

        # Save metadata
        metadata_path = self.settings.metadata_path
        metadata.to_parquet(metadata_path, compression='snappy', index=False)
        logger.info(f"Saved metadata to {metadata_path}")

        # Save embeddings
        if embeddings.size > 0:
            embedding_path = self.settings.embedding_path
            np.save(embedding_path, embeddings)
            logger.info(f"Saved embeddings to {embedding_path}")

        # Save FAISS index
        if faiss_index:
            faiss_path = self.settings.faiss_index_path
            faiss.write_index(faiss_index, str(faiss_path))
            logger.info(f"Saved FAISS index to {faiss_path}")

    def build_all_indices(self):
        """Build complete search infrastructure"""
        logger.info("Building search indices for Phase CP-1...")

        # Load and process corpus
        metadata = self.load_focused_corpus()

        # Generate embeddings
        embeddings = self.generate_embeddings(metadata)

        # Build FAISS index
        faiss_index = self.build_faiss_index(embeddings)

        # Save everything
        self.save_indices(metadata, embeddings, faiss_index)

        # Print summary
        logger.info("Search index build complete!")
        logger.info(f"Articles indexed: {len(metadata)}")
        logger.info(f"Embedding dimension: {embeddings.shape[1] if embeddings.size > 0 else 'N/A'}")

        # Print composition summary
        if 'query_category' in metadata.columns:
            summary = metadata.groupby(['query_category', 'query_priority']).size().reset_index(name='count')
            logger.info("Index composition:")
            for _, row in summary.iterrows():
                logger.info(f"  {row['query_category']} ({row['query_priority']}): {row['count']} articles")

        # Print diagnosis distribution
        if 'diagnosis' in metadata.columns:
            dx_counts = metadata['diagnosis'].value_counts().head(10)
            logger.info("Top diagnoses in index:")
            for dx, count in dx_counts.items():
                logger.info(f"  {dx}: {count} articles")

def main():
    """Main entry point"""
    builder = SearchIndexBuilder()
    builder.build_all_indices()

if __name__ == "__main__":
    main()