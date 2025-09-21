#!/usr/bin/env python3
"""
Simple corpus processor for Phase CP-1
Processes the focused corpus into the expected metadata format without embeddings
"""

import os
import sys
import logging
import pandas as pd
from pathlib import Path

# Add src to path
sys.path.append('.')

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def process_corpus():
    """Process focused corpus into metadata format"""
    logger.info("Processing focused corpus for Phase CP-1...")

    # Load focused corpus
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
        'mesh': df['mesh_terms'].apply(lambda x: x if isinstance(x, list) else []),
        'query_category': df['query_category'],
        'query_priority': df['query_priority'],
        'text_content': df['text_content'].fillna('')
    })

    # Add diagnosis inference from categories
    category_to_diagnosis = {
        'cardiac': 'Acute Coronary Syndrome / MI',
        'vascular': 'Aortic Dissection',
        'pulmonary': 'Pulmonary Embolism',
        'gi': 'GERD/Esophagitis',
        'msk': 'Costochondritis/MSK chest wall pain',
        'psychiatric': 'Anxiety/Panic',
        'general': 'Acute Coronary Syndrome / MI'  # Default for general chest pain
    }

    metadata['diagnosis'] = metadata['query_category'].map(category_to_diagnosis).fillna('Unknown')

    # Add empty publication_types column for compatibility
    metadata['publication_types'] = [[] for _ in range(len(metadata))]

    # Ensure required directories exist
    os.makedirs("data/index", exist_ok=True)

    # Save metadata
    metadata_path = Path("data/index/metadata.parquet")
    metadata.to_parquet(metadata_path, compression='snappy', index=False)
    logger.info(f"Saved metadata to {metadata_path}")

    # Print summary
    logger.info(f"Processed {len(metadata)} articles")
    logger.info("Corpus composition:")
    summary = metadata.groupby(['query_category', 'query_priority']).size().reset_index(name='count')
    for _, row in summary.iterrows():
        logger.info(f"  {row['query_category']} ({row['query_priority']}): {row['count']} articles")

    # Print diagnosis distribution
    dx_counts = metadata['diagnosis'].value_counts()
    logger.info("Diagnosis distribution:")
    for dx, count in dx_counts.items():
        logger.info(f"  {dx}: {count} articles")

    logger.info("Corpus processing complete!")

if __name__ == "__main__":
    process_corpus()