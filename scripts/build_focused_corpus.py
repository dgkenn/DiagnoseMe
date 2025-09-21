#!/usr/bin/env python3
"""
Build a focused chest pain corpus from PubMed for Phase CP-1
Target: 5,000-10,000 high-quality abstracts
"""

import os
import sys
import time
import requests
import xml.etree.ElementTree as ET
from typing import List, Dict, Any, Optional
import pandas as pd
import logging
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FocusedCorpusBuilder:
    """Build a focused chest pain corpus from PubMed"""

    def __init__(self):
        self.base_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
        self.email = "research@example.com"  # Required by NCBI
        self.api_key = None  # Optional API key for higher rate limits
        self.delay = 0.34  # Required delay between requests (3 per second max)

    def build_focused_queries(self) -> List[Dict[str, Any]]:
        """Build focused queries for chest pain differential diagnosis"""
        queries = [
            # High-impact cardiac conditions
            {
                "query": "((myocardial infarction[MeSH] OR STEMI OR NSTEMI) AND chest pain) AND (diagnosis OR management OR guideline)",
                "max_articles": 800,
                "priority": "high",
                "category": "cardiac"
            },
            {
                "query": "(acute coronary syndrome[MeSH] AND chest pain) AND (emergency OR diagnosis)",
                "max_articles": 600,
                "priority": "high",
                "category": "cardiac"
            },
            {
                "query": "(unstable angina[MeSH] AND chest pain) AND (risk stratification OR diagnosis)",
                "max_articles": 400,
                "priority": "high",
                "category": "cardiac"
            },

            # Critical non-cardiac conditions
            {
                "query": "(aortic dissection[MeSH] AND chest pain) AND (imaging OR diagnosis OR emergency)",
                "max_articles": 400,
                "priority": "high",
                "category": "vascular"
            },
            {
                "query": "(pulmonary embolism[MeSH] AND chest pain) AND (diagnosis OR CT angiography OR D-dimer)",
                "max_articles": 500,
                "priority": "high",
                "category": "pulmonary"
            },
            {
                "query": "(pneumothorax[MeSH] AND chest pain) AND (diagnosis OR emergency)",
                "max_articles": 300,
                "priority": "high",
                "category": "pulmonary"
            },
            {
                "query": "(pericarditis[MeSH] AND chest pain) AND (ECG OR diagnosis)",
                "max_articles": 400,
                "priority": "medium",
                "category": "cardiac"
            },
            {
                "query": "(cardiac tamponade[MeSH] AND chest pain) AND (emergency OR echocardiography)",
                "max_articles": 200,
                "priority": "high",
                "category": "cardiac"
            },

            # Common non-life-threatening conditions
            {
                "query": "(gastroesophageal reflux[MeSH] AND chest pain) AND (diagnosis OR differential)",
                "max_articles": 400,
                "priority": "medium",
                "category": "gi"
            },
            {
                "query": "(costochondritis OR chest wall pain) AND (musculoskeletal OR diagnosis)",
                "max_articles": 300,
                "priority": "medium",
                "category": "msk"
            },
            {
                "query": "(anxiety disorders[MeSH] AND chest pain) AND (panic disorder OR differential diagnosis)",
                "max_articles": 300,
                "priority": "medium",
                "category": "psychiatric"
            },
            {
                "query": "(pneumonia[MeSH] AND chest pain) AND (community acquired OR diagnosis)",
                "max_articles": 400,
                "priority": "medium",
                "category": "pulmonary"
            },

            # General chest pain and differential diagnosis
            {
                "query": "chest pain[MeSH] AND (differential diagnosis OR emergency department)",
                "max_articles": 600,
                "priority": "medium",
                "category": "general"
            },
            {
                "query": "(chest pain AND emergency department) AND (triage OR decision rule)",
                "max_articles": 400,
                "priority": "medium",
                "category": "general"
            },

            # Special populations and presentations
            {
                "query": "(chest pain AND women) AND (atypical presentation OR gender differences)",
                "max_articles": 300,
                "priority": "medium",
                "category": "special_pop"
            },
            {
                "query": "(chest pain AND elderly) AND (atypical OR silent myocardial infarction)",
                "max_articles": 300,
                "priority": "medium",
                "category": "special_pop"
            },
            {
                "query": "(chest pain AND diabetes) AND (silent ischemia OR atypical presentation)",
                "max_articles": 200,
                "priority": "medium",
                "category": "special_pop"
            }
        ]

        # Add publication date and type filters
        for query in queries:
            base_query = query["query"]
            # Focus on recent, high-quality publications
            query["query"] = f"({base_query}) AND (\"2010\"[Date - Publication] : \"2024\"[Date - Publication]) AND (humans[MeSH Terms])"

        return queries

    def search_pubmed(self, query: str, max_results: int = 500) -> List[str]:
        """Search PubMed and return list of PMIDs"""
        logger.info(f"Searching PubMed: {query[:100]}...")

        # Step 1: Search for PMIDs
        search_url = f"{self.base_url}esearch.fcgi"
        params = {
            "db": "pubmed",
            "term": query,
            "retmax": max_results,
            "retmode": "xml",
            "sort": "relevance",
            "email": self.email
        }

        if self.api_key:
            params["api_key"] = self.api_key

        try:
            response = requests.get(search_url, params=params, timeout=30)
            response.raise_for_status()

            # Parse XML response
            root = ET.fromstring(response.content)
            pmids = [pmid.text for pmid in root.findall(".//Id")]

            logger.info(f"Found {len(pmids)} articles")
            time.sleep(self.delay)  # Rate limiting
            return pmids

        except Exception as e:
            logger.error(f"PubMed search failed: {e}")
            return []

    def fetch_article_details(self, pmids: List[str]) -> List[Dict[str, Any]]:
        """Fetch detailed article information for PMIDs"""
        if not pmids:
            return []

        logger.info(f"Fetching details for {len(pmids)} articles...")

        # Batch PMIDs (PubMed allows up to 200 at once)
        batch_size = 200
        articles = []

        for i in range(0, len(pmids), batch_size):
            batch_pmids = pmids[i:i + batch_size]
            pmid_list = ",".join(batch_pmids)

            fetch_url = f"{self.base_url}efetch.fcgi"
            params = {
                "db": "pubmed",
                "id": pmid_list,
                "retmode": "xml",
                "email": self.email
            }

            if self.api_key:
                params["api_key"] = self.api_key

            try:
                response = requests.get(fetch_url, params=params, timeout=60)
                response.raise_for_status()

                # Parse XML response
                root = ET.fromstring(response.content)
                batch_articles = self._parse_pubmed_xml(root)
                articles.extend(batch_articles)

                logger.info(f"Fetched batch {i//batch_size + 1}: {len(batch_articles)} articles")
                time.sleep(self.delay)  # Rate limiting

            except Exception as e:
                logger.error(f"Failed to fetch batch {i//batch_size + 1}: {e}")
                continue

        return articles

    def _parse_pubmed_xml(self, root: ET.Element) -> List[Dict[str, Any]]:
        """Parse PubMed XML response into structured data"""
        articles = []

        for article_elem in root.findall(".//PubmedArticle"):
            try:
                # Extract PMID
                pmid_elem = article_elem.find(".//PMID")
                pmid = pmid_elem.text if pmid_elem is not None else ""

                # Extract title
                title_elem = article_elem.find(".//ArticleTitle")
                title = title_elem.text if title_elem is not None else ""

                # Extract abstract
                abstract_parts = []
                for abstract_elem in article_elem.findall(".//AbstractText"):
                    if abstract_elem.text:
                        # Handle structured abstracts
                        label = abstract_elem.get("Label", "")
                        text = abstract_elem.text
                        if label:
                            abstract_parts.append(f"{label}: {text}")
                        else:
                            abstract_parts.append(text)

                abstract = " ".join(abstract_parts) if abstract_parts else ""

                # Extract publication year
                year_elem = article_elem.find(".//PubDate/Year")
                year = int(year_elem.text) if year_elem is not None and year_elem.text else None

                # Extract journal
                journal_elem = article_elem.find(".//Journal/Title")
                journal = journal_elem.text if journal_elem is not None else ""

                # Extract MeSH terms
                mesh_terms = []
                for mesh_elem in article_elem.findall(".//MeshHeading/DescriptorName"):
                    if mesh_elem.text:
                        mesh_terms.append(mesh_elem.text)

                # Skip articles without abstract or title
                if not title and not abstract:
                    continue

                article = {
                    "pmid": pmid,
                    "title": title.strip(),
                    "abstract": abstract.strip(),
                    "year": year,
                    "journal": journal.strip(),
                    "mesh_terms": mesh_terms,
                    "text_content": f"{title} {abstract}".strip()
                }

                articles.append(article)

            except Exception as e:
                logger.warning(f"Failed to parse article: {e}")
                continue

        return articles

    def build_corpus(self, output_file: str = "data/parquet/focused_corpus.parquet") -> None:
        """Build the complete focused corpus"""
        logger.info("Building focused chest pain corpus...")

        queries = self.build_focused_queries()
        all_articles = []
        seen_pmids = set()

        total_target = sum(q["max_articles"] for q in queries)
        logger.info(f"Target corpus size: {total_target} articles")

        for i, query_info in enumerate(queries, 1):
            logger.info(f"Query {i}/{len(queries)}: {query_info['category']} ({query_info['priority']} priority)")

            pmids = self.search_pubmed(query_info["query"], query_info["max_articles"])

            # Filter out already seen PMIDs
            new_pmids = [pmid for pmid in pmids if pmid not in seen_pmids]
            seen_pmids.update(new_pmids)

            if new_pmids:
                articles = self.fetch_article_details(new_pmids)

                # Add metadata
                for article in articles:
                    article["query_category"] = query_info["category"]
                    article["query_priority"] = query_info["priority"]
                    article["query_index"] = i

                all_articles.extend(articles)
                logger.info(f"Added {len(articles)} new articles (total: {len(all_articles)})")

            # Progress update
            logger.info(f"Progress: {len(all_articles)}/{total_target} articles ({len(all_articles)/total_target*100:.1f}%)")

        # Save to parquet
        if all_articles:
            df = pd.DataFrame(all_articles)

            # Ensure output directory exists
            os.makedirs(os.path.dirname(output_file), exist_ok=True)

            # Save with compression
            df.to_parquet(output_file, compression="snappy", index=False)

            logger.info(f"Corpus built successfully!")
            logger.info(f"Total articles: {len(all_articles)}")
            logger.info(f"Unique PMIDs: {len(seen_pmids)}")
            logger.info(f"Saved to: {output_file}")

            # Print summary by category
            summary = df.groupby(['query_category', 'query_priority']).size().reset_index(name='count')
            logger.info("Corpus composition:")
            for _, row in summary.iterrows():
                logger.info(f"  {row['query_category']} ({row['query_priority']}): {row['count']} articles")

        else:
            logger.error("No articles retrieved!")

def main():
    """Main entry point"""
    builder = FocusedCorpusBuilder()

    # Check for API key
    api_key = os.environ.get("NCBI_API_KEY")
    if api_key:
        builder.api_key = api_key
        builder.delay = 0.11  # Can go faster with API key (10 requests/second)
        logger.info("Using NCBI API key for faster access")
    else:
        logger.info("No API key found. Using standard rate limits (3 requests/second)")

    builder.build_corpus()

if __name__ == "__main__":
    main()