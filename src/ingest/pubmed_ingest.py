from __future__ import annotations

import argparse
import json
import logging
import re
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import pandas as pd
import requests
from tenacity import retry, stop_after_attempt, wait_exponential_jitter
from tqdm import tqdm

ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
LOGGER = logging.getLogger("pubmed_ingest")


@retry(stop_after_attempt(5), wait=wait_exponential_jitter(initial=1, max=10))
def _call_eutils(url: str, params: Dict[str, str]) -> requests.Response:
    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()
    return response


def esearch_pmids(query: str, since: int, retmax: int = 200) -> List[str]:
    params = {
        "db": "pubmed",
        "term": f"({query}) AND (\"{since}\"[DP] : \"3000\"[DP])",
        "retmode": "json",
        "retmax": str(retmax),
    }
    response = _call_eutils(ESEARCH_URL, params)
    payload = response.json()
    return payload.get("esearchresult", {}).get("idlist", [])


def batched(iterable: Iterable[str], batch_size: int) -> Iterable[List[str]]:
    batch: List[str] = []
    for item in iterable:
        batch.append(item)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def _to_mesh_list(raw_mesh: Optional[Iterable]) -> List[str]:
    mesh_terms: List[str] = []
    if not raw_mesh:
        return mesh_terms
    for entry in raw_mesh:
        if isinstance(entry, str):
            mesh_terms.append(entry)
        elif isinstance(entry, dict):
            descriptor = entry.get("descriptorname")
            if isinstance(descriptor, dict):
                text = descriptor.get("text")
                if text:
                    mesh_terms.append(text)
            else:
                text = entry.get("text")
                if text:
                    mesh_terms.append(text)
    return mesh_terms


def _extract_year(pubdate: Optional[Dict]) -> Optional[int]:
    if not pubdate:
        return None
    if isinstance(pubdate, dict):
        year = pubdate.get("year")
        if year and year.isdigit():
            return int(year)
        medlinedate = pubdate.get("medlinedate")
        if isinstance(medlinedate, str):
            match = re.search(r"(19|20)\d{2}", medlinedate)
            if match:
                return int(match.group(0))
    if isinstance(pubdate, str):
        match = re.search(r"(19|20)\d{2}", pubdate)
        if match:
            return int(match.group(0))
    return None


def efetch_details(pmids: List[str]) -> List[Dict[str, object]]:
    if not pmids:
        return []
    params = {
        "db": "pubmed",
        "id": ",".join(pmids),
        "retmode": "json",
    }
    response = _call_eutils(EFETCH_URL, params)
    data = response.json()
    results_section = data.get("result", {})
    records: List[Dict[str, object]] = []
    for pmid in pmids:
        article = results_section.get(pmid)
        if not article:
            continue
        pubdate = article.get("pubdate")
        record = {
            "pmid": pmid,
            "title": article.get("title"),
            "abstract": article.get("abstract"),
            "journal": article.get("fulljournalname"),
            "year": _extract_year(pubdate),
            "mesh": _to_mesh_list(article.get("meshheadinglist")),
            "publication_types": article.get("publicationtype", []),
            "authors": [a.get("name") for a in article.get("authors", []) if isinstance(a, dict) and a.get("name")],
            "source": "pubmed",
        }
        records.append(record)
    return records


def _resolve_output_paths(out: Path) -> tuple[Path, Path]:
    if out.suffix:
        out.parent.mkdir(parents=True, exist_ok=True)
        parquet_path = out if out.suffix == ".parquet" else out.with_suffix(".parquet")
        jsonl_path = parquet_path.with_suffix(".jsonl")
    else:
        out.mkdir(parents=True, exist_ok=True)
        parquet_path = out / "raw_pubmed.parquet"
        jsonl_path = out / "raw_pubmed.jsonl"
    return parquet_path, jsonl_path


def ingest_queries(queries: List[str], out: Path, since: int = 2000, max_per_query: int = 500) -> pd.DataFrame:
    all_records: List[Dict[str, object]] = []
    for query in tqdm(queries, desc="Queries", unit="query"):
        LOGGER.info("Querying PubMed: %s", query)
        pmids = esearch_pmids(query, since=since, retmax=max_per_query)
        if not pmids:
            LOGGER.warning("No PMIDs for query '%s'", query)
            continue
        LOGGER.info("Fetched %d PMIDs", len(pmids))
        # Progress over efetch batches
        batches = list(batched(pmids, 50))
        for batch in tqdm(batches, desc="EFetch", unit="batch"):
            time.sleep(0.34)
            details = efetch_details(batch)
            for record in details:
                record["query"] = query
            all_records.extend(details)
    if not all_records:
        LOGGER.warning("No records ingested; exiting.")
        return pd.DataFrame()
    df = pd.DataFrame(all_records).drop_duplicates(subset=["pmid"])
    parquet_path, jsonl_path = _resolve_output_paths(out)
    df.to_parquet(parquet_path, index=False)
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for row in df.to_dict(orient="records"):
            handle.write(json.dumps(row) + "\n")
    LOGGER.info("Saved %d records to %s", len(df), parquet_path)
    return df


def read_queries(path: Path) -> List[str]:
    if not path.exists():
        raise FileNotFoundError(f"Query file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return [line.strip() for line in handle if line.strip() and not line.startswith("#")]


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest PubMed abstracts for adult chest pain DDx")
    parser.add_argument("--out", type=Path, required=True, help="Directory or parquet file for output")
    parser.add_argument("--queries", type=Path, required=True, help="File containing PubMed queries (one per line)")
    parser.add_argument("--since", type=int, default=2000, help="Earliest publication year")
    parser.add_argument("--max-per-query", "--limit", dest="max_per_query", type=int, default=500, help="Maximum PMIDs per query")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO))

    queries = read_queries(args.queries)
    ingest_queries(queries=queries, out=args.out, since=args.since, max_per_query=args.max_per_query)


if __name__ == "__main__":
    main()