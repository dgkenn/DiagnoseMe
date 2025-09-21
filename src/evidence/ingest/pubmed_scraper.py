#!/usr/bin/env python3
"""
PubMed Evidence Scraper for Adult Chest Pain
Extracts diagnostic accuracy data from abstracts and converts to StudyRow format
"""

import re
import requests
import time
import xml.etree.ElementTree as ET
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import logging
from urllib.parse import quote_plus

from src.evidence.meta.study_models import StudyRow

logger = logging.getLogger(__name__)

@dataclass
class PubMedQuery:
    """Structured PubMed query for diagnostic accuracy"""
    diagnosis: str
    variables: List[str]
    min_year: int = 1990
    max_results: int = 100
    study_types: List[str] = None

class PubMedScraper:
    """Scrapes PubMed abstracts for diagnostic accuracy data"""

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key
        self.base_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
        self.rate_limit_delay = 0.5 if api_key else 1.0

    def build_search_query(self, query: PubMedQuery) -> str:
        """Build PubMed search query for diagnostic accuracy studies"""

        # Base terms for chest pain + diagnosis
        base_terms = [
            f'"{query.diagnosis}"[Title/Abstract]',
            '"chest pain"[Title/Abstract]',
            '"adult"[Title/Abstract] OR "adults"[Title/Abstract]'
        ]

        # Add variable terms with OR logic
        if query.variables:
            var_terms = [f'"{var}"[Title/Abstract]' for var in query.variables]
            base_terms.append(f"({' OR '.join(var_terms)})")

        # Study type filters
        study_filters = [
            '"sensitivity and specificity"[Title/Abstract]',
            '"diagnostic accuracy"[Title/Abstract]',
            '"likelihood ratio"[Title/Abstract]',
            '"ROC"[Title/Abstract]',
            '"AUC"[Title/Abstract]'
        ]

        # Combine all terms
        search_terms = base_terms + [f"({' OR '.join(study_filters)})"]

        # Add year filter
        if query.min_year:
            search_terms.append(f'"{query.min_year}"[PDAT]:3000[PDAT]')

        # Exclude pediatric
        search_terms.append('NOT ("pediatric"[Title/Abstract] OR "children"[Title/Abstract] OR "infant"[Title/Abstract])')

        return ' AND '.join(search_terms)

    def search_pubmed(self, query: PubMedQuery) -> List[str]:
        """Search PubMed and return list of PMIDs"""

        search_query = self.build_search_query(query)
        logger.info(f"Searching PubMed: {search_query}")

        # Build URL for esearch
        params = {
            'db': 'pubmed',
            'term': search_query,
            'retmax': query.max_results,
            'retmode': 'xml',
            'sort': 'relevance'
        }

        if self.api_key:
            params['api_key'] = self.api_key

        url = f"{self.base_url}/esearch.fcgi"

        try:
            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()

            # Parse XML response
            root = ET.fromstring(response.content)
            pmids = [id_elem.text for id_elem in root.findall('.//Id')]

            logger.info(f"Found {len(pmids)} articles for {query.diagnosis}")
            time.sleep(self.rate_limit_delay)

            return pmids

        except Exception as e:
            logger.error(f"PubMed search failed: {e}")
            return []

    def fetch_abstracts(self, pmids: List[str]) -> List[Dict[str, Any]]:
        """Fetch abstracts for given PMIDs"""

        if not pmids:
            return []

        # Batch fetch abstracts
        batch_size = 50
        all_abstracts = []

        for i in range(0, len(pmids), batch_size):
            batch_pmids = pmids[i:i + batch_size]
            pmid_str = ','.join(batch_pmids)

            params = {
                'db': 'pubmed',
                'id': pmid_str,
                'retmode': 'xml',
                'rettype': 'abstract'
            }

            if self.api_key:
                params['api_key'] = self.api_key

            url = f"{self.base_url}/efetch.fcgi"

            try:
                response = requests.get(url, params=params, timeout=30)
                response.raise_for_status()

                # Parse XML and extract abstracts
                root = ET.fromstring(response.content)
                abstracts = self._parse_abstracts(root)
                all_abstracts.extend(abstracts)

                time.sleep(self.rate_limit_delay)

            except Exception as e:
                logger.error(f"Failed to fetch abstracts for batch {i}: {e}")

        return all_abstracts

    def _parse_abstracts(self, xml_root) -> List[Dict[str, Any]]:
        """Parse PubMed XML response to extract abstract data"""

        abstracts = []

        for article in xml_root.findall('.//PubmedArticle'):
            try:
                # Extract PMID
                pmid_elem = article.find('.//PMID')
                pmid = pmid_elem.text if pmid_elem is not None else None

                if not pmid:
                    continue

                # Extract title
                title_elem = article.find('.//ArticleTitle')
                title = title_elem.text if title_elem is not None else ""

                # Extract abstract text
                abstract_elems = article.findall('.//AbstractText')
                abstract_parts = []
                for elem in abstract_elems:
                    if elem.text:
                        label = elem.get('Label', '')
                        text = elem.text.strip()
                        if label:
                            abstract_parts.append(f"{label}: {text}")
                        else:
                            abstract_parts.append(text)

                abstract = ' '.join(abstract_parts)

                # Extract publication year
                year_elem = article.find('.//PubDate/Year')
                year = int(year_elem.text) if year_elem is not None and year_elem.text else None

                # Extract publication types
                pub_types = []
                for pt_elem in article.findall('.//PublicationType'):
                    if pt_elem.text:
                        pub_types.append(pt_elem.text)

                abstracts.append({
                    'pmid': pmid,
                    'title': title,
                    'abstract': abstract,
                    'year': year,
                    'publication_types': pub_types
                })

            except Exception as e:
                logger.error(f"Failed to parse article: {e}")

        return abstracts

    def extract_diagnostic_data(self, abstract_data: Dict[str, Any], diagnosis: str, variables: List[str]) -> List[StudyRow]:
        """Extract diagnostic accuracy data from abstract"""

        text = f"{abstract_data.get('title', '')} {abstract_data.get('abstract', '')}".lower()
        pmid = abstract_data['pmid']
        year = abstract_data.get('year')
        pub_types = abstract_data.get('publication_types', [])

        study_rows = []

        # Extract 2x2 table data patterns
        patterns = {
            'sensitivity': r'sensitiv[iy]t?[iy]?\s*[:=]?\s*(\d+(?:\.\d+)?)\s*[%\s]',
            'specificity': r'specific[iy]t?[iy]?\s*[:=]?\s*(\d+(?:\.\d+)?)\s*[%\s]',
            'n_case': r'(?:cases?|patients?)\s*[:=]?\s*(\d+)',
            'n_total': r'(?:total|subjects?|participants?)\s*[:=]?\s*(\d+)'
        }

        # Extract basic metrics
        extracted = {}
        for metric, pattern in patterns.items():
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                try:
                    value = float(matches[0])
                    if metric in ['sensitivity', 'specificity'] and value > 1:
                        value = value / 100  # Convert percentage to proportion
                    extracted[metric] = value
                except ValueError:
                    continue

        # Check if we have minimum required data
        if 'sensitivity' in extracted and 'specificity' in extracted:

            # Estimate sample sizes if not found
            n_case = int(extracted.get('n_case', 100))  # Conservative estimate
            n_total = int(extracted.get('n_total', max(200, n_case * 2)))
            n_ctrl = n_total - n_case

            sens = extracted['sensitivity']
            spec = extracted['specificity']

            # Calculate 2x2 table
            tp = int(sens * n_case)
            fn = n_case - tp
            tn = int(spec * n_ctrl)
            fp = n_ctrl - tn

            # Create StudyRow for each variable mentioned
            for variable in variables:
                if variable.lower() in text:

                    # Determine directionality
                    directionality = "present"  # Default
                    if any(neg in text for neg in ["absence", "negative", "normal"]):
                        directionality = "absent"

                    # Determine setting
                    setting = "unknown"
                    if "emergency" in text or "ed" in text:
                        setting = "ED"
                    elif "outpatient" in text or "clinic" in text:
                        setting = "outpatient"
                    elif "inpatient" in text or "hospital" in text:
                        setting = "inpatient"

                    study_row = StudyRow(
                        pmid=pmid,
                        diagnosis=diagnosis,
                        variable=variable,
                        directionality=directionality,
                        setting=setting,
                        n_case=n_case,
                        n_ctrl=n_ctrl,
                        tp=tp,
                        fp=fp,
                        fn=fn,
                        tn=tn,
                        sensitivity=sens,
                        specificity=spec,
                        year=year,
                        publication_types=pub_types,
                        source="pubmed",
                        provenance_url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
                    )

                    study_rows.append(study_row)

        return study_rows

    def scrape_diagnosis_evidence(self, query: PubMedQuery) -> List[StudyRow]:
        """Main method to scrape evidence for a diagnosis"""

        logger.info(f"Starting evidence scrape for {query.diagnosis}")

        # Search PubMed
        pmids = self.search_pubmed(query)

        if not pmids:
            logger.warning(f"No PMIDs found for {query.diagnosis}")
            return []

        # Fetch abstracts
        abstracts = self.fetch_abstracts(pmids)

        # Extract diagnostic data
        all_studies = []
        for abstract in abstracts:
            studies = self.extract_diagnostic_data(abstract, query.diagnosis, query.variables)
            all_studies.extend(studies)

        logger.info(f"Extracted {len(all_studies)} study rows for {query.diagnosis}")
        return all_studies

def build_chest_pain_queries() -> List[PubMedQuery]:
    """Build standard queries for adult chest pain diagnoses"""

    queries = [
        PubMedQuery(
            diagnosis="acute coronary syndrome",
            variables=["chest pain", "troponin", "ECG", "ST elevation", "T wave inversion", "Q waves"]
        ),
        PubMedQuery(
            diagnosis="myocardial infarction",
            variables=["chest pain", "troponin", "CK-MB", "ECG changes", "wall motion"]
        ),
        PubMedQuery(
            diagnosis="aortic dissection",
            variables=["tearing pain", "pulse deficit", "mediastinal widening", "CT angiography"]
        ),
        PubMedQuery(
            diagnosis="pulmonary embolism",
            variables=["dyspnea", "D-dimer", "Wells score", "CT pulmonary angiography"]
        ),
        PubMedQuery(
            diagnosis="pneumothorax",
            variables=["sudden chest pain", "dyspnea", "chest X-ray", "CT chest"]
        ),
        PubMedQuery(
            diagnosis="pericarditis",
            variables=["positional pain", "friction rub", "ECG changes", "echocardiography"]
        ),
        PubMedQuery(
            diagnosis="GERD",
            variables=["burning pain", "antacid relief", "pH monitoring", "endoscopy"]
        ),
        PubMedQuery(
            diagnosis="costochondritis",
            variables=["chest wall tenderness", "reproducible pain", "palpation"]
        ),
        PubMedQuery(
            diagnosis="anxiety",
            variables=["palpitations", "panic attack", "stress", "psychiatric"]
        )
    ]

    return queries