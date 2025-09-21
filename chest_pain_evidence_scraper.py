#!/usr/bin/env python3
"""
Chest Pain Evidence Scraper (PubMed/PMC-OA) — 14 Dx Only

A comprehensive literature scraper targeting 14 specific chest pain diagnoses
using NCBI E-utilities API with proper rate limiting and de-duplication.
"""

import requests
import xml.etree.ElementTree as ET
import json
import time
import hashlib
import re
from datetime import datetime
from typing import Dict, List, Optional, Set, Tuple, Any
from dataclasses import dataclass, asdict
from urllib.parse import urlencode
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

@dataclass
class DiagnosticPerformance:
    """Structure for diagnostic performance metrics"""
    feature_name: str
    measure: str  # sensitivity, specificity, ppv, npv, lr_pos, lr_neg, dor
    value: Optional[float]
    ci_95: Optional[str]
    n_total: Optional[int]
    n_events: Optional[int]
    setting: Optional[str]
    time_window: Optional[str]
    subgroup: Optional[str]

@dataclass
class Article:
    """Structure for scraped article data"""
    dx_code: str
    feature_candidates: List[str]
    pmid: str
    pmcid: Optional[str]
    doi: Optional[str]
    title: str
    journal: str
    year: int
    publication_types: List[str]
    mesh_terms: List[str]
    is_retracted: bool
    is_pmc_oa: bool
    oa_license: Optional[str]
    abstract_text: str
    full_text_xml: Optional[str]
    diagnostic_performance: List[DiagnosticPerformance]
    quality_grade: str
    query_string: str
    retrieval_source: str
    retrieved_at: str
    checksum: str

class ChestPainEvidenceScraper:
    """Main scraper class for chest pain evidence from PubMed/PMC"""

    def __init__(self, api_key: Optional[str] = None, email: str = "chest.pain.scraper@research.local"):
        self.api_key = api_key
        self.email = email
        self.base_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
        self.rate_limit = 10 if api_key else 3  # requests per second
        self.last_request_time = 0
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': f'ChestPainEvidenceScraper/1.0 ({email})'
        })

        # 14 diagnosis codes and their feature sets
        self.diagnoses = {
            'acs': {
                'name': 'Acute Coronary Syndrome / MI',
                'features': ['exertional pressure', 'classic radiation', 'diaphoresis',
                           'nausea/vomiting', 'ECG ischemia', 'elevated troponin']
            },
            'gerd': {
                'name': 'GERD/Esophagitis',
                'features': ['antacid response', 'heartburn', 'burning post-meal pain', 'worse lying down']
            },
            'pe': {
                'name': 'Pulmonary Embolism',
                'features': ['sudden dyspnea', 'unilateral leg swelling', 'pleuritic pain',
                           'hemoptysis', 'recent travel/surgery']
            },
            'costochondritis': {
                'name': 'Costochondritis/MSK',
                'features': ['reproducible with palpation', 'costochondral tenderness', 'pain with movement']
            },
            'aortic_dissection': {
                'name': 'Aortic Dissection',
                'features': ['tearing/ripping pain', 'sudden chest and back pain', 'migrating pain',
                           'vascular signs']
            },
            'vasospastic_angina': {
                'name': 'Vasospastic (Prinzmetal) Angina',
                'features': ['rest pain', 'nocturnal/early morning', 'transient ST↑', 'prompt nitroglycerin response']
            },
            'stimulant_ischemia': {
                'name': 'Cocaine/Amphetamine Ischemia',
                'features': ['chest pain after stimulant', 'severe HTN/tachycardia in stimulant context']
            },
            'pericarditis': {
                'name': 'Pericarditis/Myopericarditis',
                'features': ['better sitting forward', 'pericardial friction rub', 'worse supine', 'post-viral']
            },
            'myocarditis': {
                'name': 'Myocarditis',
                'features': ['viral prodrome + troponin elevation', 'non-ischemic ECG pattern']
            },
            'takotsubo': {
                'name': 'Takotsubo Cardiomyopathy',
                'features': ['emotional/physical stress trigger', 'apical ballooning', 'normal coronaries']
            },
            'outflow_obstruction': {
                'name': 'Aortic Stenosis / HOCM',
                'features': ['exertional syncope', 'harsh systolic murmur', 'triad (angina + dyspnea + syncope)']
            },
            'pneumothorax': {
                'name': 'Pneumothorax',
                'features': ['tall/thin with sudden pleuritic pain', 'unilateral sharp pain', 'decreased breath sounds']
            },
            'pneumonia': {
                'name': 'Pneumonia',
                'features': ['fever + productive cough + chest pain', 'focal infiltrate', 'focal exam findings']
            },
            'anxiety': {
                'name': 'Anxiety/Panic',
                'features': ['racing heart + sweating + feeling of doom', 'stress-triggered episodes', 'normal cardiac workup']
            }
        }

        # Search query templates
        self.search_templates = self._create_search_templates()

        # Results storage
        self.articles: List[Article] = []
        self.seen_dois: Set[str] = set()
        self.seen_pmids: Set[str] = set()

    def _rate_limit_wait(self):
        """Implement rate limiting"""
        current_time = time.time()
        time_since_last = current_time - self.last_request_time
        min_interval = 1.0 / self.rate_limit

        if time_since_last < min_interval:
            sleep_time = min_interval - time_since_last
            time.sleep(sleep_time)

        self.last_request_time = time.time()

    def _make_request(self, url: str, params: Dict[str, str], retries: int = 3) -> Optional[requests.Response]:
        """Make HTTP request with rate limiting and retry logic"""
        self._rate_limit_wait()

        if self.api_key:
            params['api_key'] = self.api_key
        params['email'] = self.email

        for attempt in range(retries):
            try:
                response = self.session.get(url, params=params, timeout=30)

                if response.status_code == 200:
                    return response
                elif response.status_code == 429:
                    # Rate limited - exponential backoff
                    wait_time = (2 ** attempt) * 5
                    logger.warning(f"Rate limited, waiting {wait_time}s before retry {attempt + 1}")
                    time.sleep(wait_time)
                else:
                    logger.error(f"HTTP {response.status_code}: {response.text}")

            except requests.exceptions.RequestException as e:
                logger.error(f"Request failed (attempt {attempt + 1}): {e}")
                if attempt < retries - 1:
                    time.sleep(2 ** attempt)

        return None

    def _create_search_templates(self) -> Dict[str, List[str]]:
        """Create comprehensive search query templates for each diagnosis"""
        templates = {
            'acs': [
                '("myocardial infarction"[MeSH Terms] OR "acute coronary syndrome"[Title/Abstract] OR ACS[Title/Abstract]) AND (diagnosis[sh] OR diagnostic*[tiab] OR sensitivity[tiab] OR specificity[tiab] OR "likelihood ratio"[tiab] OR "predictive value"[tiab]) AND (electrocardiogram[tiab] OR ST-segment[tiab] OR troponin[tiab] OR "chest pain"[tiab])',
                '("Practice Guideline"[Publication Type] OR "systematic review"[tiab] OR meta-analysis[pt]) AND ("myocardial infarction"[MeSH Terms] OR "acute coronary syndrome"[Title/Abstract]) AND (diagnostic*[tiab] OR sensitivity[tiab])'
            ],
            'gerd': [
                '("gastroesophageal reflux"[MeSH Terms] OR GERD[tiab] OR esophagitis[tiab]) AND (diagnosis[sh] OR diagnostic*[tiab]) AND (antacid[tiab] OR "proton pump"[tiab] OR heartburn[tiab] OR postprandial[tiab] OR supine[tiab])',
                '("Practice Guideline"[Publication Type] OR "systematic review"[tiab]) AND ("gastroesophageal reflux"[MeSH Terms] OR GERD[tiab]) AND (diagnostic*[tiab])'
            ],
            'pe': [
                '("pulmonary embolism"[MeSH Terms] OR PE[tiab]) AND (diagnosis[sh] OR diagnostic*[tiab]) AND (hemoptysis[tiab] OR pleuritic[tiab] OR tachycardia[tiab] OR "leg swelling"[tiab] OR Wells[tiab] OR Geneva[tiab])',
                '("Practice Guideline"[Publication Type] OR "systematic review"[tiab]) AND ("pulmonary embolism"[MeSH Terms]) AND (diagnostic*[tiab] OR Wells[tiab])'
            ],
            'costochondritis': [
                '("costochondritis"[MeSH Terms] OR "chest wall pain"[tiab]) AND (diagnosis[sh] OR diagnostic*[tiab]) AND (palpation[tiab] OR tenderness[tiab] OR reproducible[tiab])',
                '("systematic review"[tiab] OR meta-analysis[pt]) AND ("costochondritis"[MeSH Terms] OR "musculoskeletal chest pain"[tiab])'
            ],
            'aortic_dissection': [
                '("aortic dissection"[MeSH Terms]) AND (diagnosis[sh] OR diagnostic*[tiab]) AND (tearing[tiab] OR ripping[tiab] OR "back pain"[tiab] OR "pulse deficit"[tiab] OR "blood pressure differential"[tiab])',
                '("Practice Guideline"[Publication Type] OR "systematic review"[tiab]) AND ("aortic dissection"[MeSH Terms]) AND (diagnostic*[tiab])'
            ],
            'vasospastic_angina': [
                '("coronary vasospasm"[MeSH Terms] OR Prinzmetal[tiab]) AND (diagnosis[sh] OR diagnostic*[tiab]) AND ("ST elevation"[tiab] OR nocturnal[tiab] OR nitroglycerin[tiab])',
                '("systematic review"[tiab] OR meta-analysis[pt]) AND ("coronary vasospasm"[MeSH Terms] OR "variant angina"[tiab])'
            ],
            'stimulant_ischemia': [
                '(cocaine[tiab] OR amphetamine[tiab]) AND (ischemia[tiab] OR "myocardial infarction"[tiab] OR chest pain[tiab]) AND (diagnosis[sh] OR diagnostic*[tiab])',
                '("systematic review"[tiab] OR meta-analysis[pt]) AND (cocaine[tiab] OR amphetamine[tiab]) AND ("chest pain"[tiab] OR ischemia[tiab])'
            ],
            'pericarditis': [
                '("pericarditis"[MeSH Terms] OR myopericarditis[tiab]) AND (diagnosis[sh] OR diagnostic*[tiab]) AND ("friction rub"[tiab] OR positional[tiab] OR "sitting forward"[tiab])',
                '("Practice Guideline"[Publication Type] OR "systematic review"[tiab]) AND ("pericarditis"[MeSH Terms]) AND (diagnostic*[tiab])'
            ],
            'myocarditis': [
                '("myocarditis"[MeSH Terms]) AND (diagnosis[sh] OR diagnostic*[tiab]) AND (prodrome[tiab] OR viral[tiab] OR troponin[tiab] OR "non-ischemic"[tiab])',
                '("Practice Guideline"[Publication Type] OR "systematic review"[tiab]) AND ("myocarditis"[MeSH Terms]) AND (diagnostic*[tiab])'
            ],
            'takotsubo': [
                '("takotsubo cardiomyopathy"[MeSH Terms] OR "stress cardiomyopathy"[tiab]) AND (diagnosis[sh] OR diagnostic*[tiab]) AND (trigger[tiab] OR "apical ballooning"[tiab] OR ventriculography[tiab])',
                '("systematic review"[tiab] OR meta-analysis[pt]) AND ("takotsubo cardiomyopathy"[MeSH Terms] OR "stress cardiomyopathy"[tiab])'
            ],
            'outflow_obstruction': [
                '("aortic valve stenosis"[MeSH Terms] OR hypertrophic cardiomyopathy[MeSH Terms]) AND (diagnosis[sh] OR diagnostic*[tiab]) AND (syncope[tiab] OR "harsh systolic murmur"[tiab])',
                '("Practice Guideline"[Publication Type] OR "systematic review"[tiab]) AND ("aortic valve stenosis"[MeSH Terms] OR "hypertrophic cardiomyopathy"[MeSH Terms])'
            ],
            'pneumothorax': [
                '("pneumothorax"[MeSH Terms]) AND (diagnosis[sh] OR diagnostic*[tiab]) AND (pleuritic[tiab] OR "decreased breath sounds"[tiab] OR "chest pain"[tiab])',
                '("Practice Guideline"[Publication Type] OR "systematic review"[tiab]) AND ("pneumothorax"[MeSH Terms]) AND (diagnostic*[tiab])'
            ],
            'pneumonia': [
                '("pneumonia"[MeSH Terms]) AND (diagnosis[sh] OR diagnostic*[tiab]) AND (infiltrate[tiab] OR "chest x-ray"[tiab] OR consolidation[tiab] OR fever[tiab] OR cough[tiab])',
                '("Practice Guideline"[Publication Type] OR "systematic review"[tiab]) AND ("pneumonia"[MeSH Terms]) AND (diagnostic*[tiab])'
            ],
            'anxiety': [
                '("panic disorder"[MeSH Terms] OR anxiety[tiab]) AND (diagnosis[sh] OR diagnostic*[tiab]) AND (chest pain[tiab] OR diaphoresis[tiab] OR palpitations[tiab] OR stress[tiab])',
                '("systematic review"[tiab] OR meta-analysis[pt]) AND ("panic disorder"[MeSH Terms] OR anxiety[tiab]) AND ("chest pain"[tiab])'
            ]
        }

        # Add date filters to all queries
        date_filter = ' AND "1990/01/01"[PDAT] : "2025/12/31"[PDAT]'
        for dx_code in templates:
            templates[dx_code] = [query + date_filter for query in templates[dx_code]]

        return templates

    def esearch(self, query: str, retmax: int = 100, retstart: int = 0) -> Optional[List[str]]:
        """Search PubMed using ESearch and return PMIDs"""
        url = f"{self.base_url}/esearch.fcgi"
        params = {
            'db': 'pubmed',
            'term': query,
            'retmax': str(retmax),
            'retstart': str(retstart),
            'retmode': 'xml'
        }

        response = self._make_request(url, params)
        if not response:
            return None

        try:
            root = ET.fromstring(response.content)
            pmids = [id_elem.text for id_elem in root.findall('.//Id')]
            logger.info(f"ESearch found {len(pmids)} PMIDs for query: {query[:100]}...")
            return pmids
        except ET.ParseError as e:
            logger.error(f"Failed to parse ESearch XML: {e}")
            return None

    def efetch_pubmed(self, pmids: List[str]) -> Optional[ET.Element]:
        """Fetch article details from PubMed using EFetch"""
        if not pmids:
            return None

        url = f"{self.base_url}/efetch.fcgi"
        params = {
            'db': 'pubmed',
            'id': ','.join(pmids),
            'rettype': 'xml',
            'retmode': 'xml'
        }

        response = self._make_request(url, params)
        if not response:
            return None

        try:
            return ET.fromstring(response.content)
        except ET.ParseError as e:
            logger.error(f"Failed to parse EFetch XML: {e}")
            return None

    def elink_pmc(self, pmids: List[str]) -> Dict[str, str]:
        """Map PMIDs to PMCIDs using ELink"""
        if not pmids:
            return {}

        url = f"{self.base_url}/elink.fcgi"
        params = {
            'dbfrom': 'pubmed',
            'db': 'pmc',
            'id': ','.join(pmids),
            'retmode': 'xml'
        }

        response = self._make_request(url, params)
        if not response:
            return {}

        pmid_to_pmcid = {}
        try:
            root = ET.fromstring(response.content)
            for linkset in root.findall('.//LinkSet'):
                pmid_elem = linkset.find('.//Id')
                if pmid_elem is not None:
                    pmid = pmid_elem.text
                    for link in linkset.findall('.//Link/Id'):
                        pmcid = f"PMC{link.text}"
                        pmid_to_pmcid[pmid] = pmcid
                        break
        except ET.ParseError as e:
            logger.error(f"Failed to parse ELink XML: {e}")

        return pmid_to_pmcid

    def efetch_pmc(self, pmcids: List[str]) -> Dict[str, Tuple[str, str]]:
        """Fetch full-text XML from PMC and return content with license info"""
        if not pmcids:
            return {}

        url = f"{self.base_url}/efetch.fcgi"
        params = {
            'db': 'pmc',
            'id': ','.join([pmcid.replace('PMC', '') for pmcid in pmcids]),
            'retmode': 'xml'
        }

        response = self._make_request(url, params)
        if not response:
            return {}

        results = {}
        try:
            # For PMC, we get the full XML content
            xml_content = response.text
            # Extract license information if available
            root = ET.fromstring(response.content)

            for pmcid in pmcids:
                # Simple license extraction - this could be more sophisticated
                license_info = None
                for license_elem in root.findall('.//license'):
                    license_type = license_elem.get('license-type', '')
                    if 'open-access' in license_type.lower() or 'cc' in license_type.lower():
                        license_info = license_type
                        break

                results[pmcid] = (xml_content, license_info)

        except ET.ParseError as e:
            logger.error(f"Failed to parse PMC XML: {e}")

        return results

    def _extract_article_metadata(self, article_xml: ET.Element, dx_code: str, query_string: str) -> Optional[Article]:
        """Extract metadata from a single PubMed article XML"""
        try:
            # Basic identifiers
            pmid_elem = article_xml.find('.//PMID')
            pmid = pmid_elem.text if pmid_elem is not None else ""

            # Skip if we've seen this PMID
            if pmid in self.seen_pmids:
                return None
            self.seen_pmids.add(pmid)

            # DOI extraction
            doi = None
            for article_id in article_xml.findall('.//ArticleId'):
                if article_id.get('IdType') == 'doi':
                    doi = article_id.text
                    break

            # Skip if we've seen this DOI
            if doi and doi in self.seen_dois:
                return None
            if doi:
                self.seen_dois.add(doi)

            # Title
            title_elem = article_xml.find('.//ArticleTitle')
            title = title_elem.text if title_elem is not None else ""

            # Abstract
            abstract_parts = []
            for abstract_text in article_xml.findall('.//AbstractText'):
                if abstract_text.text:
                    abstract_parts.append(abstract_text.text)
            abstract_text = " ".join(abstract_parts)

            # Journal and year
            journal_elem = article_xml.find('.//Journal/Title')
            journal = journal_elem.text if journal_elem is not None else ""

            year_elem = article_xml.find('.//PubDate/Year')
            if year_elem is None:
                year_elem = article_xml.find('.//PubDate/MedlineDate')
                if year_elem is not None:
                    # Extract year from MedlineDate (e.g., "2023 Jan-Feb")
                    year_match = re.search(r'\d{4}', year_elem.text)
                    year = int(year_match.group()) if year_match else 0
                else:
                    year = 0
            else:
                year = int(year_elem.text) if year_elem.text.isdigit() else 0

            # Publication types
            pub_types = []
            for pub_type in article_xml.findall('.//PublicationType'):
                if pub_type.text:
                    pub_types.append(pub_type.text)

            # MeSH terms
            mesh_terms = []
            for mesh_heading in article_xml.findall('.//MeshHeading/DescriptorName'):
                if mesh_heading.text:
                    mesh_terms.append(mesh_heading.text)

            # Check for retraction
            is_retracted = any('retraction' in pt.lower() for pt in pub_types)

            # Determine quality grade
            quality_grade = self._determine_quality_grade(pub_types)

            # Extract feature candidates for this diagnosis
            feature_candidates = self._extract_feature_candidates(abstract_text, title, dx_code)

            # Create checksum
            checksum_input = f"{pmid}_{year}_{title}"
            checksum = hashlib.md5(checksum_input.encode()).hexdigest()

            return Article(
                dx_code=dx_code,
                feature_candidates=feature_candidates,
                pmid=pmid,
                pmcid=None,  # Will be filled later via ELink
                doi=doi,
                title=title,
                journal=journal,
                year=year,
                publication_types=pub_types,
                mesh_terms=mesh_terms,
                is_retracted=is_retracted,
                is_pmc_oa=False,  # Will be determined later
                oa_license=None,
                abstract_text=abstract_text,
                full_text_xml=None,
                diagnostic_performance=[],  # Will be extracted later
                quality_grade=quality_grade,
                query_string=query_string,
                retrieval_source="pubmed",
                retrieved_at=datetime.now().isoformat(),
                checksum=checksum
            )

        except Exception as e:
            logger.error(f"Error extracting article metadata: {e}")
            return None

    def _determine_quality_grade(self, pub_types: List[str]) -> str:
        """Determine quality grade based on publication types"""
        pub_types_lower = [pt.lower() for pt in pub_types]

        if any('practice guideline' in pt for pt in pub_types_lower):
            return "guideline"
        elif any('systematic review' in pt for pt in pub_types_lower):
            return "systematic_review"
        elif any('meta-analysis' in pt for pt in pub_types_lower):
            return "meta_analysis"
        elif any('randomized controlled trial' in pt for pt in pub_types_lower):
            return "rct"
        elif any('cohort' in pt for pt in pub_types_lower):
            return "cohort"
        elif any('case-control' in pt for pt in pub_types_lower):
            return "case_control"
        elif any('case report' in pt for pt in pub_types_lower):
            return "case_report"
        else:
            return "other"

    def _extract_feature_candidates(self, abstract: str, title: str, dx_code: str) -> List[str]:
        """Extract feature candidates from abstract and title"""
        if dx_code not in self.diagnoses:
            return []

        text = f"{title} {abstract}".lower()
        features = self.diagnoses[dx_code]['features']
        found_features = []

        # Simple keyword matching - could be more sophisticated
        feature_keywords = {
            'exertional pressure': ['exertional', 'exercise', 'pressure', 'crushing'],
            'classic radiation': ['radiation', 'radiating', 'left arm', 'jaw', 'shoulder'],
            'diaphoresis': ['diaphoresis', 'sweating', 'sweat'],
            'nausea/vomiting': ['nausea', 'vomiting', 'nauseated'],
            'ECG ischemia': ['ecg', 'electrocardiogram', 'st segment', 'st elevation', 'st depression', 'ischemia'],
            'elevated troponin': ['troponin', 'tnm', 'tnt'],
            'antacid response': ['antacid', 'proton pump', 'ppi', 'omeprazole'],
            'heartburn': ['heartburn', 'pyrosis'],
            'burning post-meal pain': ['postprandial', 'post-meal', 'burning'],
            'worse lying down': ['supine', 'lying down', 'positional'],
            'sudden dyspnea': ['sudden', 'acute', 'dyspnea', 'shortness of breath'],
            'unilateral leg swelling': ['leg swelling', 'unilateral', 'calf swelling'],
            'pleuritic pain': ['pleuritic', 'pleurisy'],
            'hemoptysis': ['hemoptysis', 'blood in sputum'],
            'recent travel/surgery': ['travel', 'surgery', 'immobilization'],
            'reproducible with palpation': ['reproducible', 'palpation', 'palpable'],
            'costochondral tenderness': ['costochondral', 'chest wall', 'tenderness'],
            'pain with movement': ['movement', 'motion', 'activity'],
            'tearing/ripping pain': ['tearing', 'ripping', 'severe pain'],
            'sudden chest and back pain': ['sudden', 'back pain', 'interscapular'],
            'migrating pain': ['migrating', 'moving', 'progression'],
            'vascular signs': ['pulse deficit', 'blood pressure', 'differential'],
            'rest pain': ['rest', 'at rest'],
            'nocturnal/early morning': ['nocturnal', 'night', 'early morning'],
            'transient ST↑': ['st elevation', 'transient', 'vasospasm'],
            'prompt nitroglycerin response': ['nitroglycerin', 'nitrates', 'response'],
            'chest pain after stimulant': ['cocaine', 'amphetamine', 'stimulant'],
            'severe HTN/tachycardia in stimulant context': ['hypertension', 'tachycardia', 'stimulant'],
            'better sitting forward': ['sitting forward', 'leaning forward', 'positional'],
            'pericardial friction rub': ['friction rub', 'pericardial rub'],
            'worse supine': ['supine', 'lying flat'],
            'post-viral': ['viral', 'post-viral', 'prodrome'],
            'viral prodrome + troponin elevation': ['viral prodrome', 'troponin'],
            'non-ischemic ECG pattern': ['non-ischemic', 'ecg pattern'],
            'emotional/physical stress trigger': ['stress', 'emotional', 'trigger'],
            'apical ballooning': ['apical ballooning', 'wall motion'],
            'normal coronaries': ['normal coronaries', 'normal angiogram'],
            'exertional syncope': ['exertional syncope', 'exercise syncope'],
            'harsh systolic murmur': ['systolic murmur', 'harsh murmur'],
            'triad (angina + dyspnea + syncope)': ['triad', 'angina', 'dyspnea', 'syncope'],
            'tall/thin with sudden pleuritic pain': ['tall', 'thin', 'spontaneous'],
            'unilateral sharp pain': ['unilateral', 'sharp pain'],
            'decreased breath sounds': ['decreased breath sounds', 'diminished'],
            'fever + productive cough + chest pain': ['fever', 'productive cough', 'purulent'],
            'focal infiltrate': ['infiltrate', 'consolidation', 'opacity'],
            'focal exam findings': ['focal', 'crackles', 'bronchial'],
            'racing heart + sweating + feeling of doom': ['palpitations', 'racing heart', 'doom'],
            'stress-triggered episodes': ['stress', 'trigger', 'episodic'],
            'normal cardiac workup': ['normal', 'negative workup']
        }

        for feature in features:
            if feature in feature_keywords:
                keywords = feature_keywords[feature]
                if any(keyword in text for keyword in keywords):
                    found_features.append(feature)

        return found_features

    def _extract_diagnostic_performance(self, abstract: str, title: str, feature_candidates: List[str]) -> List[DiagnosticPerformance]:
        """Extract diagnostic performance metrics from text"""
        performance_data = []
        text = f"{title} {abstract}"

        # Regex patterns for common diagnostic metrics
        patterns = {
            'sensitivity': [
                r'sensitivity[:\s]*(\d+(?:\.\d+)?)\s*%?(?:\s*\(([^)]+)\))?',
                r'sens[:\s]*(\d+(?:\.\d+)?)\s*%?(?:\s*\(([^)]+)\))?'
            ],
            'specificity': [
                r'specificity[:\s]*(\d+(?:\.\d+)?)\s*%?(?:\s*\(([^)]+)\))?',
                r'spec[:\s]*(\d+(?:\.\d+)?)\s*%?(?:\s*\(([^)]+)\))?'
            ],
            'ppv': [
                r'positive predictive value[:\s]*(\d+(?:\.\d+)?)\s*%?(?:\s*\(([^)]+)\))?',
                r'ppv[:\s]*(\d+(?:\.\d+)?)\s*%?(?:\s*\(([^)]+)\))?'
            ],
            'npv': [
                r'negative predictive value[:\s]*(\d+(?:\.\d+)?)\s*%?(?:\s*\(([^)]+)\))?',
                r'npv[:\s]*(\d+(?:\.\d+)?)\s*%?(?:\s*\(([^)]+)\))?'
            ],
            'lr_pos': [
                r'positive likelihood ratio[:\s]*(\d+(?:\.\d+)?)\s*(?:\s*\(([^)]+)\))?',
                r'lr\+[:\s]*(\d+(?:\.\d+)?)\s*(?:\s*\(([^)]+)\))?'
            ],
            'lr_neg': [
                r'negative likelihood ratio[:\s]*(\d+(?:\.\d+)?)\s*(?:\s*\(([^)]+)\))?',
                r'lr-[:\s]*(\d+(?:\.\d+)?)\s*(?:\s*\(([^)]+)\))?'
            ]
        }

        for measure, regex_list in patterns.items():
            for pattern in regex_list:
                matches = re.finditer(pattern, text, re.IGNORECASE)
                for match in matches:
                    value = float(match.group(1))
                    # Convert percentage to decimal if >1
                    if value > 1 and measure in ['sensitivity', 'specificity', 'ppv', 'npv']:
                        value = value / 100

                    ci_95 = match.group(2) if len(match.groups()) > 1 else None

                    # Try to associate with a feature
                    feature_name = None
                    if feature_candidates:
                        feature_name = feature_candidates[0]  # Simple heuristic

                    performance_data.append(DiagnosticPerformance(
                        feature_name=feature_name,
                        measure=measure,
                        value=value,
                        ci_95=ci_95,
                        n_total=None,  # Would need more sophisticated extraction
                        n_events=None,
                        setting=None,  # Could extract "ED" or "ICU" from context
                        time_window=None,  # Could extract timing info
                        subgroup=None
                    ))

        return performance_data

    def _meets_quality_criteria(self, article: Article) -> bool:
        """Check if article meets quality inclusion criteria"""
        # Must not be retracted
        if article.is_retracted:
            return False

        # Must have acceptable publication type
        acceptable_types = {
            'guideline', 'systematic_review', 'meta_analysis', 'rct', 'cohort', 'case_control'
        }

        # Allow case reports only if higher quality not available for rare conditions
        if article.quality_grade not in acceptable_types and article.quality_grade != 'case_report':
            return False

        # Must address at least one diagnostic feature OR be high-quality review
        has_features = len(article.feature_candidates) > 0
        is_high_quality = article.quality_grade in ['guideline', 'systematic_review', 'meta_analysis']

        if not (has_features or is_high_quality):
            return False

        return True

    def scrape_diagnosis(self, dx_code: str, max_articles: int = 200) -> List[Article]:
        """Scrape articles for a specific diagnosis"""
        if dx_code not in self.diagnoses:
            logger.error(f"Unknown diagnosis code: {dx_code}")
            return []

        logger.info(f"Scraping evidence for {self.diagnoses[dx_code]['name']} ({dx_code})")

        articles = []
        queries = self.search_templates[dx_code]

        for i, query in enumerate(queries):
            logger.info(f"Running query {i+1}/{len(queries)} for {dx_code}")

            # Search for PMIDs
            pmids = self.esearch(query, retmax=max_articles // len(queries))
            if not pmids:
                continue

            # Fetch article metadata in batches
            batch_size = 50
            for j in range(0, len(pmids), batch_size):
                batch_pmids = pmids[j:j+batch_size]
                logger.info(f"Processing batch {j//batch_size + 1} ({len(batch_pmids)} articles)")

                # Fetch PubMed data
                xml_root = self.efetch_pubmed(batch_pmids)
                if not xml_root:
                    continue

                # Process each article
                for article_xml in xml_root.findall('.//PubmedArticle'):
                    article = self._extract_article_metadata(article_xml, dx_code, query)
                    if article and self._meets_quality_criteria(article):
                        articles.append(article)

                # Check for PMC links
                pmid_to_pmcid = self.elink_pmc(batch_pmids)

                # Update articles with PMC info
                for article in articles[-len(batch_pmids):]:
                    if article.pmid in pmid_to_pmcid:
                        article.pmcid = pmid_to_pmcid[article.pmid]
                        article.is_pmc_oa = True

                        # Fetch full-text if available
                        pmc_data = self.efetch_pmc([article.pmcid])
                        if article.pmcid in pmc_data:
                            article.full_text_xml, article.oa_license = pmc_data[article.pmcid]

                # Extract diagnostic performance from abstracts
                for article in articles[-len(batch_pmids):]:
                    article.diagnostic_performance = self._extract_diagnostic_performance(
                        article.abstract_text, article.title, article.feature_candidates
                    )

        logger.info(f"Completed scraping for {dx_code}: {len(articles)} articles found")
        return articles

    def scrape_all_diagnoses(self, max_articles_per_dx: int = 200) -> List[Article]:
        """Scrape articles for all 14 diagnoses"""
        all_articles = []

        for dx_code in self.diagnoses:
            try:
                articles = self.scrape_diagnosis(dx_code, max_articles_per_dx)
                all_articles.extend(articles)
                logger.info(f"Total articles so far: {len(all_articles)}")

                # Brief pause between diagnoses
                time.sleep(2)

            except Exception as e:
                logger.error(f"Error scraping {dx_code}: {e}")
                continue

        self.articles = all_articles
        logger.info(f"Scraping complete: {len(all_articles)} total articles")
        return all_articles

    def save_results(self, filename: str = None) -> str:
        """Save results to JSON file"""
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"chest_pain_evidence_{timestamp}.json"

        # Convert articles to dict format for JSON serialization
        articles_dict = []
        for article in self.articles:
            article_dict = asdict(article)
            # Convert diagnostic_performance objects to dicts
            article_dict['diagnostic_performance'] = [
                asdict(dp) for dp in article.diagnostic_performance
            ]
            articles_dict.append(article_dict)

        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(articles_dict, f, indent=2, ensure_ascii=False)

        logger.info(f"Results saved to {filename}")
        return filename

    def generate_summary_report(self) -> Dict[str, Any]:
        """Generate summary statistics of scraped data"""
        if not self.articles:
            return {}

        summary = {
            'total_articles': len(self.articles),
            'by_diagnosis': {},
            'by_quality_grade': {},
            'by_year': {},
            'diagnostic_performance_metrics': 0,
            'pmc_oa_articles': 0,
            'retracted_articles': 0
        }

        for article in self.articles:
            # By diagnosis
            dx = article.dx_code
            if dx not in summary['by_diagnosis']:
                summary['by_diagnosis'][dx] = 0
            summary['by_diagnosis'][dx] += 1

            # By quality grade
            grade = article.quality_grade
            if grade not in summary['by_quality_grade']:
                summary['by_quality_grade'][grade] = 0
            summary['by_quality_grade'][grade] += 1

            # By year
            year = str(article.year)
            if year not in summary['by_year']:
                summary['by_year'][year] = 0
            summary['by_year'][year] += 1

            # Count metrics
            summary['diagnostic_performance_metrics'] += len(article.diagnostic_performance)

            if article.is_pmc_oa:
                summary['pmc_oa_articles'] += 1

            if article.is_retracted:
                summary['retracted_articles'] += 1

        return summary


def main():
    """Main function to run the chest pain evidence scraper"""
    import argparse

    parser = argparse.ArgumentParser(description='Chest Pain Evidence Scraper')
    parser.add_argument('--api-key', help='NCBI API key for higher rate limits')
    parser.add_argument('--email', default='chest.pain.scraper@research.local',
                       help='Contact email for NCBI')
    parser.add_argument('--diagnosis', help='Specific diagnosis to scrape (default: all)')
    parser.add_argument('--max-articles', type=int, default=200,
                       help='Maximum articles per diagnosis')
    parser.add_argument('--output', help='Output filename (default: auto-generated)')

    args = parser.parse_args()

    # Initialize scraper
    scraper = ChestPainEvidenceScraper(api_key=args.api_key, email=args.email)

    try:
        if args.diagnosis:
            # Scrape specific diagnosis
            articles = scraper.scrape_diagnosis(args.diagnosis, args.max_articles)
        else:
            # Scrape all diagnoses
            articles = scraper.scrape_all_diagnoses(args.max_articles)

        # Save results
        output_file = scraper.save_results(args.output)

        # Generate and print summary
        summary = scraper.generate_summary_report()
        print(f"\nSummary Report:")
        print(f"Total articles: {summary['total_articles']}")
        print(f"PMC OA articles: {summary['pmc_oa_articles']}")
        print(f"Diagnostic performance metrics: {summary['diagnostic_performance_metrics']}")
        print(f"\nBy diagnosis:")
        for dx, count in summary['by_diagnosis'].items():
            print(f"  {dx}: {count}")
        print(f"\nBy quality grade:")
        for grade, count in summary['by_quality_grade'].items():
            print(f"  {grade}: {count}")

        print(f"\nResults saved to: {output_file}")

    except KeyboardInterrupt:
        logger.info("Scraping interrupted by user")
    except Exception as e:
        logger.error(f"Scraping failed: {e}")


if __name__ == "__main__":
    main()