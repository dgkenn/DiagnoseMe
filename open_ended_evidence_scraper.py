#!/usr/bin/env python3
"""
Open-ended PubMed/PMC Evidence Scraper (diagnosis-centric, unlimited variables)

A comprehensive literature scraper for diagnostic evidence with unlimited variable extraction
across 14 chest pain diagnoses using NCBI E-utilities and Europe PMC APIs.
"""

import requests
import xml.etree.ElementTree as ET
import json
import time
import hashlib
import re
from datetime import datetime
from typing import Dict, List, Optional, Set, Tuple, Any, Union
from dataclasses import dataclass, asdict
from urllib.parse import urlencode
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

@dataclass
class PerformanceMetric:
    """Structure for diagnostic performance metrics"""
    measure: str  # sensitivity, specificity, ppv, npv, lr_pos, lr_neg, dor, auc, accuracy, f1, etc.
    value: Optional[float]
    ci_95: Optional[str]
    n_total: Optional[int]
    n_events: Optional[int]
    time_window: Optional[str]
    subgroup: Optional[str]
    setting: Optional[str]

@dataclass
class DiagnosticVariable:
    """Structure for diagnostic variables (unlimited scope)"""
    variable_name: str
    variable_canonical: Optional[str]
    variable_type: str  # history, exam, vital, lab, ecg, imaging, risk_score, context, time_window, composite_model, other
    definition: Optional[str]
    units: Optional[str]
    thresholds: List[str]
    directionality: Optional[str]  # present, absent, higher_is_risk, lower_is_risk, abnormal_is_risk
    performance: List[PerformanceMetric]

@dataclass
class Article:
    """Structure for scraped article data with unlimited variables"""
    dx_code: str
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
    retrieval_source: str
    query_string: str
    variables: List[DiagnosticVariable]
    quality_grade: str
    retrieved_at: str
    checksum: str

class OpenEndedEvidenceScraper:
    """Main scraper class for open-ended diagnostic evidence extraction"""

    def __init__(self, api_key: Optional[str] = None, email: str = "evidence.scraper@research.local"):
        self.api_key = api_key
        self.email = email
        self.base_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
        self.europe_pmc_url = "https://www.ebi.ac.uk/europepmc/webservices/rest"
        self.rate_limit = 10 if api_key else 3
        self.last_request_time = 0
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': f'OpenEndedEvidenceScraper/1.0 ({email})'
        })

        # 14 diagnosis codes (no feature constraints)
        self.diagnoses = {
            'acs': 'Acute Coronary Syndrome / MI',
            'gerd': 'GERD / Esophagitis',
            'pe': 'Pulmonary Embolism',
            'costochondritis': 'Costochondritis / MSK chest wall pain',
            'aortic_dissection': 'Aortic Dissection',
            'vasospastic_angina': 'Vasospastic (Prinzmetal) Angina',
            'stimulant_ischemia': 'Cocaine/Amphetamine Ischemia',
            'pericarditis': 'Pericarditis / Myopericarditis',
            'myocarditis': 'Myocarditis',
            'takotsubo': 'Takotsubo Cardiomyopathy',
            'outflow_obstruction': 'Aortic Stenosis / HOCM',
            'pneumothorax': 'Pneumothorax',
            'pneumonia': 'Pneumonia',
            'anxiety': 'Anxiety / Panic'
        }

        # Enhanced search templates for broad variable capture
        self.search_templates = self._create_broad_search_templates()

        # Comprehensive variable type patterns
        self.variable_patterns = self._create_variable_patterns()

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
        """Make HTTP request with rate limiting and exponential backoff"""
        self._rate_limit_wait()

        if self.api_key and 'ncbi' in url:
            params['api_key'] = self.api_key
        if 'ncbi' in url:
            params['email'] = self.email

        for attempt in range(retries):
            try:
                response = self.session.get(url, params=params, timeout=30)

                if response.status_code == 200:
                    return response
                elif response.status_code == 429:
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

    def _create_broad_search_templates(self) -> Dict[str, List[str]]:
        """Create comprehensive search query templates for broad variable capture"""

        # Base diagnostic terms for each diagnosis
        diagnosis_terms = {
            'acs': [
                '"myocardial infarction"[MeSH] OR "acute coronary syndrome"[tiab] OR ACS[tiab] OR "heart attack"[tiab] OR STEMI[tiab] OR NSTEMI[tiab]'
            ],
            'gerd': [
                '"gastroesophageal reflux"[MeSH] OR GERD[tiab] OR "gastroesophageal reflux disease"[tiab] OR esophagitis[tiab] OR "acid reflux"[tiab]'
            ],
            'pe': [
                '"pulmonary embolism"[MeSH] OR "pulmonary embolism"[tiab] OR PE[tiab] OR "pulmonary emboli"[tiab]'
            ],
            'costochondritis': [
                '"costochondritis"[MeSH] OR costochondritis[tiab] OR "chest wall pain"[tiab] OR "musculoskeletal chest pain"[tiab]'
            ],
            'aortic_dissection': [
                '"aortic dissection"[MeSH] OR "aortic dissection"[tiab] OR "aortic rupture"[tiab]'
            ],
            'vasospastic_angina': [
                '"coronary vasospasm"[MeSH] OR "vasospastic angina"[tiab] OR Prinzmetal[tiab] OR "variant angina"[tiab]'
            ],
            'stimulant_ischemia': [
                '(cocaine[tiab] OR amphetamine[tiab] OR "stimulant"[tiab]) AND (ischemia[tiab] OR "myocardial infarction"[tiab] OR "chest pain"[tiab])'
            ],
            'pericarditis': [
                '"pericarditis"[MeSH] OR pericarditis[tiab] OR myopericarditis[tiab] OR "pericardial inflammation"[tiab]'
            ],
            'myocarditis': [
                '"myocarditis"[MeSH] OR myocarditis[tiab] OR "myocardial inflammation"[tiab]'
            ],
            'takotsubo': [
                '"takotsubo cardiomyopathy"[MeSH] OR "takotsubo cardiomyopathy"[tiab] OR "stress cardiomyopathy"[tiab] OR "broken heart syndrome"[tiab]'
            ],
            'outflow_obstruction': [
                '"aortic valve stenosis"[MeSH] OR "hypertrophic cardiomyopathy"[MeSH] OR "aortic stenosis"[tiab] OR HOCM[tiab] OR HCM[tiab]'
            ],
            'pneumothorax': [
                '"pneumothorax"[MeSH] OR pneumothorax[tiab] OR "collapsed lung"[tiab]'
            ],
            'pneumonia': [
                '"pneumonia"[MeSH] OR pneumonia[tiab] OR "lung infection"[tiab] OR "pulmonary infection"[tiab]'
            ],
            'anxiety': [
                '"panic disorder"[MeSH] OR "anxiety disorders"[MeSH] OR anxiety[tiab] OR panic[tiab] OR "chest pain anxiety"[tiab]'
            ]
        }

        # Comprehensive diagnostic focus terms
        diagnostic_focus = [
            'diagnosis[sh] OR diagnostic*[tiab] OR sensitivity[tiab] OR specificity[tiab]',
            '"likelihood ratio"[tiab] OR "predictive value"[tiab] OR AUC[tiab] OR ROC[tiab]',
            '"clinical prediction"[tiab] OR "prediction rule"[tiab] OR "decision rule"[tiab]',
            'biomarker*[tiab] OR threshold*[tiab] OR cutoff*[tiab]',
            'performance[tiab] OR accuracy[tiab] OR calibration[tiab]',
            '"machine learning"[tiab] OR "artificial intelligence"[tiab] OR algorithm*[tiab]'
        ]

        # Evidence quality filters
        quality_filters = [
            '"Practice Guideline"[pt] OR "systematic review"[tiab] OR meta-analysis[pt]',
            'cohort[tiab] OR "case-control"[tiab] OR "randomized controlled trial"[pt]'
        ]

        # Date filter
        date_filter = '"1990/01/01"[PDAT] : "2025/12/31"[PDAT]'

        # Build comprehensive queries for each diagnosis
        templates = {}
        for dx_code, dx_terms in diagnosis_terms.items():
            templates[dx_code] = []

            for dx_term in dx_terms:
                # Standard diagnostic queries
                for diag_focus in diagnostic_focus:
                    query = f"({dx_term}) AND ({diag_focus}) AND {date_filter}"
                    templates[dx_code].append(query)

                # High-quality evidence queries
                for quality in quality_filters:
                    query = f"({dx_term}) AND ({quality}) AND {date_filter}"
                    templates[dx_code].append(query)

        return templates

    def _create_variable_patterns(self) -> Dict[str, Dict[str, List[str]]]:
        """Create comprehensive patterns for variable extraction"""

        return {
            'variable_types': {
                'history': [
                    'history', 'symptom', 'complaint', 'presentation', 'onset', 'duration',
                    'character', 'quality', 'radiation', 'triggers', 'relieving factors',
                    'exertional', 'rest', 'nocturnal', 'positional', 'stress'
                ],
                'exam': [
                    'examination', 'physical', 'palpation', 'auscultation', 'inspection',
                    'percussion', 'tenderness', 'rub', 'murmur', 'sounds', 'pulse',
                    'blood pressure', 'respiratory rate', 'temperature'
                ],
                'vital': [
                    'heart rate', 'blood pressure', 'respiratory rate', 'temperature',
                    'oxygen saturation', 'pulse oximetry', 'vital signs'
                ],
                'lab': [
                    'troponin', 'CK-MB', 'D-dimer', 'BNP', 'NT-proBNP', 'CRP',
                    'ESR', 'white blood cell', 'hemoglobin', 'creatinine',
                    'glucose', 'lactate', 'arterial blood gas', 'pH'
                ],
                'ecg': [
                    'ECG', 'EKG', 'electrocardiogram', 'ST segment', 'ST elevation',
                    'ST depression', 'T wave', 'QRS', 'PR interval', 'QT',
                    'rhythm', 'conduction', 'bundle branch block', 'Q wave'
                ],
                'imaging': [
                    'chest X-ray', 'CT', 'CTA', 'CTPA', 'MRI', 'echo', 'echocardiogram',
                    'ultrasound', 'angiography', 'nuclear', 'PET', 'stress test'
                ],
                'risk_score': [
                    'HEART', 'TIMI', 'GRACE', 'Wells', 'Geneva', 'PSI', 'CURB-65',
                    'PERC', 'score', 'risk stratification', 'prediction rule'
                ],
                'context': [
                    'setting', 'emergency department', 'ED', 'inpatient', 'outpatient',
                    'ICU', 'chest pain unit', 'observation'
                ],
                'time_window': [
                    'hours', 'minutes', 'days', 'onset', 'arrival', 'presentation',
                    'serial', 'delta', 'kinetics', 'time-sensitive'
                ]
            },

            'performance_measures': {
                'sensitivity': [r'sensitivity[:\s]*(\d+(?:\.\d+)?)\s*%?(?:\s*\([^)]*CI[^)]*([^)]+)\))?'],
                'specificity': [r'specificity[:\s]*(\d+(?:\.\d+)?)\s*%?(?:\s*\([^)]*CI[^)]*([^)]+)\))?'],
                'ppv': [r'positive predictive value[:\s]*(\d+(?:\.\d+)?)\s*%?(?:\s*\([^)]*CI[^)]*([^)]+)\))?',
                       r'PPV[:\s]*(\d+(?:\.\d+)?)\s*%?(?:\s*\([^)]*CI[^)]*([^)]+)\))?'],
                'npv': [r'negative predictive value[:\s]*(\d+(?:\.\d+)?)\s*%?(?:\s*\([^)]*CI[^)]*([^)]+)\))?',
                       r'NPV[:\s]*(\d+(?:\.\d+)?)\s*%?(?:\s*\([^)]*CI[^)]*([^)]+)\))?'],
                'lr_pos': [r'positive likelihood ratio[:\s]*(\d+(?:\.\d+)?)\s*(?:\s*\([^)]*CI[^)]*([^)]+)\))?',
                          r'LR\+[:\s]*(\d+(?:\.\d+)?)\s*(?:\s*\([^)]*CI[^)]*([^)]+)\))?'],
                'lr_neg': [r'negative likelihood ratio[:\s]*(\d+(?:\.\d+)?)\s*(?:\s*\([^)]*CI[^)]*([^)]+)\))?',
                          r'LR-[:\s]*(\d+(?:\.\d+)?)\s*(?:\s*\([^)]*CI[^)]*([^)]+)\))?'],
                'auc': [r'AUC[:\s]*(\d+(?:\.\d+)?)\s*(?:\s*\([^)]*CI[^)]*([^)]+)\))?',
                       r'area under.*curve[:\s]*(\d+(?:\.\d+)?)\s*(?:\s*\([^)]*CI[^)]*([^)]+)\))?'],
                'accuracy': [r'accuracy[:\s]*(\d+(?:\.\d+)?)\s*%?(?:\s*\([^)]*CI[^)]*([^)]+)\))?'],
                'f1': [r'F1[:\s]*(\d+(?:\.\d+)?)\s*(?:\s*\([^)]*CI[^)]*([^)]+)\))?'],
                'dor': [r'diagnostic odds ratio[:\s]*(\d+(?:\.\d+)?)\s*(?:\s*\([^)]*CI[^)]*([^)]+)\))?',
                       r'DOR[:\s]*(\d+(?:\.\d+)?)\s*(?:\s*\([^)]*CI[^)]*([^)]+)\))?']
            },

            'thresholds': [
                r'threshold[:\s]*([^,.\n]+)',
                r'cutoff[:\s]*([^,.\n]+)',
                r'[>≥]\s*(\d+(?:\.\d+)?)\s*([a-zA-Z/]+)',
                r'[<≤]\s*(\d+(?:\.\d+)?)\s*([a-zA-Z/]+)',
                r'(\d+(?:\.\d+)?)\s*(ng/L|mg/dL|mmol/L|ng/mL)'
            ]
        }

    def esearch(self, query: str, retmax: int = 100, retstart: int = 0) -> Optional[List[str]]:
        """Search PubMed using ESearch"""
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
        """Fetch article details from PubMed"""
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
        """Fetch full-text XML from PMC"""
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
            xml_content = response.text
            root = ET.fromstring(response.content)

            for pmcid in pmcids:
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

    def query_europe_pmc(self, pmid: str) -> Optional[Dict[str, Any]]:
        """Query Europe PMC for additional OA content"""
        url = f"{self.europe_pmc_url}/search"
        params = {
            'query': f'EXT_ID:{pmid}',
            'format': 'json',
            'resultType': 'core'
        }

        response = self._make_request(url, params)
        if not response:
            return None

        try:
            data = response.json()
            if data.get('hitCount', 0) > 0:
                return data['resultList']['result'][0]
        except (json.JSONDecodeError, KeyError) as e:
            logger.error(f"Failed to parse Europe PMC response: {e}")

        return None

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

            # Create checksum
            checksum_input = f"{pmid}_{year}_{title}"
            checksum = hashlib.sha256(checksum_input.encode()).hexdigest()

            return Article(
                dx_code=dx_code,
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
                retrieval_source="pubmed",
                query_string=query_string,
                variables=[],  # Will be extracted later
                quality_grade=quality_grade,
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

    def _extract_all_variables(self, abstract: str, title: str, full_text_xml: Optional[str] = None) -> List[DiagnosticVariable]:
        """Extract all diagnostic variables from text (unlimited scope)"""
        variables = []

        # Combine all available text
        all_text = f"{title} {abstract}"
        if full_text_xml:
            # Parse XML to extract readable text
            full_text = self._extract_text_from_xml(full_text_xml)
            all_text += f" {full_text}"

        # Extract variables by type
        for var_type, keywords in self.variable_patterns['variable_types'].items():
            type_variables = self._extract_variables_by_type(all_text, var_type, keywords)
            variables.extend(type_variables)

        # Extract performance metrics for each variable
        for variable in variables:
            variable.performance = self._extract_performance_metrics(all_text, variable.variable_name)

        # Remove duplicates and filter relevant variables
        variables = self._deduplicate_variables(variables)
        variables = [v for v in variables if self._is_relevant_variable(v)]

        return variables

    def _extract_text_from_xml(self, xml_content: str) -> str:
        """Extract readable text from PMC XML"""
        try:
            root = ET.fromstring(xml_content)

            # Extract text from various sections
            text_parts = []

            # Abstract
            for abstract in root.findall('.//abstract'):
                text_parts.append(ET.tostring(abstract, method='text', encoding='unicode'))

            # Body text
            for body in root.findall('.//body'):
                text_parts.append(ET.tostring(body, method='text', encoding='unicode'))

            # Tables (important for performance metrics)
            for table in root.findall('.//table'):
                text_parts.append(ET.tostring(table, method='text', encoding='unicode'))

            # Figure captions
            for caption in root.findall('.//caption'):
                text_parts.append(ET.tostring(caption, method='text', encoding='unicode'))

            return " ".join(text_parts)

        except ET.ParseError:
            return ""

    def _extract_variables_by_type(self, text: str, var_type: str, keywords: List[str]) -> List[DiagnosticVariable]:
        """Extract variables of a specific type"""
        variables = []
        text_lower = text.lower()

        # Look for mentions of keywords in context
        for keyword in keywords:
            if keyword.lower() in text_lower:
                # Extract context around the keyword
                contexts = self._extract_context(text, keyword)

                for context in contexts:
                    variable = self._parse_variable_from_context(context, var_type, keyword)
                    if variable:
                        variables.append(variable)

        return variables

    def _extract_context(self, text: str, keyword: str, window: int = 150) -> List[str]:
        """Extract context windows around keywords"""
        contexts = []
        keyword_lower = keyword.lower()
        text_lower = text.lower()

        start = 0
        while True:
            pos = text_lower.find(keyword_lower, start)
            if pos == -1:
                break

            # Extract window around the keyword
            start_pos = max(0, pos - window)
            end_pos = min(len(text), pos + len(keyword) + window)
            context = text[start_pos:end_pos]
            contexts.append(context)

            start = pos + 1

        return contexts

    def _parse_variable_from_context(self, context: str, var_type: str, keyword: str) -> Optional[DiagnosticVariable]:
        """Parse a diagnostic variable from context"""

        # Extract variable name (look for specific patterns)
        variable_name = self._extract_variable_name(context, keyword)
        if not variable_name:
            return None

        # Extract definition/description
        definition = self._extract_definition(context, variable_name)

        # Extract units
        units = self._extract_units(context)

        # Extract thresholds
        thresholds = self._extract_thresholds(context)

        # Determine directionality
        directionality = self._determine_directionality(context, var_type)

        # Create canonical name if possible
        variable_canonical = self._create_canonical_name(variable_name, var_type)

        return DiagnosticVariable(
            variable_name=variable_name,
            variable_canonical=variable_canonical,
            variable_type=var_type,
            definition=definition,
            units=units,
            thresholds=thresholds,
            directionality=directionality,
            performance=[]  # Will be filled separately
        )

    def _extract_variable_name(self, context: str, keyword: str) -> Optional[str]:
        """Extract the specific variable name from context"""

        # Common patterns for variable names
        patterns = [
            rf'({keyword}[^.,:;]*?)(?:[.,:;]|\sand\s|\sor\s)',
            rf'({keyword}\s+[^.,:;]*?)(?:[.,:;]|\sand\s|\sor\s)',
            rf'([^.,:;]*?{keyword}[^.,:;]*?)(?:[.,:;]|\sand\s|\sor\s)',
        ]

        for pattern in patterns:
            match = re.search(pattern, context, re.IGNORECASE)
            if match:
                var_name = match.group(1).strip()
                if len(var_name) > 3 and len(var_name) < 100:  # Reasonable length
                    return var_name

        return keyword  # Fallback to keyword

    def _extract_definition(self, context: str, variable_name: str) -> Optional[str]:
        """Extract definition or description of the variable"""

        # Look for definitions after common patterns
        def_patterns = [
            rf'{re.escape(variable_name)}\s*[:\(]([^)]*?)\)',
            rf'{re.escape(variable_name)}\s*defined as\s*([^.;]*)',
            rf'{re.escape(variable_name)}\s*was\s*([^.;]*)',
        ]

        for pattern in def_patterns:
            match = re.search(pattern, context, re.IGNORECASE)
            if match:
                definition = match.group(1).strip()
                if len(definition) > 5:
                    return definition

        return None

    def _extract_units(self, context: str) -> Optional[str]:
        """Extract units from context"""

        # Common medical units
        unit_patterns = [
            r'(\d+(?:\.\d+)?)\s*(ng/L|mg/dL|mmol/L|mU/mL|pg/mL|IU/L|beats/min|mmHg|°C|°F)',
            r'(\w+/\w+|\w+)',  # General unit pattern
        ]

        for pattern in unit_patterns:
            match = re.search(pattern, context)
            if match:
                return match.group(2) if len(match.groups()) > 1 else match.group(1)

        return None

    def _extract_thresholds(self, context: str) -> List[str]:
        """Extract all thresholds mentioned in context"""
        thresholds = []

        for pattern in self.variable_patterns['thresholds']:
            matches = re.finditer(pattern, context, re.IGNORECASE)
            for match in matches:
                threshold = match.group(0).strip()
                if threshold and threshold not in thresholds:
                    thresholds.append(threshold)

        return thresholds

    def _determine_directionality(self, context: str, var_type: str) -> Optional[str]:
        """Determine the directionality of the variable"""

        context_lower = context.lower()

        # Presence/absence patterns
        if any(word in context_lower for word in ['present', 'absence', 'positive', 'negative']):
            if 'present' in context_lower or 'positive' in context_lower:
                return 'present'
            else:
                return 'absent'

        # Risk direction patterns
        if any(word in context_lower for word in ['higher', 'elevated', 'increased']):
            return 'higher_is_risk'
        elif any(word in context_lower for word in ['lower', 'decreased', 'reduced']):
            return 'lower_is_risk'
        elif any(word in context_lower for word in ['abnormal', 'pathologic']):
            return 'abnormal_is_risk'

        return None

    def _create_canonical_name(self, variable_name: str, var_type: str) -> Optional[str]:
        """Create a normalized canonical name for common variables"""

        canonical_mappings = {
            'troponin': ['troponin', 'tn', 'tni', 'tnt', 'hs-troponin', 'cardiac troponin'],
            'st_elevation': ['st elevation', 'st-elevation', 'ste', 'stemi'],
            'd_dimer': ['d-dimer', 'd dimer', 'ddimer'],
            'heart_rate': ['heart rate', 'hr', 'pulse rate'],
            'blood_pressure': ['blood pressure', 'bp', 'systolic', 'diastolic'],
            'chest_pain': ['chest pain', 'cp', 'chest discomfort'],
        }

        var_lower = variable_name.lower()
        for canonical, variants in canonical_mappings.items():
            if any(variant in var_lower for variant in variants):
                return canonical

        return None

    def _extract_performance_metrics(self, text: str, variable_name: str) -> List[PerformanceMetric]:
        """Extract all performance metrics for a specific variable"""
        metrics = []

        # Look for performance metrics in context of the variable
        for measure, patterns in self.variable_patterns['performance_measures'].items():
            for pattern in patterns:
                matches = re.finditer(pattern, text, re.IGNORECASE)
                for match in matches:
                    value = float(match.group(1))

                    # Convert percentage to decimal if needed
                    if value > 1 and measure in ['sensitivity', 'specificity', 'ppv', 'npv', 'accuracy']:
                        value = value / 100

                    ci_95 = match.group(2) if len(match.groups()) > 1 and match.group(2) else None

                    # Extract additional context
                    context = self._extract_metric_context(text, match.start(), match.end())

                    metric = PerformanceMetric(
                        measure=measure,
                        value=value,
                        ci_95=ci_95,
                        n_total=context.get('n_total'),
                        n_events=context.get('n_events'),
                        time_window=context.get('time_window'),
                        subgroup=context.get('subgroup'),
                        setting=context.get('setting')
                    )
                    metrics.append(metric)

        # Compute derived metrics if possible
        metrics.extend(self._compute_derived_metrics(metrics))

        return metrics

    def _extract_metric_context(self, text: str, start: int, end: int) -> Dict[str, Optional[Union[str, int]]]:
        """Extract context around a performance metric"""

        # Extract window around the metric
        window_start = max(0, start - 200)
        window_end = min(len(text), end + 200)
        context = text[window_start:window_end]

        result = {
            'n_total': None,
            'n_events': None,
            'time_window': None,
            'subgroup': None,
            'setting': None
        }

        # Extract sample sizes
        n_patterns = [
            r'n\s*=\s*(\d+)',
            r'N\s*=\s*(\d+)',
            r'(\d+)\s*patients',
            r'(\d+)\s*subjects'
        ]

        for pattern in n_patterns:
            match = re.search(pattern, context)
            if match:
                result['n_total'] = int(match.group(1))
                break

        # Extract time windows
        time_patterns = [
            r'(\d+)\s*hour',
            r'(\d+)\s*h\b',
            r'triage',
            r'admission',
            r'presentation'
        ]

        for pattern in time_patterns:
            match = re.search(pattern, context, re.IGNORECASE)
            if match:
                result['time_window'] = match.group(0)
                break

        # Extract settings
        setting_patterns = [
            r'emergency department',
            r'\bED\b',
            r'inpatient',
            r'outpatient',
            r'ICU',
            r'chest pain unit'
        ]

        for pattern in setting_patterns:
            match = re.search(pattern, context, re.IGNORECASE)
            if match:
                result['setting'] = match.group(0)
                break

        return result

    def _compute_derived_metrics(self, metrics: List[PerformanceMetric]) -> List[PerformanceMetric]:
        """Compute derived metrics from existing ones"""
        derived = []

        # Find sensitivity and specificity to compute likelihood ratios
        sensitivity = None
        specificity = None

        for metric in metrics:
            if metric.measure == 'sensitivity':
                sensitivity = metric.value
            elif metric.measure == 'specificity':
                specificity = metric.value

        if sensitivity is not None and specificity is not None:
            # Compute LR+ and LR-
            if specificity != 1.0:
                lr_pos = sensitivity / (1 - specificity)
                derived.append(PerformanceMetric(
                    measure='lr_pos',
                    value=lr_pos,
                    ci_95=None,
                    n_total=None,
                    n_events=None,
                    time_window=None,
                    subgroup=None,
                    setting=None
                ))

            if sensitivity != 0.0:
                lr_neg = (1 - sensitivity) / specificity
                derived.append(PerformanceMetric(
                    measure='lr_neg',
                    value=lr_neg,
                    ci_95=None,
                    n_total=None,
                    n_events=None,
                    time_window=None,
                    subgroup=None,
                    setting=None
                ))

        return derived

    def _deduplicate_variables(self, variables: List[DiagnosticVariable]) -> List[DiagnosticVariable]:
        """Remove duplicate variables"""
        seen = set()
        unique_vars = []

        for var in variables:
            # Create a key for deduplication
            key = (var.variable_name.lower().strip(), var.variable_type)
            if key not in seen:
                seen.add(key)
                unique_vars.append(var)

        return unique_vars

    def _is_relevant_variable(self, variable: DiagnosticVariable) -> bool:
        """Check if a variable is relevant for diagnostic purposes"""

        # Must have a reasonable name
        if len(variable.variable_name) < 3:
            return False

        # Must have either performance metrics or thresholds
        if not variable.performance and not variable.thresholds:
            return False

        # Filter out generic or non-diagnostic terms
        generic_terms = ['study', 'analysis', 'method', 'conclusion', 'background']
        if any(term in variable.variable_name.lower() for term in generic_terms):
            return False

        return True

    def _meets_quality_criteria(self, article: Article) -> bool:
        """Check if article meets quality inclusion criteria"""

        # Must not be retracted
        if article.is_retracted:
            return False

        # Must have acceptable publication type or be high-quality
        acceptable_types = {
            'guideline', 'systematic_review', 'meta_analysis', 'rct', 'cohort', 'case_control'
        }

        if article.quality_grade not in acceptable_types and article.quality_grade != 'case_report':
            return False

        # Must report diagnostic performance for target disease
        has_diagnostic_performance = any(
            len(var.performance) > 0 for var in article.variables
        )

        is_high_quality = article.quality_grade in ['guideline', 'systematic_review', 'meta_analysis']

        if not (has_diagnostic_performance or is_high_quality):
            return False

        return True

    def scrape_diagnosis(self, dx_code: str, max_articles: int = 200) -> List[Article]:
        """Scrape articles for a specific diagnosis with unlimited variable extraction"""
        if dx_code not in self.diagnoses:
            logger.error(f"Unknown diagnosis code: {dx_code}")
            return []

        logger.info(f"Scraping evidence for {self.diagnoses[dx_code]} ({dx_code})")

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
                    if not article:
                        continue

                    # Extract all variables from abstract/title
                    article.variables = self._extract_all_variables(
                        article.abstract_text, article.title
                    )

                    # Check quality criteria before including
                    if self._meets_quality_criteria(article):
                        articles.append(article)

                # Check for PMC links and fetch full-text
                pmid_to_pmcid = self.elink_pmc(batch_pmids)

                # Update articles with PMC info and re-extract variables from full-text
                for article in articles[-len(batch_pmids):]:
                    if article.pmid in pmid_to_pmcid:
                        article.pmcid = pmid_to_pmcid[article.pmid]
                        article.is_pmc_oa = True

                        # Fetch full-text if available
                        pmc_data = self.efetch_pmc([article.pmcid])
                        if article.pmcid in pmc_data:
                            article.full_text_xml, article.oa_license = pmc_data[article.pmcid]

                            # Re-extract variables with full-text
                            if article.full_text_xml:
                                article.variables = self._extract_all_variables(
                                    article.abstract_text, article.title, article.full_text_xml
                                )

                    # Try Europe PMC as fallback for OA content
                    if not article.is_pmc_oa:
                        europe_data = self.query_europe_pmc(article.pmid)
                        if europe_data and europe_data.get('isOpenAccess', False):
                            article.is_pmc_oa = True
                            article.retrieval_source = "europe_pmc"
                            article.oa_license = europe_data.get('license', 'unknown')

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
            filename = f"open_ended_evidence_{timestamp}.json"

        # Convert articles to dict format for JSON serialization
        articles_dict = []
        for article in self.articles:
            article_dict = asdict(article)
            # Convert nested objects to dicts
            article_dict['variables'] = []
            for var in article.variables:
                var_dict = asdict(var)
                var_dict['performance'] = [asdict(perf) for perf in var.performance]
                article_dict['variables'].append(var_dict)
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
            'total_variables': 0,
            'variables_by_type': {},
            'performance_metrics_count': 0,
            'pmc_oa_articles': 0,
            'retracted_articles': 0,
            'unique_variable_names': set()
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

            # Variable analysis
            summary['total_variables'] += len(article.variables)

            for var in article.variables:
                # By variable type
                var_type = var.variable_type
                if var_type not in summary['variables_by_type']:
                    summary['variables_by_type'][var_type] = 0
                summary['variables_by_type'][var_type] += 1

                # Unique variable names
                summary['unique_variable_names'].add(var.variable_name.lower())

                # Performance metrics
                summary['performance_metrics_count'] += len(var.performance)

            if article.is_pmc_oa:
                summary['pmc_oa_articles'] += 1

            if article.is_retracted:
                summary['retracted_articles'] += 1

        # Convert set to count for JSON serialization
        summary['unique_variables_count'] = len(summary['unique_variable_names'])
        del summary['unique_variable_names']

        return summary

    def analyze_variable_coverage(self) -> Dict[str, Any]:
        """Analyze variable coverage across diagnoses"""
        variable_analysis = {
            'by_diagnosis': {},
            'by_type': {},
            'common_variables': {},
            'thresholds_analysis': {}
        }

        for article in self.articles:
            dx = article.dx_code
            if dx not in variable_analysis['by_diagnosis']:
                variable_analysis['by_diagnosis'][dx] = {
                    'total_variables': 0,
                    'variable_types': {},
                    'common_names': {}
                }

            for var in article.variables:
                # Count by diagnosis
                variable_analysis['by_diagnosis'][dx]['total_variables'] += 1

                var_type = var.variable_type
                if var_type not in variable_analysis['by_diagnosis'][dx]['variable_types']:
                    variable_analysis['by_diagnosis'][dx]['variable_types'][var_type] = 0
                variable_analysis['by_diagnosis'][dx]['variable_types'][var_type] += 1

                # Common variable names
                var_name = var.variable_name.lower()
                if var_name not in variable_analysis['by_diagnosis'][dx]['common_names']:
                    variable_analysis['by_diagnosis'][dx]['common_names'][var_name] = 0
                variable_analysis['by_diagnosis'][dx]['common_names'][var_name] += 1

                # Overall variable type analysis
                if var_type not in variable_analysis['by_type']:
                    variable_analysis['by_type'][var_type] = 0
                variable_analysis['by_type'][var_type] += 1

                # Common variables across all diagnoses
                if var_name not in variable_analysis['common_variables']:
                    variable_analysis['common_variables'][var_name] = 0
                variable_analysis['common_variables'][var_name] += 1

                # Threshold analysis
                if var.thresholds:
                    for threshold in var.thresholds:
                        if var_name not in variable_analysis['thresholds_analysis']:
                            variable_analysis['thresholds_analysis'][var_name] = []
                        variable_analysis['thresholds_analysis'][var_name].append(threshold)

        return variable_analysis


def main():
    """Main function to run the open-ended evidence scraper"""
    import argparse

    parser = argparse.ArgumentParser(description='Open-ended PubMed/PMC Evidence Scraper')
    parser.add_argument('--api-key', help='NCBI API key for higher rate limits')
    parser.add_argument('--email', default='evidence.scraper@research.local',
                       help='Contact email for NCBI')
    parser.add_argument('--diagnosis', help='Specific diagnosis to scrape (default: all)')
    parser.add_argument('--max-articles', type=int, default=200,
                       help='Maximum articles per diagnosis')
    parser.add_argument('--output', help='Output filename (default: auto-generated)')
    parser.add_argument('--analyze', action='store_true',
                       help='Generate detailed variable analysis')

    args = parser.parse_args()

    # Initialize scraper
    scraper = OpenEndedEvidenceScraper(api_key=args.api_key, email=args.email)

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
        print(f"Total variables extracted: {summary['total_variables']}")
        print(f"Unique variables: {summary['unique_variables_count']}")
        print(f"Performance metrics: {summary['performance_metrics_count']}")
        print(f"PMC OA articles: {summary['pmc_oa_articles']}")

        print(f"\nBy diagnosis:")
        for dx, count in summary['by_diagnosis'].items():
            print(f"  {dx}: {count} articles")

        print(f"\nBy variable type:")
        for var_type, count in summary['variables_by_type'].items():
            print(f"  {var_type}: {count} variables")

        print(f"\nBy quality grade:")
        for grade, count in summary['by_quality_grade'].items():
            print(f"  {grade}: {count} articles")

        if args.analyze:
            # Generate detailed variable analysis
            analysis = scraper.analyze_variable_coverage()
            analysis_file = output_file.replace('.json', '_analysis.json')
            with open(analysis_file, 'w', encoding='utf-8') as f:
                json.dump(analysis, f, indent=2, ensure_ascii=False)
            print(f"\nDetailed analysis saved to: {analysis_file}")

        print(f"\nResults saved to: {output_file}")

    except KeyboardInterrupt:
        logger.info("Scraping interrupted by user")
    except Exception as e:
        logger.error(f"Scraping failed: {e}")


if __name__ == "__main__":
    main()