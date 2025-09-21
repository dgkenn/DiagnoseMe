#!/usr/bin/env python3
"""
Chest Pain Evidence Scraper (PubMed/PMC-OA) — 14 Dx, Max Feature Sets

Fixed implementation with specified feature inventories and NDJSON output.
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
import os

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

@dataclass
class DiagnosticPerformance:
    """Structure for diagnostic performance metrics"""
    feature_name: str
    measure: str  # sensitivity, specificity, ppv, npv, lr_pos, lr_neg, dor
    value: float
    ci_95: Optional[str]
    n_total: Optional[int]
    n_events: Optional[int]
    setting: Optional[str]
    time_window: Optional[str]
    subgroup: Optional[str]
    threshold: Optional[str]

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

class ChestPainEvidenceScraperFixed:
    """Fixed chest pain evidence scraper with specified feature inventories"""

    def __init__(self, api_key: str = "75080d5c230ad16abe97b1b3a27051e02908", email: str = "dgkenn@bu.edu"):
        self.api_key = api_key
        self.email = email
        self.base_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
        self.europe_pmc_url = "https://www.ebi.ac.uk/europepmc/webservices/rest"
        self.rate_limit = 10  # With API key
        self.last_request_time = 0
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': f'ChestPainEvidenceScraperFixed/1.0 ({email})'
        })

        # 14 diagnosis codes with maximal feature inventories
        self.diagnoses = {
            'acs': {
                'name': 'Acute Coronary Syndrome / MI',
                'features': [
                    # Symptoms
                    'exertional pressure', 'rest pain unprovoked', 'radiation to left arm',
                    'radiation to jaw', 'diaphoresis', 'nausea/vomiting', 'dyspnea',
                    'crescendo pattern', 'prolonged pain >20–30 min',
                    # Exam
                    'S4 or new murmur of MR', 'hypotension', 'signs of heart failure',
                    # ECG
                    'ST elevation with reciprocity', 'new LBBB', 'ST depression',
                    'T-wave inversion', 'hyperacute T-waves', 'transient ST changes',
                    # Biomarkers
                    'elevated troponin', 'dynamic troponin delta', 'CK-MB elevation',
                    # Risk/temporal
                    'age >50', 'known CAD', 'diabetes', 'smoking', 'hyperlipidemia',
                    'pain triggered by exertion', 'relief with nitro',
                    # Imaging
                    'regional wall motion abnormality', 'perfusion defect', 'coronary occlusion'
                ]
            },
            'gerd': {
                'name': 'GERD/Esophagitis',
                'features': [
                    # Symptoms
                    'heartburn', 'burning retrosternal pain', 'postprandial worsening',
                    'nocturnal symptoms', 'regurgitation', 'sour/bitter taste',
                    # Response
                    'antacid response', 'PPI response trial', 'pain worse lying down',
                    'pain with bending',
                    # Associated
                    'dysphagia/odynophagia', 'chronic cough', 'hoarseness',
                    # Exam
                    'epigastric tenderness',
                    # Tests
                    'pH monitoring positive', 'endoscopic esophagitis', 'response to PPI test',
                    # Risk
                    'obesity', 'large meals', 'hiatal hernia', 'medications lowering LES tone'
                ]
            },
            'pe': {
                'name': 'Pulmonary Embolism',
                'features': [
                    # Symptoms
                    'sudden dyspnea', 'pleuritic chest pain', 'hemoptysis', 'syncope',
                    'cough', 'calf pain',
                    # Exam/vitals
                    'tachycardia', 'tachypnea', 'hypoxemia', 'unilateral leg swelling',
                    'calf tenderness', 'fever low-grade',
                    # Risk factors
                    'recent surgery', 'immobilization', 'active cancer', 'pregnancy/postpartum',
                    'OCP/estrogen', 'prior VTE', 'long-haul travel',
                    # Scores/labs
                    'Wells score', 'Geneva score', 'D-dimer positive', 'troponin elevation',
                    # Imaging
                    'CTPA positive', 'V/Q mismatch', 'DVT on compression ultrasound',
                    'RV strain on echo'
                ]
            },
            'costochondritis': {
                'name': 'Costochondritis / MSK chest wall pain',
                'features': [
                    # Symptoms
                    'localized chest wall pain', 'pain with movement', 'pain with deep inspiration',
                    'non-exertional sharp pain',
                    # Exam
                    'reproducible with palpation', 'costochondral tenderness', 'swelling (Tietze)',
                    'muscle strain tenderness',
                    # Negative cues
                    'no back-radiating tearing pain', 'normal cardiopulmonary exam',
                    # Response
                    'improvement with NSAIDs', 'heat/ice benefit',
                    # Risk
                    'overuse/strain', 'cough-related strain'
                ]
            },
            'aortic_dissection': {
                'name': 'Aortic Dissection',
                'features': [
                    # Symptoms
                    'sudden severe chest pain', 'tearing/ripping quality', 'radiation to back',
                    'migrating pain', 'syncope', 'neurologic deficits',
                    # Exam
                    'pulse deficit', 'blood pressure differential >20 mmHg',
                    'new diastolic murmur of AR', 'focal neuro signs', 'hypotension/shock',
                    # Imaging
                    'CTA with intimal flap', 'TEE positive', 'MRI positive',
                    'widened mediastinum on CXR',
                    # Risk
                    'Marfan/Loeys-Dietz', 'bicuspid aortic valve', 'uncontrolled hypertension',
                    'pregnancy/postpartum', 'cocaine/amphetamines',
                    # ECG
                    'ECG often nonspecific', 'ST changes do not exclude'
                ]
            },
            'vasospastic_angina': {
                'name': 'Vasospastic (Prinzmetal) Angina',
                'features': [
                    # Symptoms
                    'rest pain', 'nocturnal/early morning episodes', 'transient episodes minutes',
                    'hyperventilation/cold-triggered',
                    # Response
                    'prompt nitroglycerin relief', 'response to calcium channel blockers',
                    # ECG
                    'transient ST elevation during pain', 'normalization when pain resolves',
                    'ventricular arrhythmias during episodes',
                    # Risk
                    'smoking', 'cocaine exposure',
                    # Provocation
                    'ergonovine or acetylcholine spasm test positive'
                ]
            },
            'stimulant_ischemia': {
                'name': 'Cocaine/Amphetamine Ischemia',
                'features': [
                    # Symptoms
                    'chest pain within hours of stimulant use', 'palpitations', 'anxiety',
                    'severe headache with HTN',
                    # Vitals/exam
                    'severe hypertension', 'tachycardia', 'diaphoresis', 'agitation',
                    # ECG
                    'ischemic ST-T changes', 'ST elevation possible', 'arrhythmias',
                    # Biomarkers
                    'elevated troponin', 'CK elevation',
                    # Risk/context
                    'recent cocaine/amphetamine documented', 'concomitant vasospasm risk',
                    'beta-blocker unopposed alpha considerations'
                ]
            },
            'pericarditis': {
                'name': 'Pericarditis / Myopericarditis',
                'features': [
                    # Symptoms
                    'sharp pleuritic chest pain', 'worse when supine', 'better sitting forward',
                    'post-viral onset', 'fever possible',
                    # Exam
                    'pericardial friction rub', 'pericardial knock absent', 'signs of effusion',
                    # ECG
                    'diffuse ST elevation', 'PR depression', "Spodick's sign",
                    'normalization over days',
                    # Labs
                    'elevated inflammatory markers', 'troponin mildly elevated in myopericarditis',
                    # Imaging
                    'pericardial effusion on echo', 'late gadolinium enhancement',
                    # Risk
                    'recent viral illness', 'autoimmune disease', 'uremia'
                ]
            },
            'myocarditis': {
                'name': 'Myocarditis',
                'features': [
                    # Symptoms
                    'chest pain after viral prodrome', 'dyspnea', 'palpitations', 'fatigue',
                    # ECG
                    'diffuse ST-T changes', 'arrhythmias', 'AV block',
                    # Biomarkers
                    'elevated troponin (non-ischemic pattern)', 'elevated BNP',
                    # Imaging
                    'cardiac MRI with myocardial edema or LGE', 'reduced EF new',
                    # Labs
                    'elevated inflammatory markers', 'viral serologies',
                    # Risk
                    'recent infection', 'autoimmune', 'checkpoint inhibitors'
                ]
            },
            'takotsubo': {
                'name': 'Takotsubo Cardiomyopathy',
                'features': [
                    # Symptoms
                    'acute chest pain or dyspnea after emotional/physical stress',
                    # ECG
                    'ST elevation or T-wave inversion', 'QT prolongation',
                    # Biomarkers
                    'modest troponin elevation', 'BNP disproportionately high vs troponin',
                    # Imaging
                    'apical ballooning on ventriculography or echo',
                    'normal coronaries on angiography',
                    'MRI showing edema without scar pattern of MI',
                    # Risk
                    'post-menopausal female', 'recent major stressor'
                ]
            },
            'outflow_obstruction': {
                'name': 'Aortic Stenosis / HOCM',
                'features': [
                    # Symptoms
                    'exertional chest pain', 'exertional syncope', 'dyspnea on exertion',
                    # Exam
                    'harsh crescendo-decrescendo systolic murmur', 'radiates to carotids',
                    'maneuvers response',
                    # Imaging
                    'echo with high gradient or septal hypertrophy', 'LVOT obstruction',
                    # ECG
                    'LVH with strain pattern',
                    # Risk
                    'older age for AS', 'family history for HCM'
                ]
            },
            'pneumothorax': {
                'name': 'Pneumothorax',
                'features': [
                    # Symptoms
                    'sudden unilateral pleuritic pain', 'dyspnea', 'chest tightness',
                    # Exam
                    'decreased/absent breath sounds', 'hyperresonance', 'tracheal deviation',
                    'subcutaneous emphysema',
                    # Imaging
                    'CXR visceral pleural line', 'ultrasound lung point or absent lung sliding',
                    'CT confirmation',
                    # Risk
                    'tall thin male', 'COPD/asthma', 'trauma', 'procedures', 'cystic lung disease'
                ]
            },
            'pneumonia': {
                'name': 'Pneumonia',
                'features': [
                    # Symptoms
                    'fever', 'productive cough', 'pleuritic chest pain', 'dyspnea',
                    # Exam
                    'focal crackles', 'bronchial breath sounds', 'egophony',
                    'dullness to percussion',
                    # Imaging
                    'focal infiltrate/consolidation on CXR or CT',
                    # Labs
                    'leukocytosis', 'elevated CRP/Procalcitonin',
                    # Risk
                    'aspiration risk', 'recent viral illness', 'immunosuppression'
                ]
            },
            'anxiety': {
                'name': 'Anxiety/Panic',
                'features': [
                    # Symptoms
                    'acute episodes with chest tightness', 'racing heart', 'sweating',
                    'trembling', 'shortness of breath', 'fear of dying', 'paresthesias',
                    'derealization',
                    # Context/temporal
                    'stress-triggered', 'situation-bound', 'rapid resolution minutes',
                    'non-exertional',
                    # Negative workup
                    'normal ECG', 'normal troponin', 'normal CXR', 'repeated normal evaluations',
                    # Risk
                    'prior anxiety/panic', 'hyperventilation patterns', 'caffeine/stimulant use'
                ]
            }
        }

        # Create search templates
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

    def _create_search_templates(self) -> Dict[str, List[str]]:
        """Create search query templates for each diagnosis"""
        templates = {}

        # Define MeSH terms and synonyms for each diagnosis
        search_terms = {
            'acs': {
                'mesh': '"Myocardial Infarction"[MeSH Terms] OR "Acute Coronary Syndrome"[MeSH Terms]',
                'tiab': '"acute coronary syndrome"[Title/Abstract] OR ACS[Title/Abstract] OR "myocardial infarction"[Title/Abstract] OR STEMI[Title/Abstract] OR NSTEMI[Title/Abstract]',
                'features': 'electrocardiogram[Title/Abstract] OR "ST segment"[Title/Abstract] OR troponin[Title/Abstract] OR "chest pain"[Title/Abstract]'
            },
            'gerd': {
                'mesh': '"Gastroesophageal Reflux"[MeSH Terms] OR "Esophagitis"[MeSH Terms]',
                'tiab': 'GERD[Title/Abstract] OR "gastroesophageal reflux"[Title/Abstract] OR esophagitis[Title/Abstract] OR heartburn[Title/Abstract]',
                'features': 'antacid[Title/Abstract] OR "proton pump"[Title/Abstract] OR "PPI"[Title/Abstract] OR heartburn[Title/Abstract]'
            },
            'pe': {
                'mesh': '"Pulmonary Embolism"[MeSH Terms]',
                'tiab': '"pulmonary embolism"[Title/Abstract] OR "pulmonary emboli"[Title/Abstract] OR PE[Title/Abstract]',
                'features': '"D-dimer"[Title/Abstract] OR Wells[Title/Abstract] OR Geneva[Title/Abstract] OR CTPA[Title/Abstract]'
            },
            'costochondritis': {
                'mesh': '"Chest Pain"[MeSH Terms] OR "Musculoskeletal Pain"[MeSH Terms]',
                'tiab': 'costochondritis[Title/Abstract] OR "chest wall pain"[Title/Abstract] OR "musculoskeletal chest pain"[Title/Abstract]',
                'features': 'palpation[Title/Abstract] OR tenderness[Title/Abstract] OR reproducible[Title/Abstract]'
            },
            'aortic_dissection': {
                'mesh': '"Aortic Dissection"[MeSH Terms]',
                'tiab': '"aortic dissection"[Title/Abstract] OR "aortic rupture"[Title/Abstract]',
                'features': 'tearing[Title/Abstract] OR "pulse deficit"[Title/Abstract] OR "blood pressure differential"[Title/Abstract]'
            },
            'vasospastic_angina': {
                'mesh': '"Coronary Vasospasm"[MeSH Terms] OR "Angina Pectoris, Variant"[MeSH Terms]',
                'tiab': 'Prinzmetal[Title/Abstract] OR "vasospastic angina"[Title/Abstract] OR "variant angina"[Title/Abstract]',
                'features': 'nitroglycerin[Title/Abstract] OR "calcium channel"[Title/Abstract] OR "ST elevation"[Title/Abstract]'
            },
            'stimulant_ischemia': {
                'mesh': '"Cocaine"[MeSH Terms] OR "Amphetamines"[MeSH Terms]',
                'tiab': 'cocaine[Title/Abstract] OR amphetamine[Title/Abstract] OR stimulant[Title/Abstract]',
                'features': 'ischemia[Title/Abstract] OR "chest pain"[Title/Abstract] OR hypertension[Title/Abstract]'
            },
            'pericarditis': {
                'mesh': '"Pericarditis"[MeSH Terms] OR "Myopericarditis"[MeSH Terms]',
                'tiab': 'pericarditis[Title/Abstract] OR myopericarditis[Title/Abstract]',
                'features': '"friction rub"[Title/Abstract] OR "sitting forward"[Title/Abstract] OR "PR depression"[Title/Abstract]'
            },
            'myocarditis': {
                'mesh': '"Myocarditis"[MeSH Terms]',
                'tiab': 'myocarditis[Title/Abstract] OR "myocardial inflammation"[Title/Abstract]',
                'features': 'viral[Title/Abstract] OR troponin[Title/Abstract] OR "cardiac MRI"[Title/Abstract]'
            },
            'takotsubo': {
                'mesh': '"Takotsubo Cardiomyopathy"[MeSH Terms]',
                'tiab': '"takotsubo cardiomyopathy"[Title/Abstract] OR "stress cardiomyopathy"[Title/Abstract] OR "broken heart syndrome"[Title/Abstract]',
                'features': 'stress[Title/Abstract] OR "apical ballooning"[Title/Abstract] OR ventriculography[Title/Abstract]'
            },
            'outflow_obstruction': {
                'mesh': '"Aortic Valve Stenosis"[MeSH Terms] OR "Cardiomyopathy, Hypertrophic"[MeSH Terms]',
                'tiab': '"aortic stenosis"[Title/Abstract] OR HOCM[Title/Abstract] OR "hypertrophic cardiomyopathy"[Title/Abstract]',
                'features': 'murmur[Title/Abstract] OR gradient[Title/Abstract] OR syncope[Title/Abstract]'
            },
            'pneumothorax': {
                'mesh': '"Pneumothorax"[MeSH Terms]',
                'tiab': 'pneumothorax[Title/Abstract] OR "collapsed lung"[Title/Abstract]',
                'features': '"breath sounds"[Title/Abstract] OR "pleural line"[Title/Abstract] OR "lung sliding"[Title/Abstract]'
            },
            'pneumonia': {
                'mesh': '"Pneumonia"[MeSH Terms]',
                'tiab': 'pneumonia[Title/Abstract] OR "lung infection"[Title/Abstract] OR "pulmonary infection"[Title/Abstract]',
                'features': 'infiltrate[Title/Abstract] OR consolidation[Title/Abstract] OR crackles[Title/Abstract]'
            },
            'anxiety': {
                'mesh': '"Panic Disorder"[MeSH Terms] OR "Anxiety Disorders"[MeSH Terms]',
                'tiab': 'anxiety[Title/Abstract] OR panic[Title/Abstract] OR "chest pain anxiety"[Title/Abstract]',
                'features': 'palpitations[Title/Abstract] OR sweating[Title/Abstract] OR stress[Title/Abstract]'
            }
        }

        # Date filter
        date_filter = '"1990/01/01"[PDAT] : "2025/12/31"[PDAT]'

        # Diagnostic focus
        diagnostic_focus = '(diagnosis[Subheading] OR diagnostic*[Title/Abstract] OR sensitivity[Title/Abstract] OR specificity[Title/Abstract] OR "likelihood ratio"[Title/Abstract] OR "predictive value"[Title/Abstract])'

        # Quality filter
        quality_filter = '(Practice Guideline[Publication Type] OR meta-analysis[Publication Type] OR systematic[sb])'

        for dx_code, terms in search_terms.items():
            templates[dx_code] = []

            # MeSH-heavy query
            mesh_query = f"({terms['mesh']}) AND {diagnostic_focus} AND {date_filter}"
            templates[dx_code].append(mesh_query)

            # TiAb-heavy with features
            tiab_query = f"({terms['tiab']}) AND ({terms['features']}) AND (sensitivity[Title/Abstract] OR specificity[Title/Abstract] OR \"likelihood ratio\"[Title/Abstract] OR \"predictive value\"[Title/Abstract]) AND {date_filter}"
            templates[dx_code].append(tiab_query)

            # Quality-focused query
            quality_query = f"({terms['mesh']} OR {terms['tiab']}) AND {quality_filter} AND {date_filter}"
            templates[dx_code].append(quality_query)

        return templates

    def esearch(self, query: str, retmax: int = 200, retstart: int = 0, usehistory: bool = True) -> Optional[List[str]]:
        """Search PubMed using ESearch with history"""
        url = f"{self.base_url}/esearch.fcgi"
        params = {
            'db': 'pubmed',
            'term': query,
            'retmax': str(retmax),
            'retstart': str(retstart),
            'retmode': 'xml',
            'usehistory': 'y' if usehistory else 'n'
        }

        response = self._make_request(url, params)
        if not response:
            return None

        try:
            root = ET.fromstring(response.content)
            pmids = [id_elem.text for id_elem in root.findall('.//Id')]

            # Get total count for pagination
            count_elem = root.find('.//Count')
            total_count = int(count_elem.text) if count_elem is not None else len(pmids)

            logger.info(f"ESearch found {len(pmids)} PMIDs (total: {total_count}) for query: {query[:100]}...")
            return pmids, total_count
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
            xml_content = response.text
            root = ET.fromstring(response.content)

            for pmcid in pmcids:
                license_info = None
                # Look for license information
                for license_elem in root.findall('.//license'):
                    license_type = license_elem.get('license-type', '')
                    if any(term in license_type.lower() for term in ['cc-by', 'open-access', 'creative commons']):
                        license_info = license_type
                        break

                # Only include full text if permissive license
                if license_info and any(term in license_info.lower() for term in ['cc-by', 'open-access']):
                    results[pmcid] = (xml_content, license_info)
                else:
                    results[pmcid] = (None, license_info)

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
        """Extract feature candidates from abstract and title based on diagnosis inventory"""
        if dx_code not in self.diagnoses:
            return []

        text = f"{title} {abstract}".lower()
        features = self.diagnoses[dx_code]['features']
        found_features = []

        # General medical keywords that indicate diagnostic relevance
        general_diagnostic_keywords = [
            'sensitivity', 'specificity', 'diagnostic', 'accuracy', 'predictive',
            'performance', 'detection', 'identification', 'assessment', 'evaluation',
            'prediction', 'risk', 'score', 'criteria', 'algorithm', 'model'
        ]

        # Diagnosis-specific core terms
        dx_core_terms = {
            'acs': ['troponin', 'myocardial', 'coronary', 'chest pain', 'MI', 'ACS', 'ECG', 'ischemia', 'infarction'],
            'gerd': ['reflux', 'heartburn', 'esophageal', 'GERD', 'acid', 'PPI', 'regurgitation'],
            'pe': ['pulmonary embolism', 'PE', 'D-dimer', 'CTPA', 'dyspnea', 'Wells', 'Geneva'],
            'pneumonia': ['pneumonia', 'lung', 'respiratory', 'fever', 'cough', 'CRP', 'PCT', 'procalcitonin'],
            'costochondritis': ['costochondritis', 'chest wall', 'musculoskeletal', 'palpation', 'reproducible'],
            'aortic_dissection': ['aortic dissection', 'dissection', 'aortic', 'chest pain', 'blood pressure'],
            'anxiety': ['anxiety', 'panic', 'stress', 'palpitations', 'psychological', 'psychiatric'],
            'pneumothorax': ['pneumothorax', 'chest x-ray', 'lung', 'air', 'pleural'],
            'pericarditis': ['pericarditis', 'pericardial', 'friction rub', 'ST elevation', 'inflammatory'],
            'myocarditis': ['myocarditis', 'myocardial inflammation', 'viral', 'troponin', 'cardiac MRI'],
            'takotsubo': ['takotsubo', 'stress cardiomyopathy', 'apical ballooning', 'emotional stress'],
            'vasospastic_angina': ['vasospastic angina', 'coronary spasm', 'variant angina', 'Prinzmetal'],
            'stimulant_ischemia': ['stimulant', 'cocaine', 'amphetamine', 'drug-induced', 'substance'],
            'outflow_obstruction': ['aortic stenosis', 'HOCM', 'outflow obstruction', 'murmur', 'gradient']
        }

        # Check if text contains diagnostic relevance AND diagnosis-specific terms
        has_diagnostic_relevance = any(keyword in text for keyword in general_diagnostic_keywords)
        has_dx_relevance = dx_code in dx_core_terms and any(term in text for term in dx_core_terms[dx_code])

        if has_diagnostic_relevance or has_dx_relevance:
            # Use flexible matching for features based on key terms
            for feature in features:
                feature_lower = feature.lower()

                # Direct feature mention
                if feature_lower in text:
                    found_features.append(feature)
                    continue

                # Extract key terms from feature for flexible matching
                feature_words = feature_lower.replace('/', ' ').replace('-', ' ').split()
                key_words = [w for w in feature_words if len(w) > 3 and w not in ['with', 'from', 'pain', 'sign', 'signs']]

                # Check if multiple key words from feature are present
                if len(key_words) >= 2:
                    matches = sum(1 for word in key_words if word in text)
                    if matches >= min(2, len(key_words)):
                        found_features.append(feature)
                elif len(key_words) == 1:
                    # For single key word, check for exact match
                    if key_words[0] in text:
                        found_features.append(feature)

        return found_features

    def _extract_diagnostic_performance(self, text: str, feature_candidates: List[str]) -> List[DiagnosticPerformance]:
        """Extract diagnostic performance metrics from text"""
        performance_data = []

        # Regex patterns for performance metrics
        patterns = {
            'sensitivity': [
                r'sensitivity[:\s]*(\d+(?:\.\d+)?)\s*%?(?:\s*\(([^)]*CI[^)]*([^)]+))\))?',
                r'sens[:\s]*(\d+(?:\.\d+)?)\s*%?(?:\s*\(([^)]*CI[^)]*([^)]+))\))?'
            ],
            'specificity': [
                r'specificity[:\s]*(\d+(?:\.\d+)?)\s*%?(?:\s*\(([^)]*CI[^)]*([^)]+))\))?',
                r'spec[:\s]*(\d+(?:\.\d+)?)\s*%?(?:\s*\(([^)]*CI[^)]*([^)]+))\))?'
            ],
            'ppv': [
                r'positive predictive value[:\s]*(\d+(?:\.\d+)?)\s*%?(?:\s*\(([^)]*CI[^)]*([^)]+))\))?',
                r'PPV[:\s]*(\d+(?:\.\d+)?)\s*%?(?:\s*\(([^)]*CI[^)]*([^)]+))\))?'
            ],
            'npv': [
                r'negative predictive value[:\s]*(\d+(?:\.\d+)?)\s*%?(?:\s*\(([^)]*CI[^)]*([^)]+))\))?',
                r'NPV[:\s]*(\d+(?:\.\d+)?)\s*%?(?:\s*\(([^)]*CI[^)]*([^)]+))\))?'
            ],
            'lr_pos': [
                r'positive likelihood ratio[:\s]*(\d+(?:\.\d+)?)\s*(?:\s*\(([^)]*CI[^)]*([^)]+))\))?',
                r'LR\+[:\s]*(\d+(?:\.\d+)?)\s*(?:\s*\(([^)]*CI[^)]*([^)]+))\))?'
            ],
            'lr_neg': [
                r'negative likelihood ratio[:\s]*(\d+(?:\.\d+)?)\s*(?:\s*\(([^)]*CI[^)]*([^)]+))\))?',
                r'LR-[:\s]*(\d+(?:\.\d+)?)\s*(?:\s*\(([^)]*CI[^)]*([^)]+))\))?'
            ],
            'dor': [
                r'diagnostic odds ratio[:\s]*(\d+(?:\.\d+)?)\s*(?:\s*\(([^)]*CI[^)]*([^)]+))\))?',
                r'DOR[:\s]*(\d+(?:\.\d+)?)\s*(?:\s*\(([^)]*CI[^)]*([^)]+))\))?'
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

                    ci_95 = match.group(3) if len(match.groups()) > 2 and match.group(3) else None

                    # Try to associate with a feature
                    feature_name = feature_candidates[0] if feature_candidates else None

                    # Extract context
                    context = self._extract_metric_context(text, match.start(), match.end())

                    performance_data.append(DiagnosticPerformance(
                        feature_name=feature_name,
                        measure=measure,
                        value=value,
                        ci_95=ci_95,
                        n_total=context.get('n_total'),
                        n_events=context.get('n_events'),
                        setting=context.get('setting'),
                        time_window=context.get('time_window'),
                        subgroup=context.get('subgroup'),
                        threshold=context.get('threshold')
                    ))

        # Compute derived LRs if sens and spec are available
        performance_data.extend(self._compute_derived_lrs(performance_data))

        return performance_data

    def _extract_metric_context(self, text: str, start: int, end: int) -> Dict[str, Any]:
        """Extract context around a performance metric"""
        window_start = max(0, start - 200)
        window_end = min(len(text), end + 200)
        context = text[window_start:window_end]

        result = {
            'n_total': None,
            'n_events': None,
            'time_window': None,
            'subgroup': None,
            'setting': None,
            'threshold': None
        }

        # Extract sample sizes
        n_patterns = [r'n\s*=\s*(\d+)', r'N\s*=\s*(\d+)', r'(\d+)\s*patients']
        for pattern in n_patterns:
            match = re.search(pattern, context)
            if match:
                result['n_total'] = int(match.group(1))
                break

        # Extract settings
        if any(term in context.lower() for term in ['emergency department', 'ed', 'emergency']):
            result['setting'] = 'ED'
        elif 'icu' in context.lower():
            result['setting'] = 'ICU'

        # Extract time windows
        time_patterns = [r'(\d+)\s*h\b', r'0/1h', r'0/2h', r'triage', r'admission']
        for pattern in time_patterns:
            match = re.search(pattern, context, re.IGNORECASE)
            if match:
                result['time_window'] = match.group(0)
                break

        return result

    def _compute_derived_lrs(self, performance_data: List[DiagnosticPerformance]) -> List[DiagnosticPerformance]:
        """Compute LR+ and LR- from sensitivity and specificity"""
        derived = []

        # Find sens and spec for the same feature
        feature_metrics = {}
        for perf in performance_data:
            if perf.feature_name:
                if perf.feature_name not in feature_metrics:
                    feature_metrics[perf.feature_name] = {}
                feature_metrics[perf.feature_name][perf.measure] = perf

        for feature_name, metrics in feature_metrics.items():
            if 'sensitivity' in metrics and 'specificity' in metrics:
                sens = metrics['sensitivity'].value
                spec = metrics['specificity'].value

                if spec != 1.0:
                    lr_pos = sens / (1 - spec)
                    derived.append(DiagnosticPerformance(
                        feature_name=feature_name,
                        measure='lr_pos',
                        value=lr_pos,
                        ci_95=None,
                        n_total=metrics['sensitivity'].n_total,
                        n_events=None,
                        setting=metrics['sensitivity'].setting,
                        time_window=metrics['sensitivity'].time_window,
                        subgroup=metrics['sensitivity'].subgroup,
                        threshold=metrics['sensitivity'].threshold
                    ))

                if sens != 0.0:
                    lr_neg = (1 - sens) / spec
                    derived.append(DiagnosticPerformance(
                        feature_name=feature_name,
                        measure='lr_neg',
                        value=lr_neg,
                        ci_95=None,
                        n_total=metrics['sensitivity'].n_total,
                        n_events=None,
                        setting=metrics['sensitivity'].setting,
                        time_window=metrics['sensitivity'].time_window,
                        subgroup=metrics['sensitivity'].subgroup,
                        threshold=metrics['sensitivity'].threshold
                    ))

        return derived

    def _meets_quality_criteria(self, article: Article) -> bool:
        """Check if article meets quality inclusion criteria"""
        # Must not be retracted
        if article.is_retracted:
            return False

        # High-quality types always included for context
        if article.quality_grade in ['guideline', 'systematic_review', 'meta_analysis']:
            return True

        # For diagnostic studies, accept if they have either features OR performance data
        has_features = len(article.feature_candidates) > 0
        has_performance = len(article.diagnostic_performance) > 0

        # Accept if article has diagnostic relevance (features or performance metrics)
        return has_features or has_performance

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

            # Search with pagination
            retstart = 0
            articles_per_query = max_articles // len(queries)

            while retstart < articles_per_query:
                search_result = self.esearch(query, retmax=min(200, articles_per_query - retstart), retstart=retstart)
                if not search_result:
                    break

                pmids, total_count = search_result
                if not pmids:
                    break

                # Fetch article metadata in batches
                batch_size = 50
                for j in range(0, len(pmids), batch_size):
                    batch_pmids = pmids[j:j+batch_size]
                    logger.info(f"Processing batch at retstart={retstart}, batch {j//batch_size + 1}")

                    # Fetch PubMed data
                    xml_root = self.efetch_pubmed(batch_pmids)
                    if xml_root is None:
                        continue

                    # Process each article
                    for article_xml in xml_root.findall('.//PubmedArticle'):
                        article = self._extract_article_metadata(article_xml, dx_code, query)
                        if not article:
                            continue

                        # Extract performance metrics
                        article.diagnostic_performance = self._extract_diagnostic_performance(
                            f"{article.title} {article.abstract_text}", article.feature_candidates
                        )

                        # Check quality criteria
                        if self._meets_quality_criteria(article):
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
                                full_text_xml, license_info = pmc_data[article.pmcid]
                                article.oa_license = license_info
                                if full_text_xml:  # Only if permissive license
                                    article.full_text_xml = full_text_xml

                retstart += len(pmids)
                if retstart >= total_count:
                    break

        logger.info(f"Completed scraping for {dx_code}: {len(articles)} articles found")
        return articles

    def save_ndjson(self, articles: List[Article], filename: str) -> str:
        """Save results to NDJSON format (one JSON per line)"""
        with open(filename, 'w', encoding='utf-8') as f:
            for article in articles:
                article_dict = asdict(article)
                # Convert diagnostic_performance objects to dicts
                article_dict['diagnostic_performance'] = [
                    asdict(dp) for dp in article.diagnostic_performance
                ]
                json.dump(article_dict, f, ensure_ascii=False)
                f.write('\n')

        logger.info(f"Saved {len(articles)} articles to NDJSON: {filename}")
        return filename

    def generate_true_counts_report(self, filename: str) -> Dict[str, Any]:
        """Generate true counts report from saved NDJSON data"""
        print("=" * 60)
        print("TRUE COUNTS REPORT (DATA-DRIVEN)")
        print("=" * 60)

        # Read NDJSON file
        articles = []
        try:
            with open(filename, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        article_data = json.loads(line)
                        articles.append(article_data)
        except FileNotFoundError:
            print(f"ERROR: File {filename} not found")
            return {}

        # Initialize counts
        dx_counts = {}
        global_counts = {
            'total_unique_pmids': set(),
            'total_with_performance': 0,
            'total_performance_metrics': 0,
            'measures_count': {
                'sensitivity': 0, 'specificity': 0, 'ppv': 0, 'npv': 0,
                'lr_pos': 0, 'lr_neg': 0, 'dor': 0
            }
        }

        # Process each article
        for article_data in articles:
            dx_code = article_data['dx_code']
            pmid = article_data['pmid']

            # Initialize dx_counts for this diagnosis if not exists
            if dx_code not in dx_counts:
                dx_counts[dx_code] = {
                    'unique_pmids': set(),
                    'with_any_performance_metrics': 0,
                    'measures_count': {
                        'sensitivity': 0, 'specificity': 0, 'ppv': 0, 'npv': 0,
                        'lr_pos': 0, 'lr_neg': 0, 'dor': 0
                    },
                    'feature_coverage': {}
                }

            # Count unique PMIDs
            dx_counts[dx_code]['unique_pmids'].add(pmid)
            global_counts['total_unique_pmids'].add(pmid)

            # Count performance metrics
            performance_metrics = article_data.get('diagnostic_performance', [])
            if performance_metrics:
                dx_counts[dx_code]['with_any_performance_metrics'] += 1
                global_counts['total_with_performance'] += 1

                for metric in performance_metrics:
                    measure = metric['measure']
                    if measure in dx_counts[dx_code]['measures_count']:
                        dx_counts[dx_code]['measures_count'][measure] += 1
                        global_counts['measures_count'][measure] += 1
                        global_counts['total_performance_metrics'] += 1

                    # Count feature coverage
                    feature_name = metric.get('feature_name')
                    if feature_name:
                        if feature_name not in dx_counts[dx_code]['feature_coverage']:
                            dx_counts[dx_code]['feature_coverage'][feature_name] = 0
                        dx_counts[dx_code]['feature_coverage'][feature_name] += 1

        # Print per-diagnosis counts
        has_no_data = []
        for dx_code in self.diagnoses.keys():
            print(f"\n{dx_code.upper()}:")
            if dx_code in dx_counts:
                counts = dx_counts[dx_code]
                unique_pmids = len(counts['unique_pmids'])
                print(f"  unique_pmids: {unique_pmids}")
                print(f"  with_any_performance_metrics: {counts['with_any_performance_metrics']}")

                print(f"  measures_count:")
                for measure, count in counts['measures_count'].items():
                    print(f"    {measure}: {count}")

                if counts['feature_coverage']:
                    print(f"  feature_coverage:")
                    for feature, count in sorted(counts['feature_coverage'].items()):
                        print(f"    {feature}: {count}")
                else:
                    print(f"  feature_coverage: (none)")

                if unique_pmids == 0:
                    has_no_data.append(dx_code)
            else:
                print(f"  NO DATA")
                has_no_data.append(dx_code)

        # Print global totals
        print(f"\nGLOBAL TOTALS:")
        print(f"  total_unique_pmids: {len(global_counts['total_unique_pmids'])}")
        print(f"  total_with_performance: {global_counts['total_with_performance']}")
        print(f"  total_performance_metrics: {global_counts['total_performance_metrics']}")
        print(f"  global_measures_count:")
        for measure, count in global_counts['measures_count'].items():
            print(f"    {measure}: {count}")

        # Exit non-zero if any diagnosis has no data
        if has_no_data:
            print(f"\nERROR: NO DATA for diagnoses: {', '.join(has_no_data)}")
            exit(1)

        return {
            'dx_counts': {dx: {k: list(v) if isinstance(v, set) else v for k, v in counts.items()}
                         for dx, counts in dx_counts.items()},
            'global_counts': {k: list(v) if isinstance(v, set) else v for k, v in global_counts.items()}
        }

    def run_full_scraper(self, max_articles_per_dx: int = 200) -> str:
        """Run the full scraper for all diagnoses and generate report"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        ndjson_filename = f"chest_pain_evidence_{timestamp}.ndjson"

        all_articles = []

        for dx_code in self.diagnoses.keys():
            try:
                logger.info(f"Starting scraping for {dx_code}")
                articles = self.scrape_diagnosis(dx_code, max_articles_per_dx)
                all_articles.extend(articles)
                time.sleep(1)  # Brief pause between diagnoses
            except Exception as e:
                logger.error(f"Error scraping {dx_code}: {e}")
                continue

        # Save to NDJSON
        self.save_ndjson(all_articles, ndjson_filename)

        # Generate true counts report
        counts_report = self.generate_true_counts_report(ndjson_filename)

        return ndjson_filename


def main():
    """Main function"""
    import argparse

    parser = argparse.ArgumentParser(description='Chest Pain Evidence Scraper - Fixed Version')
    parser.add_argument('--diagnosis', help='Specific diagnosis to scrape (default: all)')
    parser.add_argument('--max-articles', type=int, default=200, help='Maximum articles per diagnosis')
    parser.add_argument('--report-only', help='Generate report from existing NDJSON file')

    args = parser.parse_args()

    scraper = ChestPainEvidenceScraperFixed()

    if args.report_only:
        # Generate report from existing file
        scraper.generate_true_counts_report(args.report_only)
    elif args.diagnosis:
        # Scrape single diagnosis
        articles = scraper.scrape_diagnosis(args.diagnosis, args.max_articles)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"chest_pain_{args.diagnosis}_{timestamp}.ndjson"
        scraper.save_ndjson(articles, filename)
        scraper.generate_true_counts_report(filename)
    else:
        # Scrape all diagnoses
        filename = scraper.run_full_scraper(args.max_articles)
        print(f"\nScraping complete. Results saved to: {filename}")


if __name__ == "__main__":
    main()