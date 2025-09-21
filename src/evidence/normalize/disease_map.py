#!/usr/bin/env python3
"""
Disease Mapping for Evidence Normalization
Maps diagnosis strings to standardized codes for adult chest pain
"""

import logging
from typing import Dict, List, Set, Optional
import re

logger = logging.getLogger(__name__)

class DiseaseMapper:
    """Maps diagnosis strings to standardized codes"""

    def __init__(self):
        self.disease_map = self._build_disease_map()
        self.canonical_diseases = set(self.disease_map.values())

    def _build_disease_map(self) -> Dict[str, str]:
        """Build mapping from diagnosis terms to canonical codes"""

        # Standard chest pain diagnoses for adults
        mappings = {
            "acs_mi": [
                "acute coronary syndrome", "ACS", "myocardial infarction", "MI",
                "heart attack", "STEMI", "NSTEMI", "unstable angina"
            ],

            "aortic_dissection": [
                "aortic dissection", "dissecting aneurysm", "aortic tear",
                "Stanford A", "Stanford B", "DeBakey"
            ],

            "pe": [
                "pulmonary embolism", "PE", "pulmonary embolus",
                "blood clot lung", "thromboembolic disease"
            ],

            "pneumothorax": [
                "pneumothorax", "PTX", "collapsed lung", "air pleural space",
                "tension pneumothorax"
            ],

            "pericarditis": [
                "pericarditis", "myopericarditis", "pericardial inflammation",
                "viral pericarditis", "idiopathic pericarditis"
            ],

            "gerd": [
                "GERD", "gastroesophageal reflux", "acid reflux", "heartburn",
                "esophagitis", "reflux disease"
            ],

            "costochondritis": [
                "costochondritis", "chest wall pain", "musculoskeletal",
                "Tietze syndrome", "costal cartilage"
            ],

            "pneumonia": [
                "pneumonia", "lung infection", "community acquired pneumonia",
                "CAP", "bacterial pneumonia", "viral pneumonia"
            ],

            "anxiety": [
                "anxiety", "panic attack", "panic disorder", "stress",
                "psychogenic", "functional chest pain"
            ],

            "stable_angina": [
                "stable angina", "chronic angina", "effort angina",
                "exertional angina", "typical angina"
            ],

            "variant_angina": [
                "variant angina", "Prinzmetal angina", "vasospastic angina",
                "coronary spasm"
            ],

            "aortic_stenosis": [
                "aortic stenosis", "AS", "valvular disease",
                "aortic valve stenosis"
            ],

            "hypertrophic_cardiomyopathy": [
                "hypertrophic cardiomyopathy", "HOCM", "HCM",
                "asymmetric septal hypertrophy"
            ],

            "esophageal_spasm": [
                "esophageal spasm", "diffuse esophageal spasm",
                "nutcracker esophagus", "esophageal motility"
            ]
        }

        # Create reverse mapping
        disease_map = {}
        for canonical, terms in mappings.items():
            # Add the canonical code itself
            disease_map[canonical] = canonical

            # Add all terms
            for term in terms:
                disease_map[term.lower()] = canonical

        return disease_map

    def map_diagnosis(self, diagnosis_text: str) -> Optional[str]:
        """Map a diagnosis text to canonical code"""

        # Normalize text
        text_lower = diagnosis_text.lower().strip()

        # Direct mapping
        if text_lower in self.disease_map:
            return self.disease_map[text_lower]

        # Partial matching for longer phrases
        for term, canonical in self.disease_map.items():
            if term in text_lower:
                return canonical

        # Pattern-based matching for common variations
        patterns = {
            r'\bmi\b|\bmyocardial infarction\b|\bheart attack\b': "acs_mi",
            r'\bpe\b|\bpulmonary embol\w+': "pe",
            r'\bptx\b|\bpneumothorax\b': "pneumothorax",
            r'\bgerd\b|\bacid reflux\b|\bheartburn\b': "gerd",
            r'\bchest wall\b|\bcostochondr\w+': "costochondritis",
            r'\banxiety\b|\bpanic\b|\bstress\b': "anxiety"
        }

        for pattern, canonical in patterns.items():
            if re.search(pattern, text_lower):
                return canonical

        # No mapping found
        return None

    def get_canonical_diseases(self) -> Set[str]:
        """Get set of all canonical disease codes"""
        return self.canonical_diseases.copy()

    def get_disease_terms(self, canonical_code: str) -> List[str]:
        """Get all terms for a canonical disease code"""

        terms = []
        for term, canonical in self.disease_map.items():
            if canonical == canonical_code and term != canonical:
                terms.append(term)

        return terms

    def get_disease_info(self, canonical_code: str) -> Dict[str, any]:
        """Get detailed information about a disease"""

        info = {
            "acs_mi": {
                "name": "Acute Coronary Syndrome / MI",
                "category": "ischemic",
                "severity": "high",
                "emergency": True
            },
            "aortic_dissection": {
                "name": "Aortic Dissection",
                "category": "vascular",
                "severity": "critical",
                "emergency": True
            },
            "pe": {
                "name": "Pulmonary Embolism",
                "category": "thromboembolic",
                "severity": "high",
                "emergency": True
            },
            "pneumothorax": {
                "name": "Pneumothorax",
                "category": "mechanical",
                "severity": "moderate",
                "emergency": True
            },
            "pericarditis": {
                "name": "Pericarditis",
                "category": "inflammatory",
                "severity": "moderate",
                "emergency": False
            },
            "gerd": {
                "name": "GERD",
                "category": "gastrointestinal",
                "severity": "low",
                "emergency": False
            },
            "costochondritis": {
                "name": "Costochondritis",
                "category": "musculoskeletal",
                "severity": "low",
                "emergency": False
            },
            "anxiety": {
                "name": "Anxiety",
                "category": "psychological",
                "severity": "low",
                "emergency": False
            }
        }

        return info.get(canonical_code, {
            "name": canonical_code,
            "category": "unknown",
            "severity": "unknown",
            "emergency": False
        })

    def is_emergency_diagnosis(self, canonical_code: str) -> bool:
        """Check if diagnosis requires emergency management"""

        info = self.get_disease_info(canonical_code)
        return info.get("emergency", False)

    def get_safety_floor_diagnoses(self) -> List[str]:
        """Get diagnoses that require safety floors"""

        return [
            "acs_mi", "aortic_dissection", "pe",
            "pneumothorax"  # Tension pneumothorax
        ]