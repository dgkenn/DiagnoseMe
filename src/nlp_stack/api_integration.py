#!/usr/bin/env python3
"""
NLP Stack API Integration
Integrates the clinical NLP pipeline with DiagnoseME API endpoints
"""

import asyncio
import time
from typing import Dict, List, Optional, Any
import traceback
import re

# Import our NLP stack components
# Note: These imports may fail if dependencies aren't installed
# In that case, we'll use fallback implementations

try:
    from .components.clinical_pipeline import ClinicalNLPPipeline, create_pipeline
    NLP_AVAILABLE = True
except ImportError as e:
    print(f"NLP stack not available: {e}")
    NLP_AVAILABLE = False

class NLPStackIntegration:
    """
    Integration layer between NLP stack and DiagnoseME API
    Provides fallback functionality when full NLP stack is unavailable
    """

    def __init__(self, enable_full_stack: bool = True):
        self.enable_full_stack = enable_full_stack and NLP_AVAILABLE
        self.pipeline = None

        if self.enable_full_stack:
            try:
                self.pipeline = create_pipeline()
                print("Full NLP stack initialized successfully")
            except Exception as e:
                print(f"Failed to initialize full NLP stack: {e}")
                self.enable_full_stack = False

        if not self.enable_full_stack:
            print("Using fallback NLP implementation")

    def process_clinical_text(self, text: str, case_id: str = None) -> Dict[str, Any]:
        """
        Process clinical text and extract structured features

        Args:
            text: Clinical text to analyze
            case_id: Optional case identifier

        Returns:
            Structured NLP output compatible with auditable endpoint
        """

        start_time = time.time()

        if self.enable_full_stack and self.pipeline:
            try:
                return self.pipeline.process_text(text, case_id)
            except Exception as e:
                print(f"NLP pipeline error: {e}")
                print("Falling back to basic implementation")
                return self._fallback_processing(text, case_id, start_time)
        else:
            return self._fallback_processing(text, case_id, start_time)

    def _fallback_processing(self, text: str, case_id: str, start_time: float) -> Dict[str, Any]:
        """
        Fallback NLP processing using simple pattern matching
        Compatible with existing DiagnoseME functionality
        """

        # Extract basic features using simple patterns
        features = self._extract_basic_features(text)

        # Generate basic output structure
        processing_time = (time.time() - start_time) * 1000

        output = {
            "case_id": case_id or f"case_{int(start_time)}",
            "nlp_meta": {
                "model_version": "fallback_nlp_v1.0",
                "ontology_version": "1.0.0",
                "processing_time_ms": processing_time,
                "quality_score": self._calculate_basic_quality(features, text),
                "ood_score": 0.0,
                "fallback_mode": True
            },
            "sections": self._extract_basic_sections(text),
            "features": features,
            "relations": [],
            "conflicts": [],
            "unknown_spans": []
        }

        return output

    def _extract_basic_features(self, text: str) -> List[Dict[str, Any]]:
        """Extract basic clinical features using pattern matching"""

        features = []

        # Basic symptom patterns
        symptom_patterns = {
            "chest_pain": {
                "pattern": r"(?i)\bchest\s+pain\b|\bchest\s+discomfort\b",
                "feature_id": "acs.symptom.chest_pain",
                "cluster": "Chest_pain_character"
            },
            "crushing_pain": {
                "pattern": r"(?i)\b(?:crushing|pressure|heavy|squeezing)\s+(?:chest\s+)?pain\b",
                "feature_id": "acs.symptom.crushing_chest_pain",
                "cluster": "Chest_pain_character"
            },
            "diaphoresis": {
                "pattern": r"(?i)\b(?:diaphoresis|sweating|diaphoretic|perspiration)\b",
                "feature_id": "acs.symptom.diaphoresis",
                "cluster": "Associated_symptoms"
            },
            "shortness_of_breath": {
                "pattern": r"(?i)\b(?:shortness\s+of\s+breath|SOB|dyspnea|dyspnoea)\b",
                "feature_id": "acs.symptom.dyspnea",
                "cluster": "Associated_symptoms"
            },
            "nausea": {
                "pattern": r"(?i)\bnausea|nauseous\b",
                "feature_id": "acs.symptom.nausea",
                "cluster": "Associated_symptoms"
            }
        }

        # ECG patterns
        ecg_patterns = {
            "st_elevation": {
                "pattern": r"(?i)\bST\s+elevation\b",
                "feature_id": "acs.ecg.ST_elevation",
                "cluster": "ECG_ischemia"
            },
            "st_depression": {
                "pattern": r"(?i)\bST\s+depression\b",
                "feature_id": "acs.ecg.ST_depression",
                "cluster": "ECG_ischemia"
            }
        }

        # Combine all patterns
        all_patterns = {**symptom_patterns, **ecg_patterns}

        for pattern_name, pattern_info in all_patterns.items():
            matches = list(re.finditer(pattern_info["pattern"], text))

            for match in matches:
                # Check for negation
                if self._is_negated_simple(text, match.start(), match.end()):
                    continue

                feature = {
                    "feature_id": pattern_info["feature_id"],
                    "text_span": match.group(),
                    "start_char": match.start(),
                    "end_char": match.end(),
                    "canonical_name": pattern_name.replace("_", " ").title(),
                    "category": "symptom" if "symptom" in pattern_info["feature_id"] else "ecg",
                    "cluster": pattern_info["cluster"],
                    "confidence": 0.7,  # Lower confidence for basic extraction
                    "assertion": "present",
                    "temporality": "current",
                    "experiencer": "patient",
                    "extraction_method": "basic_pattern"
                }

                features.append(feature)

        return features

    def _is_negated_simple(self, text: str, start: int, end: int) -> bool:
        """Simple negation detection"""
        preceding_text = text[max(0, start - 30):start].lower()

        negation_words = ["no", "not", "negative", "absent", "denies", "without"]
        for neg_word in negation_words:
            if neg_word in preceding_text:
                return True

        return False

    def _extract_basic_sections(self, text: str) -> Dict[str, Any]:
        """Extract basic document sections"""

        sections = {}

        # Simple section detection
        section_patterns = {
            "HPI": r"(?i)\b(?:history|HPI|chief\s+complaint|CC)\b",
            "Physical_Exam": r"(?i)\b(?:physical\s+exam|PE|examination)\b",
            "Assessment": r"(?i)\b(?:assessment|impression)\b"
        }

        for section_name, pattern in section_patterns.items():
            match = re.search(pattern, text)
            if match:
                # Simple section extraction
                start = match.start()
                end = len(text)

                sections[section_name] = {
                    "text": text[start:min(end, start + 500)],  # Limit section length
                    "start_char": start,
                    "end_char": min(end, start + 500),
                    "quality": 0.6  # Lower quality for basic extraction
                }

        return sections

    def _calculate_basic_quality(self, features: List[Dict], text: str) -> float:
        """Calculate basic quality score"""

        if not features:
            return 0.3

        # Simple scoring based on feature count and text length
        feature_density = len(features) / max(1, len(text.split()) / 10)
        quality = min(0.8, 0.3 + feature_density * 0.3)

        return quality

    async def process_clinical_text_async(self, text: str, case_id: str = None) -> Dict[str, Any]:
        """Async version of clinical text processing"""

        # Run in thread pool for CPU-intensive NLP processing
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.process_clinical_text, text, case_id)

    def get_pipeline_info(self) -> Dict[str, Any]:
        """Get information about the current NLP pipeline"""

        info = {
            "nlp_stack_available": self.enable_full_stack,
            "pipeline_initialized": self.pipeline is not None,
            "fallback_mode": not self.enable_full_stack
        }

        if self.pipeline:
            info.update({
                "model_name": getattr(self.pipeline, 'model_name', 'unknown'),
                "components": getattr(self.pipeline.nlp, 'pipe_names', []) if self.pipeline.nlp else [],
                "ontology_version": getattr(self.pipeline.ontology_mapper, 'ontology_version', 'unknown') if hasattr(self.pipeline, 'ontology_mapper') else 'unknown'
            })

        return info

# Global instance for use in API endpoints
_nlp_integration = None

def get_nlp_integration() -> NLPStackIntegration:
    """Get or create global NLP integration instance"""
    global _nlp_integration

    if _nlp_integration is None:
        _nlp_integration = NLPStackIntegration()

    return _nlp_integration

def enhance_auditable_response(text: str, case_id: str = None) -> Dict[str, Any]:
    """
    Enhance auditable response with NLP stack output
    This function can be called from the auditable endpoint
    """

    nlp_integration = get_nlp_integration()

    try:
        nlp_output = nlp_integration.process_clinical_text(text, case_id)

        # Convert NLP output to match auditable response format
        enhanced_response = {
            "nlp_processing": {
                "features_extracted": nlp_output.get("features", []),
                "sections_identified": nlp_output.get("sections", {}),
                "quality_score": nlp_output.get("nlp_meta", {}).get("quality_score", 0.0),
                "processing_time_ms": nlp_output.get("nlp_meta", {}).get("processing_time_ms", 0),
                "model_version": nlp_output.get("nlp_meta", {}).get("model_version", "unknown"),
                "conflicts_detected": nlp_output.get("conflicts", []),
                "unknown_spans": nlp_output.get("unknown_spans", [])
            },
            "pipeline_info": nlp_integration.get_pipeline_info()
        }

        return enhanced_response

    except Exception as e:
        print(f"Error in NLP enhancement: {e}")
        traceback.print_exc()

        # Return minimal response on error
        return {
            "nlp_processing": {
                "error": str(e),
                "fallback_used": True,
                "features_extracted": [],
                "sections_identified": {},
                "quality_score": 0.0
            },
            "pipeline_info": {
                "error": str(e),
                "nlp_stack_available": False
            }
        }

# Test function
def test_nlp_integration():
    """Test the NLP integration with sample clinical text"""

    test_cases = [
        "45-year-old male with crushing chest pain radiating to left arm, diaphoresis, and nausea. Started 30 minutes ago while at rest.",
        "Patient denies chest pain. No shortness of breath. ECG shows ST elevation in II, III, aVF.",
        "Chest pain, sharp, pleuritic, worse with inspiration. No diaphoresis."
    ]

    nlp_integration = get_nlp_integration()

    print("Testing NLP Integration...")
    print(f"Pipeline info: {nlp_integration.get_pipeline_info()}")

    for i, test_text in enumerate(test_cases):
        print(f"\n--- Test Case {i+1} ---")
        print(f"Input: {test_text}")

        result = nlp_integration.process_clinical_text(test_text, f"test_case_{i+1}")

        print(f"Features found: {len(result.get('features', []))}")
        for feature in result.get('features', [])[:3]:  # Show first 3 features
            print(f"  - {feature.get('feature_id', 'unknown')}: {feature.get('text_span', '')} (conf: {feature.get('confidence', 0):.2f})")

        print(f"Sections: {list(result.get('sections', {}).keys())}")
        print(f"Quality score: {result.get('nlp_meta', {}).get('quality_score', 0):.2f}")
        print(f"Processing time: {result.get('nlp_meta', {}).get('processing_time_ms', 0):.1f}ms")

if __name__ == "__main__":
    test_nlp_integration()