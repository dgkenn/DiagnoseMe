#!/usr/bin/env python3
"""
Clinical NLP Pipeline for DiagnoseME
Orchestrates the full hybrid NLP stack for chest pain feature extraction
"""

import spacy
from spacy.language import Language
from spacy.tokens import Doc, Span
from typing import Dict, List, Optional, Any, Tuple
import json
import time
from pathlib import Path
import numpy as np

# Import our custom components
from ..rules.ecg_rules import ECGPatternMatcher
from ..rules.lab_rules import LabValueExtractor
from ..ontology.ontology_mapper import OntologyMapper
from ..calibration.confidence_calibrator import ConfidenceCalibrator

class ClinicalNLPPipeline:
    """
    Main clinical NLP pipeline for chest pain feature extraction
    Combines transformer models with deterministic rules
    """

    def __init__(self,
                 model_name: str = "en_core_web_trf",
                 ontology_path: Optional[str] = None,
                 config_path: Optional[str] = None):

        self.model_name = model_name
        self.ontology_path = ontology_path or "src/nlp_stack/ontology/chest_pain_ontology.json"
        self.config = self._load_config(config_path)

        # Initialize components
        self.nlp = None
        self.ecg_matcher = ECGPatternMatcher()
        self.lab_extractor = LabValueExtractor()
        self.ontology_mapper = OntologyMapper(self.ontology_path)
        self.calibrator = ConfidenceCalibrator()

        self._setup_pipeline()

    def _load_config(self, config_path: Optional[str]) -> Dict:
        """Load pipeline configuration"""
        default_config = {
            "max_length": 1000000,  # Handle long clinical notes
            "chunk_size": 512,      # Transformer chunk size
            "overlap": 128,         # Chunk overlap
            "confidence_threshold": 0.5,
            "enable_medspacy": True,
            "enable_scispacy": True,
            "enable_negation": True,
            "enable_sectionizer": True,
            "batch_size": 32,
            "gpu": True
        }

        if config_path and Path(config_path).exists():
            with open(config_path, 'r') as f:
                user_config = json.load(f)
                default_config.update(user_config)

        return default_config

    def _setup_pipeline(self):
        """Initialize the spaCy pipeline with all components"""

        # Load base transformer model
        try:
            self.nlp = spacy.load(self.model_name)
        except OSError:
            print(f"Model {self.model_name} not found, using en_core_web_sm")
            self.nlp = spacy.load("en_core_web_sm")

        # Configure for long documents
        self.nlp.max_length = self.config["max_length"]

        # Add medspaCy components if enabled
        if self.config["enable_medspacy"]:
            self._add_medspacy_components()

        # Add scispaCy components if enabled
        if self.config["enable_scispacy"]:
            self._add_scispacy_components()

        # Add custom components
        self._add_custom_components()

        print(f"Pipeline initialized with components: {self.nlp.pipe_names}")

    def _add_medspacy_components(self):
        """Add medspaCy components for clinical text processing"""
        try:
            import medspacy
            from medspacy.sectionizer import Sectionizer
            from medspacy.context import ConText

            # Sectionizer for document structure
            if self.config["enable_sectionizer"]:
                sectionizer = Sectionizer(self.nlp, rules="default")
                self.nlp.add_pipe("medspacy_sectionizer")

            # ConText for negation, uncertainty, experiencer
            if self.config["enable_negation"]:
                context = ConText(self.nlp, rules="default")
                self.nlp.add_pipe("medspacy_context")

        except ImportError:
            print("medspaCy not available, skipping medspaCy components")

    def _add_scispacy_components(self):
        """Add scispaCy components for scientific text processing"""
        try:
            import scispacy
            from scispacy.abbreviation import AbbreviationDetector

            # Abbreviation detection
            abbreviation_pipe = AbbreviationDetector(self.nlp)
            self.nlp.add_pipe("abbreviation_detector")

        except ImportError:
            print("scispaCy not available, skipping scispaCy components")

    def _add_custom_components(self):
        """Add our custom clinical components"""

        # Custom entity ruler for high-precision patterns
        @Language.component("clinical_entity_ruler")
        def clinical_entity_ruler(doc):
            """Apply deterministic clinical rules"""
            return self._apply_deterministic_rules(doc)

        # Custom normalizer
        @Language.component("ontology_normalizer")
        def ontology_normalizer(doc):
            """Normalize entities to ontology features"""
            return self._normalize_to_ontology(doc)

        # Custom confidence calibrator
        @Language.component("confidence_calibrator")
        def confidence_calibrator(doc):
            """Apply confidence calibration"""
            return self._calibrate_confidence(doc)

        # Add components to pipeline
        self.nlp.add_pipe("clinical_entity_ruler", after="ner")
        self.nlp.add_pipe("ontology_normalizer", last=True)
        self.nlp.add_pipe("confidence_calibrator", last=True)

    def _apply_deterministic_rules(self, doc: Doc) -> Doc:
        """Apply high-precision deterministic rules"""

        # ECG pattern matching
        ecg_findings = self.ecg_matcher.find_ecg_patterns(doc.text)

        # Laboratory value extraction
        lab_findings = self.lab_extractor.extract_all_lab_values(doc.text)

        # Store findings in custom attributes
        if not hasattr(doc._, "clinical_findings"):
            Doc.set_extension("clinical_findings", default=[], force=True)

        doc._.clinical_findings.extend(ecg_findings)
        doc._.clinical_findings.extend(lab_findings)

        return doc

    def _normalize_to_ontology(self, doc: Doc) -> Doc:
        """Normalize extracted features to ontology IDs"""

        # Get all entities and clinical findings
        entities = list(doc.ents)
        clinical_findings = getattr(doc._, "clinical_findings", [])

        # Normalize each entity
        normalized_features = []

        for ent in entities:
            feature = self.ontology_mapper.map_entity_to_feature(
                text=ent.text,
                label=ent.label_,
                start_char=ent.start_char,
                end_char=ent.end_char
            )
            if feature:
                normalized_features.append(feature)

        # Add deterministic findings (already normalized)
        for finding in clinical_findings:
            feature = self.ontology_mapper.convert_finding_to_feature(finding)
            if feature:
                normalized_features.append(feature)

        # Store normalized features
        if not hasattr(doc._, "normalized_features"):
            Doc.set_extension("normalized_features", default=[], force=True)

        doc._.normalized_features = normalized_features

        return doc

    def _calibrate_confidence(self, doc: Doc) -> Doc:
        """Apply confidence calibration to extracted features"""

        if hasattr(doc._, "normalized_features"):
            calibrated_features = []

            for feature in doc._.normalized_features:
                calibrated_feature = self.calibrator.calibrate_feature_confidence(feature)
                calibrated_features.append(calibrated_feature)

            doc._.normalized_features = calibrated_features

        return doc

    def process_text(self, text: str, case_id: str = None) -> Dict[str, Any]:
        """
        Process clinical text and extract structured features

        Args:
            text: Clinical text to process
            case_id: Optional case identifier

        Returns:
            Structured output with extracted features
        """
        start_time = time.time()

        # Handle long documents by chunking
        if len(text) > self.config["chunk_size"]:
            return self._process_long_text(text, case_id)

        # Process with spaCy
        doc = self.nlp(text)

        # Extract structured output
        output = self._build_output(doc, text, case_id, start_time)

        return output

    def _process_long_text(self, text: str, case_id: str = None) -> Dict[str, Any]:
        """Process long text by chunking with overlap"""

        chunk_size = self.config["chunk_size"]
        overlap = self.config["overlap"]

        chunks = []
        start = 0

        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunk = text[start:end]
            chunks.append((chunk, start, end))

            if end >= len(text):
                break

            start = end - overlap

        # Process each chunk
        all_features = []
        all_sections = {}

        for chunk_text, chunk_start, chunk_end in chunks:
            doc = self.nlp(chunk_text)

            # Adjust character positions for features
            if hasattr(doc._, "normalized_features"):
                for feature in doc._.normalized_features:
                    feature["start_char"] += chunk_start
                    feature["end_char"] += chunk_start
                    all_features.append(feature)

        # Merge overlapping features and build output
        merged_features = self._merge_overlapping_features(all_features)

        start_time = time.time()
        output = {
            "case_id": case_id or f"case_{int(start_time)}",
            "nlp_meta": {
                "model_version": "diagnoseme_nlp_v2.1.0",
                "ontology_version": self.ontology_mapper.ontology_version,
                "processing_time_ms": (time.time() - start_time) * 1000,
                "quality_score": self._calculate_quality_score(merged_features, text),
                "ood_score": 0.0,  # TODO: Implement OOD detection
                "chunks_processed": len(chunks)
            },
            "sections": self._extract_sections(text),
            "features": merged_features,
            "relations": [],  # TODO: Implement relation extraction
            "conflicts": [],  # TODO: Implement conflict detection
            "unknown_spans": []
        }

        return output

    def _merge_overlapping_features(self, features: List[Dict]) -> List[Dict]:
        """Merge overlapping features from different chunks"""

        if not features:
            return []

        # Sort by start position
        features.sort(key=lambda x: x.get("start_char", 0))

        merged = []
        current = features[0]

        for next_feature in features[1:]:
            # Check for overlap
            if (current.get("feature_id") == next_feature.get("feature_id") and
                current.get("end_char", 0) >= next_feature.get("start_char", 0)):

                # Merge overlapping features
                current["end_char"] = max(current.get("end_char", 0),
                                        next_feature.get("end_char", 0))
                current["confidence"] = max(current.get("confidence", 0),
                                          next_feature.get("confidence", 0))
            else:
                merged.append(current)
                current = next_feature

        merged.append(current)
        return merged

    def _build_output(self, doc: Doc, original_text: str, case_id: str, start_time: float) -> Dict[str, Any]:
        """Build structured output from processed document"""

        features = getattr(doc._, "normalized_features", [])

        output = {
            "case_id": case_id or f"case_{int(start_time)}",
            "nlp_meta": {
                "model_version": "diagnoseme_nlp_v2.1.0",
                "ontology_version": self.ontology_mapper.ontology_version,
                "processing_time_ms": (time.time() - start_time) * 1000,
                "quality_score": self._calculate_quality_score(features, original_text),
                "ood_score": 0.0,  # TODO: Implement OOD detection
                "confidence_calibration": "temperature_scaled"
            },
            "sections": self._extract_sections_from_doc(doc),
            "features": features,
            "relations": self._extract_relations(doc),
            "conflicts": self._detect_conflicts(features),
            "unknown_spans": self._find_unknown_spans(doc, features)
        }

        return output

    def _extract_sections(self, text: str) -> Dict[str, Any]:
        """Extract document sections from text"""

        sections = {}

        # Basic section patterns for ED notes
        section_patterns = {
            "HPI": r"(?i)\b(?:history\s+of\s+present\s+illness|HPI|chief\s+complaint|CC)\b",
            "Physical_Exam": r"(?i)\b(?:physical\s+exam|PE|examination|vitals?)\b",
            "Assessment": r"(?i)\b(?:assessment|impression|diagnosis)\b",
            "Plan": r"(?i)\b(?:plan|treatment|disposition)\b"
        }

        for section_name, pattern in section_patterns.items():
            match = re.search(pattern, text)
            if match:
                # Find section boundaries (basic implementation)
                start = match.start()
                end = len(text)

                # Look for next section header
                remaining_patterns = [p for name, p in section_patterns.items() if name != section_name]
                for next_pattern in remaining_patterns:
                    next_match = re.search(next_pattern, text[start + 50:])  # Skip current header
                    if next_match:
                        end = min(end, start + 50 + next_match.start())

                sections[section_name] = {
                    "text": text[start:end].strip(),
                    "start_char": start,
                    "end_char": end,
                    "quality": 0.8  # Default quality score
                }

        return sections

    def _extract_sections_from_doc(self, doc: Doc) -> Dict[str, Any]:
        """Extract sections using medspaCy sectionizer if available"""

        if hasattr(doc._, "sections"):
            sections = {}
            for section in doc._.sections:
                sections[section.category] = {
                    "text": section.text,
                    "start_char": section.start_char,
                    "end_char": section.end_char,
                    "quality": 0.85
                }
            return sections
        else:
            return self._extract_sections(doc.text)

    def _extract_relations(self, doc: Doc) -> List[Dict]:
        """Extract temporal and value relations"""

        relations = []

        # TODO: Implement relation extraction
        # - Temporal relations (symptom → time)
        # - Value relations (lab → result)
        # - Causal relations (trigger → symptom)

        return relations

    def _detect_conflicts(self, features: List[Dict]) -> List[Dict]:
        """Detect conflicting assertions"""

        conflicts = []

        # Group features by feature type
        feature_groups = {}
        for feature in features:
            feature_id = feature.get("feature_id", "")
            base_id = feature_id.split(".")[-1]  # Get last part

            if base_id not in feature_groups:
                feature_groups[base_id] = []
            feature_groups[base_id].append(feature)

        # Check for conflicting assertions within groups
        for base_id, group_features in feature_groups.items():
            if len(group_features) > 1:
                assertions = [f.get("assertion", "present") for f in group_features]
                if "present" in assertions and "absent" in assertions:
                    conflicts.append({
                        "conflict_type": "assertion_mismatch",
                        "feature_group": base_id,
                        "conflicting_features": [f.get("feature_id") for f in group_features],
                        "resolution": "higher_confidence"
                    })

        return conflicts

    def _find_unknown_spans(self, doc: Doc, features: List[Dict]) -> List[Dict]:
        """Find spans that couldn't be mapped to ontology"""

        unknown = []

        # Check entities that weren't normalized
        for ent in doc.ents:
            is_mapped = any(
                f.get("start_char") <= ent.start_char and
                f.get("end_char") >= ent.end_char
                for f in features
            )

            if not is_mapped and ent.label_ in ["DISEASE", "SYMPTOM", "PROCEDURE"]:
                unknown.append({
                    "text": ent.text,
                    "label": ent.label_,
                    "start_char": ent.start_char,
                    "end_char": ent.end_char,
                    "reason": "no_ontology_mapping",
                    "suggested_review": True
                })

        return unknown

    def _calculate_quality_score(self, features: List[Dict], text: str) -> float:
        """Calculate overall NLP quality score"""

        if not features:
            return 0.0

        # Factors contributing to quality:
        # 1. Feature coverage (entities found vs text length)
        # 2. Confidence distribution
        # 3. Ontology mapping success rate
        # 4. Section coverage

        feature_coverage = min(1.0, len(features) / (len(text) / 100))  # Normalize by text length

        confidences = [f.get("confidence", 0.5) for f in features]
        avg_confidence = np.mean(confidences) if confidences else 0.5

        quality_score = (feature_coverage * 0.4 + avg_confidence * 0.6)

        return min(1.0, max(0.0, quality_score))

    def process_batch(self, texts: List[str], case_ids: List[str] = None) -> List[Dict[str, Any]]:
        """Process multiple texts in batch"""

        if case_ids is None:
            case_ids = [None] * len(texts)

        results = []

        for text, case_id in zip(texts, case_ids):
            result = self.process_text(text, case_id)
            results.append(result)

        return results

# Configuration for pipeline training
TRAINING_CONFIG = {
    "model": {
        "name": "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract",
        "max_length": 512,
        "stride": 128
    },
    "training": {
        "max_epochs": 20,
        "patience": 1600,
        "eval_frequency": 200,
        "dropout": 0.1,
        "batch_size": 16,
        "learning_rate": 2e-5
    },
    "components": {
        "ner": {
            "entity_types": ["SYMPTOM", "FINDING", "PROCEDURE", "MEDICATION", "ANATOMY"],
            "confidence_threshold": 0.5
        },
        "entity_ruler": {
            "phrase_matcher_attr": "LOWER",
            "validate": True
        }
    }
}

def create_pipeline(model_name: str = "en_core_web_trf",
                   config: Dict = None) -> ClinicalNLPPipeline:
    """Factory function to create configured pipeline"""

    if config:
        # Save config temporarily
        config_path = "temp_config.json"
        with open(config_path, 'w') as f:
            json.dump(config, f)

        pipeline = ClinicalNLPPipeline(
            model_name=model_name,
            config_path=config_path
        )

        # Clean up temp config
        Path(config_path).unlink(missing_ok=True)

        return pipeline

    return ClinicalNLPPipeline(model_name=model_name)