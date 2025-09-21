#!/usr/bin/env python3
"""
Ontology Mapper for Clinical NLP
Maps extracted entities and findings to the Chest Pain Feature Ontology
"""

import json
import re
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path
from dataclasses import dataclass
import Levenshtein
import numpy as np

@dataclass
class FeatureMatch:
    """Represents a match between text and ontology feature"""
    feature_id: str
    confidence: float
    match_type: str  # exact, fuzzy, semantic, rule_based
    matched_text: str
    ontology_entry: Dict

class OntologyMapper:
    """
    Maps clinical entities to structured ontology features
    Supports exact matching, fuzzy matching, and semantic similarity
    """

    def __init__(self, ontology_path: str):
        self.ontology_path = ontology_path
        self.ontology = self._load_ontology()
        self.ontology_version = self.ontology.get("ontology_meta", {}).get("version", "1.0.0")

        # Build lookup indices for fast matching
        self._build_indices()

    def _load_ontology(self) -> Dict:
        """Load chest pain feature ontology"""
        try:
            with open(self.ontology_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            raise FileNotFoundError(f"Ontology file not found: {self.ontology_path}")
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON in ontology file: {e}")

    def _build_indices(self):
        """Build search indices for fast lookups"""

        self.exact_lookup = {}      # Exact string matches
        self.fuzzy_lookup = {}      # For fuzzy string matching
        self.pattern_lookup = {}    # Regex patterns
        self.cluster_lookup = {}    # Feature ID to cluster mapping

        features = self.ontology.get("features", {})

        for feature_id, feature_data in features.items():
            # Exact matches
            canonical_name = feature_data.get("canonical_name", "").lower()
            self.exact_lookup[canonical_name] = feature_id

            # Synonyms
            for synonym in feature_data.get("synonyms", []):
                self.exact_lookup[synonym.lower()] = feature_id

            # Fuzzy lookup entries
            self.fuzzy_lookup[canonical_name] = feature_id
            for synonym in feature_data.get("synonyms", []):
                self.fuzzy_lookup[synonym.lower()] = feature_id

            # Validation patterns
            if "validation_pattern" in feature_data:
                self.pattern_lookup[feature_data["validation_pattern"]] = feature_id

            # Cluster mapping
            cluster = feature_data.get("cluster")
            if cluster:
                self.cluster_lookup[feature_id] = cluster

    def map_entity_to_feature(self,
                            text: str,
                            label: str = None,
                            start_char: int = 0,
                            end_char: int = None,
                            context: str = None) -> Optional[Dict]:
        """
        Map a clinical entity to an ontology feature

        Args:
            text: Entity text
            label: Entity label (e.g., "SYMPTOM", "FINDING")
            start_char: Start position in original text
            end_char: End position in original text
            context: Surrounding context for disambiguation

        Returns:
            Structured feature dictionary or None
        """

        # Try exact matching first
        exact_match = self._exact_match(text)
        if exact_match:
            return self._create_feature_dict(
                exact_match, text, start_char, end_char, "exact", 0.95
            )

        # Try fuzzy matching
        fuzzy_match = self._fuzzy_match(text)
        if fuzzy_match:
            return self._create_feature_dict(
                fuzzy_match.feature_id, text, start_char, end_char,
                "fuzzy", fuzzy_match.confidence
            )

        # Try pattern matching
        pattern_match = self._pattern_match(text, context)
        if pattern_match:
            return self._create_feature_dict(
                pattern_match, text, start_char, end_char, "pattern", 0.85
            )

        # Try semantic matching (simplified - could use sentence embeddings)
        semantic_match = self._semantic_match(text, label)
        if semantic_match:
            return self._create_feature_dict(
                semantic_match.feature_id, text, start_char, end_char,
                "semantic", semantic_match.confidence
            )

        return None

    def _exact_match(self, text: str) -> Optional[str]:
        """Find exact matches in ontology"""
        text_clean = text.lower().strip()
        return self.exact_lookup.get(text_clean)

    def _fuzzy_match(self, text: str, threshold: float = 0.8) -> Optional[FeatureMatch]:
        """Find fuzzy matches using edit distance"""
        text_clean = text.lower().strip()

        best_match = None
        best_score = 0.0

        for ontology_text, feature_id in self.fuzzy_lookup.items():
            # Skip if length difference is too large
            if abs(len(text_clean) - len(ontology_text)) > len(text_clean) * 0.5:
                continue

            # Calculate similarity
            distance = Levenshtein.distance(text_clean, ontology_text)
            max_len = max(len(text_clean), len(ontology_text))
            similarity = 1.0 - (distance / max_len)

            if similarity > threshold and similarity > best_score:
                best_score = similarity
                best_match = FeatureMatch(
                    feature_id=feature_id,
                    confidence=similarity,
                    match_type="fuzzy",
                    matched_text=ontology_text,
                    ontology_entry=self.ontology["features"][feature_id]
                )

        return best_match

    def _pattern_match(self, text: str, context: str = None) -> Optional[str]:
        """Match using validation patterns"""
        search_text = context or text

        for pattern, feature_id in self.pattern_lookup.items():
            try:
                if re.search(pattern, search_text, re.IGNORECASE):
                    return feature_id
            except re.error:
                continue  # Skip invalid patterns

        return None

    def _semantic_match(self, text: str, label: str = None) -> Optional[FeatureMatch]:
        """
        Semantic matching using category and context
        Simplified implementation - could be enhanced with embeddings
        """

        # Category-based matching
        category_mapping = {
            "SYMPTOM": ["symptom"],
            "FINDING": ["ecg", "imaging", "physical_exam"],
            "PROCEDURE": ["imaging", "laboratory"],
            "LAB": ["laboratory"]
        }

        if label in category_mapping:
            target_categories = category_mapping[label]

            # Find features in matching categories
            candidates = []
            for feature_id, feature_data in self.ontology["features"].items():
                if feature_data.get("category") in target_categories:
                    candidates.append((feature_id, feature_data))

            # Simple keyword matching within candidates
            text_words = set(text.lower().split())

            best_match = None
            best_score = 0.0

            for feature_id, feature_data in candidates:
                # Check overlap with canonical name and synonyms
                all_names = [feature_data.get("canonical_name", "")]
                all_names.extend(feature_data.get("synonyms", []))

                for name in all_names:
                    name_words = set(name.lower().split())
                    overlap = len(text_words.intersection(name_words))
                    total_words = len(text_words.union(name_words))

                    if total_words > 0:
                        score = overlap / total_words

                        if score > 0.3 and score > best_score:  # Minimum threshold
                            best_score = score
                            best_match = FeatureMatch(
                                feature_id=feature_id,
                                confidence=score * 0.8,  # Lower confidence for semantic
                                match_type="semantic",
                                matched_text=name,
                                ontology_entry=feature_data
                            )

            return best_match

        return None

    def _create_feature_dict(self,
                           feature_id: str,
                           text_span: str,
                           start_char: int,
                           end_char: int,
                           extraction_method: str,
                           confidence: float) -> Dict:
        """Create standardized feature dictionary"""

        feature_data = self.ontology["features"].get(feature_id, {})

        feature_dict = {
            "feature_id": feature_id,
            "text_span": text_span,
            "start_char": start_char,
            "end_char": end_char or start_char + len(text_span),
            "canonical_name": feature_data.get("canonical_name", ""),
            "category": feature_data.get("category", "unknown"),
            "cluster": feature_data.get("cluster", ""),
            "confidence": confidence,
            "assertion": "present",  # Default, can be modified by ConText
            "temporality": "current",
            "experiencer": "patient",
            "extraction_method": extraction_method
        }

        # Add value information if it's a quantitative feature
        if feature_data.get("value_type") == "quantitative":
            feature_dict["value_type"] = "quantitative"
            if "units" in feature_data:
                feature_dict["units"] = feature_data["units"]
            if "thresholds" in feature_data:
                feature_dict["thresholds"] = feature_data["thresholds"]

        # Add evidence strength
        if "evidence_strength" in feature_data:
            feature_dict["evidence_strength"] = feature_data["evidence_strength"]

        return feature_dict

    def convert_finding_to_feature(self, finding) -> Optional[Dict]:
        """
        Convert a deterministic rule finding to a feature dictionary
        Handles ECG findings, lab values, etc.
        """

        if hasattr(finding, 'feature_id'):
            # This is already a structured finding from our rules
            feature_data = self.ontology["features"].get(finding.feature_id, {})

            feature_dict = {
                "feature_id": finding.feature_id,
                "text_span": finding.text_span,
                "start_char": finding.start_char,
                "end_char": finding.end_char,
                "canonical_name": feature_data.get("canonical_name", ""),
                "category": feature_data.get("category", "unknown"),
                "cluster": feature_data.get("cluster", ""),
                "confidence": finding.confidence,
                "assertion": getattr(finding, 'assertion', 'present'),
                "temporality": "current",
                "experiencer": "patient",
                "extraction_method": "deterministic_rule"
            }

            # Add specific attributes based on finding type
            if hasattr(finding, 'leads'):  # ECG finding
                feature_dict["leads"] = [lead.value for lead in finding.leads]
                if hasattr(finding, 'reciprocal_leads') and finding.reciprocal_leads:
                    feature_dict["reciprocal_leads"] = [lead.value for lead in finding.reciprocal_leads]

            if hasattr(finding, 'value'):  # Lab value
                feature_dict["value"] = finding.value
                feature_dict["unit"] = finding.unit
                feature_dict["canonical_value"] = finding.canonical_value
                feature_dict["canonical_unit"] = finding.canonical_unit

            if hasattr(finding, 'delta_absolute'):  # Lab delta
                feature_dict["delta_absolute"] = finding.delta_absolute
                feature_dict["delta_relative"] = finding.delta_relative
                feature_dict["time_window"] = finding.time_window
                feature_dict["t0_value"] = finding.t0_value
                feature_dict["t1_value"] = finding.t1_value

            # Add evidence strength from ontology
            if "evidence_strength" in feature_data:
                feature_dict["evidence_strength"] = feature_data["evidence_strength"]

            return feature_dict

        return None

    def get_cluster_for_feature(self, feature_id: str) -> Optional[str]:
        """Get cluster assignment for a feature"""
        return self.cluster_lookup.get(feature_id)

    def get_cluster_info(self, cluster_name: str) -> Optional[Dict]:
        """Get cluster configuration"""
        clusters = self.ontology.get("clusters", {})
        return clusters.get(cluster_name)

    def validate_feature(self, feature_dict: Dict) -> Tuple[bool, List[str]]:
        """
        Validate a feature dictionary against ontology requirements

        Returns:
            (is_valid, list_of_errors)
        """
        errors = []

        # Required fields
        required_fields = ["feature_id", "text_span", "confidence"]
        for field in required_fields:
            if field not in feature_dict:
                errors.append(f"Missing required field: {field}")

        # Validate feature_id exists in ontology
        feature_id = feature_dict.get("feature_id")
        if feature_id and feature_id not in self.ontology.get("features", {}):
            errors.append(f"Unknown feature_id: {feature_id}")

        # Validate confidence range
        confidence = feature_dict.get("confidence", 0)
        if not (0.0 <= confidence <= 1.0):
            errors.append(f"Confidence must be between 0.0 and 1.0, got: {confidence}")

        # Validate assertion values
        assertion = feature_dict.get("assertion", "present")
        valid_assertions = ["present", "absent", "possible", "conditional"]
        if assertion not in valid_assertions:
            errors.append(f"Invalid assertion: {assertion}, must be one of {valid_assertions}")

        return len(errors) == 0, errors

    def get_features_by_cluster(self, cluster_name: str) -> List[str]:
        """Get all feature IDs in a specific cluster"""
        features = []
        for feature_id, cluster in self.cluster_lookup.items():
            if cluster == cluster_name:
                features.append(feature_id)
        return features

    def get_feature_definition(self, feature_id: str) -> Optional[Dict]:
        """Get complete feature definition from ontology"""
        return self.ontology.get("features", {}).get(feature_id)

# Testing functions
def test_ontology_mapper():
    """Test the ontology mapper with sample inputs"""

    # Assuming ontology file exists
    try:
        mapper = OntologyMapper("src/nlp_stack/ontology/chest_pain_ontology.json")
    except FileNotFoundError:
        print("Ontology file not found, skipping tests")
        return

    test_cases = [
        # Exact matches
        ("crushing chest pain", "SYMPTOM"),
        ("ST elevation", "FINDING"),
        ("diaphoresis", "SYMPTOM"),

        # Fuzzy matches
        ("crushin chest pain", "SYMPTOM"),  # Typo
        ("ST elevations", "FINDING"),       # Plural

        # Semantic matches
        ("pressure-like chest pain", "SYMPTOM"),
        ("sweating", "SYMPTOM"),
    ]

    print("Testing Ontology Mapper...")

    for text, label in test_cases:
        result = mapper.map_entity_to_feature(text, label)

        print(f"\nInput: '{text}' ({label})")
        if result:
            print(f"Mapped to: {result['feature_id']}")
            print(f"Confidence: {result['confidence']:.3f}")
            print(f"Method: {result['extraction_method']}")
        else:
            print("No mapping found")

if __name__ == "__main__":
    test_ontology_mapper()