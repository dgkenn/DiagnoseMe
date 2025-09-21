#!/usr/bin/env python3
"""
Quality Weights for Evidence Grading
Document type weights and risk-of-bias penalties
"""

import logging
from typing import Dict, List

logger = logging.getLogger(__name__)

class QualityWeights:
    """Manages quality weights for different evidence types"""

    def __init__(self):
        self.doc_type_weights = self._build_doc_type_weights()
        self.rob_penalties = self._build_rob_penalties()

    def _build_doc_type_weights(self) -> Dict[str, float]:
        """Build document type weights based on evidence hierarchy"""

        return {
            "guideline": 1.0,           # Clinical practice guidelines
            "systematic_review": 0.95,   # Systematic reviews
            "meta_analysis": 0.95,       # Meta-analyses
            "rct": 0.90,                # Randomized controlled trials
            "cohort": 0.80,             # Prospective cohort studies
            "case_control": 0.70,        # Case-control studies
            "cross_sectional": 0.60,     # Cross-sectional studies
            "case_series": 0.50,         # Case series
            "case_report": 0.40,         # Case reports
            "expert_opinion": 0.30,      # Expert opinions
            "other": 0.50               # Default for unclassified
        }

    def _build_rob_penalties(self) -> Dict[str, float]:
        """Build risk-of-bias penalties"""

        return {
            "low": 0.0,        # No penalty for low risk
            "moderate": 0.1,   # 10% penalty for moderate risk
            "high": 0.3,       # 30% penalty for high risk
            "critical": 0.5,   # 50% penalty for critical risk
            "unclear": 0.15    # 15% penalty for unclear risk
        }

    def get_weights(self) -> Dict[str, float]:
        """Get document type weights"""
        return self.doc_type_weights.copy()

    def get_penalty(self, risk_of_bias: str) -> float:
        """Get risk-of-bias penalty"""
        return self.rob_penalties.get(risk_of_bias.lower(), 0.15)

    def calculate_final_weight(self, doc_type: str, risk_of_bias: str = "unclear") -> float:
        """Calculate final weight combining document type and risk of bias"""

        base_weight = self.doc_type_weights.get(doc_type.lower(), 0.50)
        penalty = self.get_penalty(risk_of_bias)

        final_weight = base_weight * (1 - penalty)
        return max(0.1, final_weight)  # Minimum weight of 0.1

    def assess_study_quality(self, publication_types: List[str],
                           sample_size: int = 0,
                           setting: str = "unknown") -> Dict[str, any]:
        """Assess overall study quality"""

        # Determine primary document type
        doc_type = self._classify_document_type(publication_types)

        # Sample size factor
        size_factor = 1.0
        if sample_size > 0:
            if sample_size >= 1000:
                size_factor = 1.1
            elif sample_size >= 500:
                size_factor = 1.05
            elif sample_size < 100:
                size_factor = 0.95

        # Setting factor
        setting_factor = {
            "ED": 1.0,          # Emergency department - high relevance
            "inpatient": 0.95,   # Inpatient setting
            "outpatient": 0.90,  # Outpatient setting
            "unknown": 0.85      # Unknown setting
        }.get(setting, 0.85)

        base_weight = self.doc_type_weights.get(doc_type, 0.50)
        adjusted_weight = base_weight * size_factor * setting_factor

        return {
            "doc_type": doc_type,
            "base_weight": base_weight,
            "size_factor": size_factor,
            "setting_factor": setting_factor,
            "final_weight": min(1.0, adjusted_weight),
            "quality_grade": self._assign_quality_grade(adjusted_weight)
        }

    def _classify_document_type(self, publication_types: List[str]) -> str:
        """Classify document type from publication types"""

        if not publication_types:
            return "other"

        pub_types_lower = [pt.lower() for pt in publication_types]

        # Priority-based classification
        if any("guideline" in pt for pt in pub_types_lower):
            return "guideline"
        elif any("systematic review" in pt for pt in pub_types_lower):
            return "systematic_review"
        elif any("meta-analysis" in pt for pt in pub_types_lower):
            return "meta_analysis"
        elif any("randomized controlled trial" in pt for pt in pub_types_lower):
            return "rct"
        elif any("controlled clinical trial" in pt for pt in pub_types_lower):
            return "rct"
        elif any("cohort" in pt for pt in pub_types_lower):
            return "cohort"
        elif any("case-control" in pt for pt in pub_types_lower):
            return "case_control"
        elif any("cross-sectional" in pt for pt in pub_types_lower):
            return "cross_sectional"
        elif any("case report" in pt for pt in pub_types_lower):
            return "case_report"
        else:
            return "other"

    def _assign_quality_grade(self, weight: float) -> str:
        """Assign quality grade based on weight"""

        if weight >= 0.90:
            return "A"  # High quality
        elif weight >= 0.80:
            return "B"  # Good quality
        elif weight >= 0.70:
            return "C"  # Moderate quality
        elif weight >= 0.60:
            return "D"  # Fair quality
        else:
            return "E"  # Poor quality