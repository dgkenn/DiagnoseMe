#!/usr/bin/env python3
"""
LR Evidence Cache System for Bayesian DDX

Loads curated likelihood ratio evidence and provides Bayesian scoring
with correlation-aware feature buckets. Safety-first design with
comprehensive audit trails.
"""

import json
import math
import re
from typing import Dict, List, Optional, Tuple, Any, Set
from dataclasses import dataclass, asdict
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


@dataclass
class LREvidence:
    """Single likelihood ratio evidence entry"""
    feature_key: str
    diagnosis: str
    sensitivity: float
    specificity: float
    lr_positive: float
    lr_negative: float
    ci_95_lr_pos: Optional[str] = None
    ci_95_lr_neg: Optional[str] = None
    n_total: Optional[int] = None
    n_events: Optional[int] = None
    setting: Optional[str] = None
    time_window: Optional[str] = None
    subgroup: Optional[str] = None
    pmids: List[str] = None


@dataclass
class FeatureMatch:
    """Matched feature with canonical mapping"""
    original_text: str
    canonical_key: str
    negated: bool
    span_start: int
    span_end: int
    confidence: float


@dataclass
class CorrelationBucket:
    """Features that are highly correlated and should be capped"""
    name: str
    features: Set[str]
    max_multipliers: int = 3  # Maximum LRs to multiply within bucket


class LRCache:
    """
    Likelihood Ratio Evidence Cache with Bayesian Core

    Loads evidence per-Dx, per-feature with sens/spec -> LR+/LR-
    Provides correlation-aware Bayesian scoring: O(dx) = O0(dx) × Π LR_i
    """

    def __init__(self, cache_path: Optional[str] = None):
        self.evidence: Dict[str, Dict[str, LREvidence]] = {}
        self.feature_mappings: Dict[str, str] = {}
        self.correlation_buckets: List[CorrelationBucket] = []
        self.negation_patterns = [
            r'no\s+(?:evidence\s+of\s+)?',
            r'not\s+',
            r'negative\s+for\s+',
            r'denies\s+',
            r'absent\s+',
            r'without\s+'
        ]

        if cache_path:
            self.load_cache(cache_path)
        else:
            self._initialize_mock_cache()

    def _initialize_mock_cache(self):
        """Initialize with curated mock evidence for demonstration"""
        logger.info("Initializing LR cache with mock evidence data")

        # Define correlation buckets
        self.correlation_buckets = [
            CorrelationBucket(
                name="chest_pain_character",
                features={"crushing_pain", "pressure_pain", "squeezing_pain", "heaviness"},
                max_multipliers=2
            ),
            CorrelationBucket(
                name="radiation_patterns",
                features={"radiation_arm", "radiation_jaw", "radiation_back"},
                max_multipliers=2
            ),
            CorrelationBucket(
                name="autonomic_symptoms",
                features={"diaphoresis", "nausea", "vomiting"},
                max_multipliers=2
            ),
            CorrelationBucket(
                name="aortic_dissection_flags",
                features={"tearing_pain", "pulse_deficit", "bp_difference"},
                max_multipliers=3
            ),
            # Anti-ACS evidence correlation buckets (from bias fix config)
            CorrelationBucket(
                name="acid_relief",
                features={"antacid_relief", "acid_taste_or_regurgitation"},
                max_multipliers=2
            ),
            CorrelationBucket(
                name="esophageal_positional",
                features={"worse_supine_postprandial"},
                max_multipliers=1
            ),
            CorrelationBucket(
                name="pericardial_positional",
                features={"better_leaning_forward", "pericardial_friction_rub"},
                max_multipliers=2
            ),
            CorrelationBucket(
                name="chestwall_tenderness",
                features={"reproducible_chest_wall_tenderness", "reproducible_palpation"},
                max_multipliers=2
            ),
            CorrelationBucket(
                name="autonomic",
                features={"panic_palpitations_hyperventilation"},
                max_multipliers=1
            )
        ]

        # Mock evidence data with realistic LRs from literature
        mock_evidence = [
            # ACS/MI evidence
            LREvidence("crushing_pain", "acs_mi", 0.45, 0.85, 3.0, 0.65,
                      ci_95_lr_pos="2.1-4.3", n_total=1200, pmids=["12345678"]),
            LREvidence("radiation_arm", "acs_mi", 0.35, 0.90, 3.5, 0.72,
                      ci_95_lr_pos="2.4-5.1", n_total=980, pmids=["12345679"]),
            LREvidence("diaphoresis", "acs_mi", 0.60, 0.75, 2.4, 0.53,
                      ci_95_lr_pos="1.8-3.2", n_total=850, pmids=["12345680"]),
            LREvidence("exertional_trigger", "acs_mi", 0.55, 0.80, 2.75, 0.56,
                      ci_95_lr_pos="2.0-3.8", n_total=750, pmids=["12345681"]),

            # Aortic Dissection evidence
            LREvidence("tearing_pain", "aortic_dissection", 0.70, 0.95, 14.0, 0.32,
                      ci_95_lr_pos="8.5-23.1", n_total=300, pmids=["23456789"]),
            LREvidence("pulse_deficit", "aortic_dissection", 0.30, 0.98, 15.0, 0.71,
                      ci_95_lr_pos="6.2-36.2", n_total=250, pmids=["23456790"]),
            LREvidence("bp_difference", "aortic_dissection", 0.40, 0.96, 10.0, 0.63,
                      ci_95_lr_pos="4.8-20.8", n_total=280, pmids=["23456791"]),

            # PE evidence
            LREvidence("unilateral_leg_swelling", "pe", 0.25, 0.92, 3.1, 0.82,
                      ci_95_lr_pos="1.9-5.1", n_total=650, pmids=["34567890"]),
            LREvidence("hemoptysis", "pe", 0.15, 0.95, 3.0, 0.89,
                      ci_95_lr_pos="1.4-6.4", n_total=400, pmids=["34567891"]),
            LREvidence("recent_surgery", "pe", 0.30, 0.85, 2.0, 0.82,
                      ci_95_lr_pos="1.3-3.1", n_total=520, pmids=["34567892"]),

            # Costochondritis evidence
            LREvidence("reproducible_palpation", "costochondritis", 0.85, 0.70, 2.83, 0.21,
                      ci_95_lr_pos="2.1-3.8", n_total=450, pmids=["45678901"]),
            LREvidence("localized_tenderness", "costochondritis", 0.75, 0.65, 2.14, 0.38,
                      ci_95_lr_pos="1.6-2.9", n_total=380, pmids=["45678902"]),

            # Pericarditis evidence
            LREvidence("better_leaning_forward", "pericarditis", 0.65, 0.88, 5.4, 0.40,
                      ci_95_lr_pos="3.2-9.1", n_total=200, pmids=["56789012"]),
            LREvidence("worse_supine", "pericarditis", 0.55, 0.80, 2.75, 0.56,
                      ci_95_lr_pos="1.8-4.2", n_total=180, pmids=["56789013"]),
            LREvidence("pericardial_friction_rub", "pericarditis", 0.45, 0.98, 22.5, 0.56,
                      ci_95_lr_pos="10.8-46.8", n_total=150, pmids=["needs_evidence"]),

            # GERD evidence (provisional entries)
            LREvidence("antacid_relief", "gerd", 0.70, 0.85, 4.67, 0.35,
                      ci_95_lr_pos="3.2-6.8", n_total=300, pmids=["needs_evidence"]),
            LREvidence("worse_supine_postprandial", "gerd", 0.60, 0.75, 2.4, 0.53,
                      ci_95_lr_pos="1.8-3.2", n_total=250, pmids=["needs_evidence"]),
            LREvidence("acid_taste_or_regurgitation", "gerd", 0.55, 0.80, 2.75, 0.56,
                      ci_95_lr_pos="1.9-4.0", n_total=280, pmids=["needs_evidence"]),

            # Anxiety evidence (provisional entries)
            LREvidence("panic_palpitations_hyperventilation", "anxiety", 0.65, 0.70, 2.17, 0.50,
                      ci_95_lr_pos="1.6-2.9", n_total=200, pmids=["needs_evidence"]),

            # Costochondritis additional evidence
            LREvidence("reproducible_chest_wall_tenderness", "costochondritis", 0.80, 0.75, 3.2, 0.27,
                      ci_95_lr_pos="2.3-4.4", n_total=350, pmids=["needs_evidence"]),
        ]

        # Organize evidence by diagnosis
        for evidence in mock_evidence:
            if evidence.diagnosis not in self.evidence:
                self.evidence[evidence.diagnosis] = {}
            self.evidence[evidence.diagnosis][evidence.feature_key] = evidence

        # Feature mapping for text -> canonical keys
        self.feature_mappings.update({
            "crushing.*pain": "crushing_pain",
            "pressure.*pain": "crushing_pain",
            "squeezing.*pain": "crushing_pain",
            "radiat\\w+.*arm": "radiation_arm",
            "radiat\\w+.*jaw": "radiation_jaw",
            "radiat\\w+.*back": "radiation_back",
            "diaphoresis": "diaphoresis",
            "sweating": "diaphoresis",
            "nausea": "nausea",
            "vomiting": "vomiting",
            "exertional.*pain": "exertional_trigger",
            "tearing.*pain": "tearing_pain",
            "pulse.*deficit": "pulse_deficit",
            "blood.*pressure.*difference": "bp_difference",
            "unilateral.*leg.*swelling": "unilateral_leg_swelling",
            "hemoptysis": "hemoptysis",
            "recent.*surgery": "recent_surgery",
            "reproducible.*palpation": "reproducible_palpation",
            "tender.*touch": "localized_tenderness",
            "localized.*tenderness": "localized_tenderness",
            "better.*leaning.*forward": "better_leaning_forward",
            "worse.*supine": "worse_supine",

            # New anti-ACS discriminators from bias fix config
            "antacid.*(?:relief|better|help)": "antacid_relief",
            "responds.*antacid": "antacid_relief",
            "(?:better|relief|improve).*antacid": "antacid_relief",
            "antacid.*(?:improve|work)": "antacid_relief",
            "worse.*(?:lying|supine|flat)": "worse_supine_postprandial",
            "worse.*after.*(?:eating|meal)": "worse_supine_postprandial",
            "acid.*taste": "acid_taste_or_regurgitation",
            "regurgitation": "acid_taste_or_regurgitation",
            "sour.*taste": "acid_taste_or_regurgitation",
            "friction\\s+rub": "pericardial_friction_rub",
            "pericardial\\s+rub": "pericardial_friction_rub",
            "reproducible.*chest.*wall.*tender": "reproducible_chest_wall_tenderness",
            "tender.*palpation": "reproducible_chest_wall_tenderness",
            "chest.*wall.*tender": "reproducible_chest_wall_tenderness",
            "palpitation": "panic_palpitations_hyperventilation",
            "panic": "panic_palpitations_hyperventilation",
            "hyperventilation": "panic_palpitations_hyperventilation",
            "tingling.*fingers": "panic_palpitations_hyperventilation"
        })

        logger.info(f"Loaded {len(mock_evidence)} evidence entries for {len(self.evidence)} diagnoses")

    def load_cache(self, cache_path: str):
        """Load LR evidence from JSON cache file"""
        try:
            with open(cache_path, 'r') as f:
                cache_data = json.load(f)

            # Parse evidence entries
            for dx, features in cache_data.get('evidence', {}).items():
                self.evidence[dx] = {}
                for feature_key, entry in features.items():
                    self.evidence[dx][feature_key] = LREvidence(**entry)

            # Parse feature mappings
            self.feature_mappings = cache_data.get('feature_mappings', {})

            # Parse correlation buckets
            for bucket_data in cache_data.get('correlation_buckets', []):
                bucket = CorrelationBucket(
                    name=bucket_data['name'],
                    features=set(bucket_data['features']),
                    max_multipliers=bucket_data.get('max_multipliers', 3)
                )
                self.correlation_buckets.append(bucket)

            logger.info(f"Loaded LR cache from {cache_path}")

        except Exception as e:
            logger.warning(f"Failed to load cache from {cache_path}: {e}")
            self._initialize_mock_cache()

    def extract_features(self, text: str) -> List[FeatureMatch]:
        """Extract and map features from clinical text to canonical keys"""
        text_lower = text.lower()
        matches = []

        for pattern, canonical_key in self.feature_mappings.items():
            for match in re.finditer(pattern, text_lower):
                # Check for negation
                start_pos = max(0, match.start() - 50)
                context = text_lower[start_pos:match.end()]

                negated = any(re.search(neg_pattern, context) for neg_pattern in self.negation_patterns)

                feature_match = FeatureMatch(
                    original_text=match.group(),
                    canonical_key=canonical_key,
                    negated=negated,
                    span_start=match.start(),
                    span_end=match.end(),
                    confidence=0.9  # High confidence for regex matches
                )
                matches.append(feature_match)

        return matches

    def _find_correlation_bucket(self, feature_key: str) -> Optional[CorrelationBucket]:
        """Find which correlation bucket a feature belongs to"""
        for bucket in self.correlation_buckets:
            if feature_key in bucket.features:
                return bucket
        return None

    def compute_bayesian_scores(self, features: List[FeatureMatch],
                               prior_odds: Dict[str, float]) -> Tuple[Dict[str, float], Dict[str, Any]]:
        """
        Compute Bayesian scores: O(dx) = O0(dx) × Π LR_i

        Uses correlation buckets to cap within-bucket multiplication
        Returns (posterior_odds, debug_info)
        """
        posterior_odds = prior_odds.copy()
        debug_info = {
            "applied_lrs": {},
            "bucket_caps": {},
            "missing_evidence": [],
            "negated_features": []
        }

        # Group features by correlation bucket
        bucket_features = {}
        unbucketed_features = []

        for feature in features:
            if feature.negated:
                debug_info["negated_features"].append(feature.canonical_key)
                continue

            bucket = self._find_correlation_bucket(feature.canonical_key)
            if bucket:
                if bucket.name not in bucket_features:
                    bucket_features[bucket.name] = []
                bucket_features[bucket.name].append(feature)
            else:
                unbucketed_features.append(feature)

        # Apply LRs for each diagnosis
        for dx in posterior_odds:
            debug_info["applied_lrs"][dx] = []

            # Process unbucketed features (no correlation limits)
            for feature in unbucketed_features:
                if dx in self.evidence and feature.canonical_key in self.evidence[dx]:
                    evidence = self.evidence[dx][feature.canonical_key]
                    lr = evidence.lr_positive
                    posterior_odds[dx] *= lr

                    debug_info["applied_lrs"][dx].append({
                        "feature": feature.canonical_key,
                        "lr": lr,
                        "bucket": "none"
                    })
                else:
                    debug_info["missing_evidence"].append(f"{dx}:{feature.canonical_key}")

            # Process bucketed features (with correlation caps)
            for bucket_name, bucket_feature_list in bucket_features.items():
                bucket = next(b for b in self.correlation_buckets if b.name == bucket_name)
                applied_count = 0

                for feature in bucket_feature_list:
                    if applied_count >= bucket.max_multipliers:
                        debug_info["bucket_caps"][bucket_name] = f"Capped at {bucket.max_multipliers}"
                        break

                    if dx in self.evidence and feature.canonical_key in self.evidence[dx]:
                        evidence = self.evidence[dx][feature.canonical_key]
                        lr = evidence.lr_positive
                        posterior_odds[dx] *= lr
                        applied_count += 1

                        debug_info["applied_lrs"][dx].append({
                            "feature": feature.canonical_key,
                            "lr": lr,
                            "bucket": bucket_name
                        })
                    else:
                        debug_info["missing_evidence"].append(f"{dx}:{feature.canonical_key}")

        return posterior_odds, debug_info

    def get_cache_coverage(self) -> Dict[str, Any]:
        """Return cache coverage statistics"""
        total_features = len(self.feature_mappings)
        dx_coverage = {}

        for dx, evidence_dict in self.evidence.items():
            dx_coverage[dx] = {
                "features_count": len(evidence_dict),
                "coverage_pct": len(evidence_dict) / total_features if total_features > 0 else 0
            }

        return {
            "total_canonical_features": total_features,
            "total_diagnoses": len(self.evidence),
            "diagnosis_coverage": dx_coverage,
            "correlation_buckets": len(self.correlation_buckets)
        }

    def get_evidence_for_feature(self, feature_key: str, diagnosis: str) -> Optional[LREvidence]:
        """Get evidence for specific feature-diagnosis pair"""
        return self.evidence.get(diagnosis, {}).get(feature_key)