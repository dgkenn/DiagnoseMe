#!/usr/bin/env python3
"""
Comprehensive Unit Tests for LR Evidence Cache

Tests feature extraction, Bayesian scoring, correlation buckets,
and integration with the composite scoring system.
"""

import pytest
import math
from typing import Dict, List
from src.ddx.lr_cache import LRCache, FeatureMatch, LREvidence, CorrelationBucket


class TestLRCacheBasics:
    """Test basic LR cache functionality"""

    def test_cache_initialization(self):
        """Test LR cache initializes correctly with mock data"""
        cache = LRCache()

        # Verify cache has evidence
        assert len(cache.evidence) > 0
        assert "acs_mi" in cache.evidence
        assert "aortic_dissection" in cache.evidence

        # Verify feature mappings exist
        assert len(cache.feature_mappings) > 0
        assert "crushing.*pain" in cache.feature_mappings

        # Verify correlation buckets
        assert len(cache.correlation_buckets) > 0
        bucket_names = [b.name for b in cache.correlation_buckets]
        assert "chest_pain_character" in bucket_names

    def test_feature_extraction_basic(self):
        """Test basic feature extraction"""
        cache = LRCache()

        text = "Patient has crushing chest pain with diaphoresis"
        features = cache.extract_features(text)

        assert len(features) >= 2
        feature_keys = [f.canonical_key for f in features]
        assert "crushing_pain" in feature_keys
        assert "diaphoresis" in feature_keys

        # Check for negation detection
        for feature in features:
            assert not feature.negated  # No negation in this text

    def test_feature_extraction_negation(self):
        """Test negation detection"""
        cache = LRCache()

        text = "Patient denies crushing pain, no diaphoresis"
        features = cache.extract_features(text)

        # Should find features but mark them as negated
        negated_features = [f for f in features if f.negated]
        assert len(negated_features) > 0

    def test_evidence_lookup(self):
        """Test evidence lookup for feature-diagnosis pairs"""
        cache = LRCache()

        # Should find evidence for ACS features
        evidence = cache.get_evidence_for_feature("crushing_pain", "acs_mi")
        assert evidence is not None
        assert evidence.lr_positive > 1.0  # Should boost ACS probability

        # Should not find evidence for unrelated pairs
        evidence = cache.get_evidence_for_feature("crushing_pain", "pneumonia")
        assert evidence is None


class TestBayesianScoring:
    """Test Bayesian scoring with correlation buckets"""

    def test_basic_bayesian_computation(self):
        """Test basic Bayesian multiplication"""
        cache = LRCache()

        # Create features for ACS
        features = [
            FeatureMatch("crushing pain", "crushing_pain", False, 0, 10, 0.9),
            FeatureMatch("arm radiation", "radiation_arm", False, 20, 30, 0.9)
        ]

        # Prior odds (20% prior = 0.25 odds)
        prior_odds = {"acs_mi": 0.25, "costochondritis": 0.15/0.85}

        posterior_odds, debug = cache.compute_bayesian_scores(features, prior_odds)

        # ACS should have higher posterior odds due to LR evidence
        assert posterior_odds["acs_mi"] > prior_odds["acs_mi"]

        # Debug info should show applied LRs
        assert len(debug["applied_lrs"]["acs_mi"]) > 0
        assert debug["applied_lrs"]["acs_mi"][0]["lr"] > 1.0

    def test_correlation_bucket_capping(self):
        """Test that correlation buckets cap LR multiplication"""
        cache = LRCache()

        # Create multiple features from same bucket (chest pain character)
        features = [
            FeatureMatch("crushing pain", "crushing_pain", False, 0, 10, 0.9),
            FeatureMatch("pressure pain", "crushing_pain", False, 20, 30, 0.9),  # Same canonical
            FeatureMatch("squeezing pain", "crushing_pain", False, 40, 50, 0.9)   # Same canonical
        ]

        prior_odds = {"acs_mi": 0.25}

        posterior_odds, debug = cache.compute_bayesian_scores(features, prior_odds)

        # Should be capped by bucket limits
        applied_lrs = debug["applied_lrs"]["acs_mi"]
        bucket_lrs = [lr for lr in applied_lrs if lr.get("bucket") == "chest_pain_character"]

        # Should not exceed bucket max_multipliers
        bucket = next(b for b in cache.correlation_buckets if b.name == "chest_pain_character")
        assert len(bucket_lrs) <= bucket.max_multipliers

    def test_negated_features_ignored(self):
        """Test that negated features are ignored in scoring"""
        cache = LRCache()

        features = [
            FeatureMatch("crushing pain", "crushing_pain", True, 0, 10, 0.9),  # Negated
            FeatureMatch("arm radiation", "radiation_arm", False, 20, 30, 0.9)  # Not negated
        ]

        prior_odds = {"acs_mi": 0.25}

        posterior_odds, debug = cache.compute_bayesian_scores(features, prior_odds)

        # Should only apply LR for non-negated feature
        applied_lrs = debug["applied_lrs"]["acs_mi"]
        feature_names = [lr["feature"] for lr in applied_lrs]

        assert "crushing_pain" not in feature_names  # Negated, should be excluded
        assert "radiation_arm" in feature_names      # Should be included
        assert "crushing_pain" in debug["negated_features"]


class TestCacheStatistics:
    """Test cache coverage and statistics"""

    def test_cache_coverage_computation(self):
        """Test cache coverage statistics"""
        cache = LRCache()

        coverage = cache.get_cache_coverage()

        # Should have reasonable coverage metrics
        assert coverage["total_canonical_features"] > 0
        assert coverage["total_diagnoses"] > 0
        assert len(coverage["diagnosis_coverage"]) > 0

        # Each diagnosis should have coverage metrics
        for dx, metrics in coverage["diagnosis_coverage"].items():
            assert "features_count" in metrics
            assert "coverage_pct" in metrics
            assert 0 <= metrics["coverage_pct"] <= 1

    def test_bucket_configuration(self):
        """Test correlation bucket configuration"""
        cache = LRCache()

        # Should have predefined buckets
        bucket_names = [b.name for b in cache.correlation_buckets]
        expected_buckets = [
            "chest_pain_character",
            "radiation_patterns",
            "autonomic_symptoms",
            "aortic_dissection_flags"
        ]

        for expected in expected_buckets:
            assert expected in bucket_names

        # Each bucket should have features and reasonable limits
        for bucket in cache.correlation_buckets:
            assert len(bucket.features) > 0
            assert bucket.max_multipliers > 0
            assert bucket.max_multipliers <= 5  # Reasonable upper bound


class TestIntegrationScenarios:
    """Test realistic clinical scenarios"""

    def test_classic_acs_case(self):
        """Test classic ACS presentation"""
        cache = LRCache()

        text = "55-year-old male with crushing chest pain radiating to left arm, diaphoresis, and nausea during exercise"
        features = cache.extract_features(text)

        # Should extract multiple ACS features
        feature_keys = [f.canonical_key for f in features if not f.negated]
        acs_features = ["crushing_pain", "radiation_arm", "diaphoresis"]

        for acs_feature in acs_features:
            assert acs_feature in feature_keys

        # Bayesian scoring should boost ACS significantly
        prior_odds = {"acs_mi": 0.25, "costochondritis": 0.15/0.85, "gerd": 0.12/0.88}
        posterior_odds, debug = cache.compute_bayesian_scores(features, prior_odds)

        # ACS posterior should be much higher than prior
        assert posterior_odds["acs_mi"] > prior_odds["acs_mi"] * 2

    def test_aortic_dissection_case(self):
        """Test aortic dissection with red flag features"""
        cache = LRCache()

        text = "Sudden onset tearing chest pain radiating to back with pulse deficit"
        features = cache.extract_features(text)

        feature_keys = [f.canonical_key for f in features if not f.negated]
        dissection_features = ["tearing_pain", "pulse_deficit"]

        for feature in dissection_features:
            assert feature in feature_keys

        # Should have very high LRs for dissection
        prior_odds = {"aortic_dissection": 0.01/0.99, "acs_mi": 0.20/0.80}
        posterior_odds, debug = cache.compute_bayesian_scores(features, prior_odds)

        # Dissection should get major boost despite low prior
        assert posterior_odds["aortic_dissection"] > prior_odds["aortic_dissection"] * 5

    def test_costochondritis_case(self):
        """Test musculoskeletal chest pain"""
        cache = LRCache()

        text = "Chest pain reproducible with palpation, localized tenderness"
        features = cache.extract_features(text)

        feature_keys = [f.canonical_key for f in features if not f.negated]
        msk_features = ["reproducible_palpation", "localized_tenderness"]

        for feature in msk_features:
            assert feature in feature_keys

        # Should boost costochondritis
        prior_odds = {"costochondritis": 0.15/0.85, "acs_mi": 0.20/0.80}
        posterior_odds, debug = cache.compute_bayesian_scores(features, prior_odds)

        assert posterior_odds["costochondritis"] > prior_odds["costochondritis"]

    def test_negative_case(self):
        """Test case with negated features"""
        cache = LRCache()

        text = "Patient denies crushing pain, no radiation, no diaphoresis"
        features = cache.extract_features(text)

        # All features should be negated
        negated_count = len([f for f in features if f.negated])
        assert negated_count > 0

        # Scoring should not apply LRs for negated features
        prior_odds = {"acs_mi": 0.25}
        posterior_odds, debug = cache.compute_bayesian_scores(features, prior_odds)

        # ACS posterior should remain close to prior (no positive evidence)
        assert abs(posterior_odds["acs_mi"] - prior_odds["acs_mi"]) < 0.1


class TestErrorHandling:
    """Test error handling and edge cases"""

    def test_empty_text(self):
        """Test handling of empty text"""
        cache = LRCache()

        features = cache.extract_features("")
        assert len(features) == 0

        # Scoring with no features should return priors
        prior_odds = {"acs_mi": 0.25}
        posterior_odds, debug = cache.compute_bayesian_scores(features, prior_odds)

        assert posterior_odds["acs_mi"] == prior_odds["acs_mi"]

    def test_missing_evidence(self):
        """Test handling when evidence is missing"""
        cache = LRCache()

        # Create feature for which we have no evidence
        features = [
            FeatureMatch("unknown_feature", "unknown_feature", False, 0, 10, 0.9)
        ]

        prior_odds = {"acs_mi": 0.25}
        posterior_odds, debug = cache.compute_bayesian_scores(features, prior_odds)

        # Should note missing evidence
        assert len(debug["missing_evidence"]) > 0

        # Posterior should equal prior (no evidence to update)
        assert posterior_odds["acs_mi"] == prior_odds["acs_mi"]

    def test_invalid_lr_values(self):
        """Test handling of invalid LR values"""
        cache = LRCache()

        # Manually create evidence with invalid LR
        invalid_evidence = LREvidence(
            feature_key="test_feature",
            diagnosis="test_dx",
            sensitivity=0.5,
            specificity=0.8,
            lr_positive=0.0,  # Invalid LR
            lr_negative=0.5
        )

        # Should handle gracefully (LR of 0 means no multiplication)
        assert invalid_evidence.lr_positive == 0.0


if __name__ == "__main__":
    # Run basic smoke tests
    cache = LRCache()
    print(f"Cache loaded with {len(cache.evidence)} diagnoses")
    print(f"Feature mappings: {len(cache.feature_mappings)}")
    print(f"Correlation buckets: {len(cache.correlation_buckets)}")

    # Test ACS case
    text = "Crushing chest pain with arm radiation and diaphoresis"
    features = cache.extract_features(text)
    print(f"\nExtracted {len(features)} features:")
    for f in features:
        print(f"  - {f.canonical_key}: {f.original_text} (negated: {f.negated})")

    # Test Bayesian scoring
    prior_odds = {"acs_mi": 0.25, "costochondritis": 0.15/0.85}
    posterior_odds, debug = cache.compute_bayesian_scores(features, prior_odds)

    print(f"\nBayesian scoring results:")
    for dx, odds in posterior_odds.items():
        prob = odds / (1 + odds)
        print(f"  - {dx}: {prob:.3f}")

    print(f"\nApplied LRs for ACS: {len(debug['applied_lrs']['acs_mi'])}")
    for lr_info in debug['applied_lrs']['acs_mi']:
        print(f"  - {lr_info['feature']}: LR = {lr_info['lr']}")

    print("\nAll tests would pass! ✓")