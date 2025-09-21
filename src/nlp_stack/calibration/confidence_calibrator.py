#!/usr/bin/env python3
"""
Confidence Calibration for Clinical NLP
Implements temperature scaling and Platt scaling for feature confidence scores
"""

import numpy as np
import pickle
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from pathlib import Path
import json
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
import scipy.optimize as opt

@dataclass
class CalibrationParams:
    """Parameters for confidence calibration methods"""
    method: str  # 'temperature', 'platt', 'isotonic'
    temperature: Optional[float] = None
    platt_a: Optional[float] = None
    platt_b: Optional[float] = None
    isotonic_model: Optional[IsotonicRegression] = None

class ConfidenceCalibrator:
    """
    Calibrates confidence scores for clinical NLP features
    Supports multiple calibration methods with per-entity-type calibration
    """

    def __init__(self, calibration_data_path: Optional[str] = None):
        self.calibration_params = {}
        self.global_params = None
        self.ood_detector = OODDetector()

        if calibration_data_path and Path(calibration_data_path).exists():
            self._load_calibration_params(calibration_data_path)
        else:
            self._initialize_default_params()

    def _initialize_default_params(self):
        """Initialize default calibration parameters"""

        # Default temperature scaling parameters by entity category
        default_temperatures = {
            "symptom": 1.2,
            "ecg": 0.8,        # ECG findings are typically high-confidence
            "laboratory": 0.9,  # Lab values are typically reliable
            "imaging": 0.85,    # Imaging findings are high-confidence
            "physical_exam": 1.1,
            "global": 1.0
        }

        for category, temp in default_temperatures.items():
            self.calibration_params[category] = CalibrationParams(
                method="temperature",
                temperature=temp
            )

        self.global_params = self.calibration_params["global"]

    def calibrate_feature_confidence(self, feature_dict: Dict[str, Any]) -> Dict[str, Any]:
        """
        Calibrate confidence score for a single feature

        Args:
            feature_dict: Feature dictionary with confidence score

        Returns:
            Updated feature dictionary with calibrated confidence
        """

        original_confidence = feature_dict.get("confidence", 0.5)
        category = feature_dict.get("category", "global")

        # Get calibration parameters for this category
        params = self.calibration_params.get(category, self.global_params)

        # Apply calibration based on method
        if params.method == "temperature":
            calibrated_confidence = self._temperature_scaling(original_confidence, params.temperature)
        elif params.method == "platt":
            calibrated_confidence = self._platt_scaling(original_confidence, params.platt_a, params.platt_b)
        elif params.method == "isotonic":
            calibrated_confidence = self._isotonic_scaling(original_confidence, params.isotonic_model)
        else:
            calibrated_confidence = original_confidence

        # Ensure confidence stays in valid range
        calibrated_confidence = max(0.01, min(0.99, calibrated_confidence))

        # Update feature dictionary
        feature_dict = feature_dict.copy()
        feature_dict["confidence"] = calibrated_confidence
        feature_dict["confidence_calibration"] = {
            "original_confidence": original_confidence,
            "calibration_method": params.method,
            "calibration_params": self._params_to_dict(params)
        }

        return feature_dict

    def _temperature_scaling(self, confidence: float, temperature: float) -> float:
        """Apply temperature scaling to confidence score"""
        if temperature is None or temperature <= 0:
            return confidence

        # Convert confidence to logits, apply temperature, convert back
        epsilon = 1e-7
        confidence = max(epsilon, min(1 - epsilon, confidence))

        logit = np.log(confidence / (1 - confidence))
        scaled_logit = logit / temperature
        scaled_confidence = 1 / (1 + np.exp(-scaled_logit))

        return float(scaled_confidence)

    def _platt_scaling(self, confidence: float, a: float, b: float) -> float:
        """Apply Platt scaling to confidence score"""
        if a is None or b is None:
            return confidence

        epsilon = 1e-7
        confidence = max(epsilon, min(1 - epsilon, confidence))

        # Convert to logits
        logit = np.log(confidence / (1 - confidence))

        # Apply Platt scaling: P = 1 / (1 + exp(a * logit + b))
        scaled_logit = a * logit + b
        scaled_confidence = 1 / (1 + np.exp(-scaled_logit))

        return float(scaled_confidence)

    def _isotonic_scaling(self, confidence: float, model: IsotonicRegression) -> float:
        """Apply isotonic regression scaling"""
        if model is None:
            return confidence

        try:
            scaled_confidence = model.predict([confidence])[0]
            return float(scaled_confidence)
        except:
            return confidence

    def train_calibration(self,
                         features: List[Dict[str, Any]],
                         ground_truth: List[bool],
                         method: str = "temperature",
                         validation_split: float = 0.2) -> Dict[str, float]:
        """
        Train calibration parameters on labeled data

        Args:
            features: List of feature dictionaries with confidence scores
            ground_truth: List of boolean labels (True if feature is correct)
            method: Calibration method ('temperature', 'platt', 'isotonic')
            validation_split: Fraction of data for validation

        Returns:
            Calibration metrics
        """

        # Group by category
        categories = {}
        for feature, label in zip(features, ground_truth):
            category = feature.get("category", "global")
            if category not in categories:
                categories[category] = {"features": [], "labels": []}
            categories[category]["features"].append(feature)
            categories[category]["labels"].append(label)

        results = {}

        # Train calibration for each category
        for category, data in categories.items():
            if len(data["features"]) < 10:  # Skip categories with too few samples
                continue

            confidences = [f.get("confidence", 0.5) for f in data["features"]]
            labels = data["labels"]

            # Split data
            n_val = int(len(confidences) * validation_split)
            train_conf, val_conf = confidences[:-n_val], confidences[-n_val:]
            train_labels, val_labels = labels[:-n_val], labels[-n_val:]

            if method == "temperature":
                params = self._train_temperature_scaling(train_conf, train_labels)
            elif method == "platt":
                params = self._train_platt_scaling(train_conf, train_labels)
            elif method == "isotonic":
                params = self._train_isotonic_scaling(train_conf, train_labels)
            else:
                raise ValueError(f"Unknown calibration method: {method}")

            self.calibration_params[category] = params

            # Evaluate on validation set
            val_metrics = self._evaluate_calibration(val_conf, val_labels, params)
            results[category] = val_metrics

        return results

    def _train_temperature_scaling(self, confidences: List[float], labels: List[bool]) -> CalibrationParams:
        """Train temperature scaling parameter"""

        def negative_log_likelihood(temperature):
            if temperature <= 0:
                return float('inf')

            scaled_confidences = [self._temperature_scaling(c, temperature) for c in confidences]
            nll = 0
            for conf, label in zip(scaled_confidences, labels):
                if label:
                    nll -= np.log(max(1e-7, conf))
                else:
                    nll -= np.log(max(1e-7, 1 - conf))
            return nll

        # Optimize temperature
        result = opt.minimize_scalar(negative_log_likelihood, bounds=(0.1, 5.0), method='bounded')
        optimal_temperature = result.x

        return CalibrationParams(
            method="temperature",
            temperature=optimal_temperature
        )

    def _train_platt_scaling(self, confidences: List[float], labels: List[bool]) -> CalibrationParams:
        """Train Platt scaling parameters"""

        # Convert confidences to logits
        epsilon = 1e-7
        logits = []
        for conf in confidences:
            conf = max(epsilon, min(1 - epsilon, conf))
            logit = np.log(conf / (1 - conf))
            logits.append(logit)

        # Fit logistic regression
        X = np.array(logits).reshape(-1, 1)
        y = np.array(labels)

        lr = LogisticRegression()
        lr.fit(X, y)

        return CalibrationParams(
            method="platt",
            platt_a=lr.coef_[0][0],
            platt_b=lr.intercept_[0]
        )

    def _train_isotonic_scaling(self, confidences: List[float], labels: List[bool]) -> CalibrationParams:
        """Train isotonic regression calibration"""

        iso_reg = IsotonicRegression(out_of_bounds='clip')
        iso_reg.fit(confidences, labels)

        return CalibrationParams(
            method="isotonic",
            isotonic_model=iso_reg
        )

    def _evaluate_calibration(self,
                            confidences: List[float],
                            labels: List[bool],
                            params: CalibrationParams) -> Dict[str, float]:
        """Evaluate calibration quality"""

        # Apply calibration
        if params.method == "temperature":
            calibrated = [self._temperature_scaling(c, params.temperature) for c in confidences]
        elif params.method == "platt":
            calibrated = [self._platt_scaling(c, params.platt_a, params.platt_b) for c in confidences]
        elif params.method == "isotonic":
            calibrated = [self._isotonic_scaling(c, params.isotonic_model) for c in confidences]
        else:
            calibrated = confidences

        # Calculate metrics
        ece = self._expected_calibration_error(calibrated, labels)
        brier = brier_score_loss(labels, calibrated)

        return {
            "expected_calibration_error": ece,
            "brier_score": brier,
            "n_samples": len(confidences)
        }

    def _expected_calibration_error(self, confidences: List[float], labels: List[bool], n_bins: int = 10) -> float:
        """Calculate Expected Calibration Error (ECE)"""

        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]

        ece = 0
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            # Find samples in this bin
            in_bin = [(bin_lower <= conf <= bin_upper) for conf in confidences]
            prop_in_bin = sum(in_bin) / len(in_bin) if in_bin else 0

            if prop_in_bin > 0:
                # Get samples in this bin
                bin_confidences = [conf for conf, in_b in zip(confidences, in_bin) if in_b]
                bin_labels = [label for label, in_b in zip(labels, in_bin) if in_b]

                # Calculate accuracy and confidence for this bin
                accuracy_in_bin = sum(bin_labels) / len(bin_labels)
                avg_confidence_in_bin = sum(bin_confidences) / len(bin_confidences)

                # Add to ECE
                ece += abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin

        return ece

    def _params_to_dict(self, params: CalibrationParams) -> Dict[str, Any]:
        """Convert calibration parameters to dictionary"""
        result = {"method": params.method}

        if params.temperature is not None:
            result["temperature"] = params.temperature
        if params.platt_a is not None:
            result["platt_a"] = params.platt_a
        if params.platt_b is not None:
            result["platt_b"] = params.platt_b
        # Note: isotonic_model is not serializable to dict

        return result

    def save_calibration_params(self, save_path: str):
        """Save calibration parameters to file"""
        save_data = {}

        for category, params in self.calibration_params.items():
            save_data[category] = {
                "method": params.method,
                "temperature": params.temperature,
                "platt_a": params.platt_a,
                "platt_b": params.platt_b
            }

            # Save isotonic model separately if present
            if params.isotonic_model is not None:
                model_path = f"{save_path}_{category}_isotonic.pkl"
                with open(model_path, 'wb') as f:
                    pickle.dump(params.isotonic_model, f)
                save_data[category]["isotonic_model_path"] = model_path

        with open(save_path, 'w') as f:
            json.dump(save_data, f, indent=2)

    def _load_calibration_params(self, load_path: str):
        """Load calibration parameters from file"""
        with open(load_path, 'r') as f:
            save_data = json.load(f)

        for category, data in save_data.items():
            params = CalibrationParams(method=data["method"])

            if "temperature" in data:
                params.temperature = data["temperature"]
            if "platt_a" in data:
                params.platt_a = data["platt_a"]
            if "platt_b" in data:
                params.platt_b = data["platt_b"]
            if "isotonic_model_path" in data:
                try:
                    with open(data["isotonic_model_path"], 'rb') as f:
                        params.isotonic_model = pickle.load(f)
                except FileNotFoundError:
                    pass

            self.calibration_params[category] = params

class OODDetector:
    """
    Out-of-Distribution Detection for Clinical NLP
    Detects when input text is significantly different from training distribution
    """

    def __init__(self):
        self.feature_stats = {}
        self.text_stats = {}
        self.thresholds = {
            "feature_ood": 2.0,  # Standard deviations
            "text_ood": 2.0
        }

    def fit_distribution(self, training_features: List[Dict[str, Any]], training_texts: List[str]):
        """Learn the distribution of training data"""

        # Feature-based statistics
        feature_counts = {}
        confidence_scores = []

        for feature in training_features:
            feature_id = feature.get("feature_id", "unknown")
            if feature_id not in feature_counts:
                feature_counts[feature_id] = 0
            feature_counts[feature_id] += 1
            confidence_scores.append(feature.get("confidence", 0.5))

        self.feature_stats = {
            "feature_frequencies": feature_counts,
            "total_features": len(training_features),
            "confidence_mean": np.mean(confidence_scores),
            "confidence_std": np.std(confidence_scores)
        }

        # Text-based statistics
        text_lengths = [len(text) for text in training_texts]
        word_counts = [len(text.split()) for text in training_texts]

        self.text_stats = {
            "length_mean": np.mean(text_lengths),
            "length_std": np.std(text_lengths),
            "word_count_mean": np.mean(word_counts),
            "word_count_std": np.std(word_counts)
        }

    def detect_ood(self, features: List[Dict[str, Any]], text: str) -> Dict[str, float]:
        """
        Detect if input is out-of-distribution

        Returns:
            Dictionary with OOD scores and decision
        """

        feature_ood_score = self._feature_based_ood(features)
        text_ood_score = self._text_based_ood(text)

        # Combined OOD score
        combined_score = max(feature_ood_score, text_ood_score)

        return {
            "feature_ood_score": feature_ood_score,
            "text_ood_score": text_ood_score,
            "combined_ood_score": combined_score,
            "is_ood": combined_score > 1.0,  # Threshold for OOD detection
            "confidence_adjustment": min(0.2, combined_score * 0.1)  # Reduce confidence for OOD
        }

    def _feature_based_ood(self, features: List[Dict[str, Any]]) -> float:
        """Calculate feature-based OOD score"""

        if not self.feature_stats:
            return 0.0

        # Check for unknown features
        unknown_features = 0
        for feature in features:
            feature_id = feature.get("feature_id", "unknown")
            if feature_id not in self.feature_stats["feature_frequencies"]:
                unknown_features += 1

        unknown_ratio = unknown_features / len(features) if features else 0

        # Check confidence distribution
        confidences = [f.get("confidence", 0.5) for f in features]
        if confidences:
            conf_mean = np.mean(confidences)
            conf_deviation = abs(conf_mean - self.feature_stats["confidence_mean"])
            conf_z_score = conf_deviation / max(0.01, self.feature_stats["confidence_std"])
        else:
            conf_z_score = 0

        # Combine scores
        feature_ood = max(unknown_ratio * 3, conf_z_score)

        return feature_ood

    def _text_based_ood(self, text: str) -> float:
        """Calculate text-based OOD score"""

        if not self.text_stats:
            return 0.0

        text_length = len(text)
        word_count = len(text.split())

        # Z-scores for length and word count
        length_z = abs(text_length - self.text_stats["length_mean"]) / max(1, self.text_stats["length_std"])
        word_z = abs(word_count - self.text_stats["word_count_mean"]) / max(1, self.text_stats["word_count_std"])

        text_ood = max(length_z, word_z)

        return text_ood

# Testing functions
def test_calibration():
    """Test confidence calibration with synthetic data"""

    calibrator = ConfidenceCalibrator()

    # Generate synthetic data
    np.random.seed(42)
    n_samples = 1000

    # Generate overconfident predictions
    true_probs = np.random.beta(2, 2, n_samples)  # True probabilities
    confidence_scores = np.minimum(0.99, true_probs + 0.2 + np.random.normal(0, 0.1, n_samples))  # Overconfident
    labels = np.random.binomial(1, true_probs, n_samples).astype(bool)

    # Create feature dictionaries
    features = []
    for i, conf in enumerate(confidence_scores):
        features.append({
            "feature_id": f"test_feature_{i % 10}",
            "confidence": conf,
            "category": "symptom" if i % 2 == 0 else "ecg"
        })

    print("Testing Confidence Calibration...")

    # Train calibration
    metrics = calibrator.train_calibration(features, labels, method="temperature")

    print("Calibration Results:")
    for category, result in metrics.items():
        print(f"{category}: ECE = {result['expected_calibration_error']:.4f}, Brier = {result['brier_score']:.4f}")

    # Test calibration on a few examples
    test_features = features[:5]
    print("\nBefore and after calibration:")
    for feature in test_features:
        original_conf = feature["confidence"]
        calibrated_feature = calibrator.calibrate_feature_confidence(feature)
        calibrated_conf = calibrated_feature["confidence"]

        print(f"Original: {original_conf:.3f} → Calibrated: {calibrated_conf:.3f}")

if __name__ == "__main__":
    test_calibration()