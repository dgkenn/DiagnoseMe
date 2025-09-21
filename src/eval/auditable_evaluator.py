#!/usr/bin/env python3
"""
Auditable Evaluator with Auto-Learning Hooks
Evaluates the new auditable output format and provides learning feedback
"""

import json
import requests
from typing import List, Dict, Any, Optional
from datetime import datetime
from dataclasses import dataclass
import re

from src.api.schemas.auditable_output import AuditableResponse, AuditLabel


@dataclass
class EvaluationResult:
    case_id: str
    correct: bool
    expected_diagnosis: str
    predicted_diagnosis: str
    audit_labels: List[AuditLabel]
    confidence_assessment: str
    learning_notes: str
    redacted_response: Dict[str, Any]


class RedactionUtilities:
    """Quick redaction rules for privacy-safe logging"""

    @staticmethod
    def redact_personal_info(text: str) -> str:
        """Remove personal identifiers from text"""
        # Remove potential names (capitalized words that aren't medical terms)
        medical_terms = {
            'MI', 'ACS', 'GERD', 'PE', 'COPD', 'CAD', 'HTN', 'DM', 'EKG', 'ECG',
            'CT', 'MRI', 'CXR', 'BP', 'HR', 'RR', 'O2', 'NSAIDS', 'PPI', 'CCB'
        }

        # Redact potential names (2+ consecutive capitals that aren't medical terms)
        text = re.sub(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b',
                     lambda m: m.group() if m.group() in medical_terms else '[NAME]',
                     text)

        # Redact specific age if >89 (HIPAA safe harbor)
        text = re.sub(r'\b(9[0-9]|[1-9]\d{2,})\s*(?:yo|y/o|year)', '[AGE>89]', text)

        # Redact phone numbers
        text = re.sub(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', '[PHONE]', text)

        # Redact email addresses
        text = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '[EMAIL]', text)

        # Redact addresses (basic pattern)
        text = re.sub(r'\b\d+\s+[\w\s]+(?:St|Street|Ave|Avenue|Rd|Road|Dr|Drive|Blvd|Boulevard)\b',
                     '[ADDRESS]', text, flags=re.IGNORECASE)

        return text

    @staticmethod
    def redact_response(response: Dict[str, Any]) -> Dict[str, Any]:
        """Redact an entire auditable response"""
        redacted = response.copy()

        # Redact text fields in parsed summary
        if 'parsed_summary' in redacted:
            summary = redacted['parsed_summary']
            if 'chief_complaint' in summary:
                summary['chief_complaint'] = RedactionUtilities.redact_personal_info(
                    summary['chief_complaint']
                )

            # Redact demographics if age > 89
            if 'demographics' in summary and 'age' in summary['demographics']:
                age = summary['demographics']['age']
                if isinstance(age, int) and age > 89:
                    summary['demographics']['age'] = '>89'

            # Redact text spans in features
            for feature_list in ['symptoms', 'physical_exam', 'history', 'investigations']:
                if feature_list in summary:
                    for feature in summary[feature_list]:
                        if 'text_span' in feature and feature['text_span']:
                            feature['text_span'] = RedactionUtilities.redact_personal_info(
                                feature['text_span']
                            )

        return redacted


class AuditableEvaluator:
    """Evaluates auditable DDX responses and provides learning feedback"""

    def __init__(self, api_base_url: str = "http://localhost:8001"):
        self.api_base_url = api_base_url
        self.redactor = RedactionUtilities()

    def evaluate_case(self, case_text: str, expected_diagnosis: str, case_id: str = None) -> EvaluationResult:
        """Evaluate a single case using the auditable endpoint"""

        if not case_id:
            case_id = f"eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        try:
            # Call auditable endpoint
            response = requests.post(
                f"{self.api_base_url}/auditable/ddx",
                json={
                    "text": case_text,
                    "request_id": case_id
                },
                timeout=30
            )

            if response.status_code != 200:
                return self._create_error_result(case_id, expected_diagnosis, f"API error: {response.status_code}")

            response_data = response.json()
            auditable_response = AuditableResponse(**response_data)

            # Evaluate correctness
            predicted_diagnosis = ""
            if auditable_response.ddx.diagnoses:
                predicted_diagnosis = auditable_response.ddx.diagnoses[0].diagnosis

            correct = self._check_correctness(expected_diagnosis, predicted_diagnosis)

            # Generate audit labels
            audit_labels = self._generate_audit_labels(auditable_response, expected_diagnosis, correct)

            # Assess confidence appropriateness
            confidence_assessment = self._assess_confidence(auditable_response, correct)

            # Generate learning notes
            learning_notes = self._generate_learning_notes(auditable_response, expected_diagnosis, correct)

            # Redact response for safe storage
            redacted_response = self.redactor.redact_response(response_data)

            return EvaluationResult(
                case_id=case_id,
                correct=correct,
                expected_diagnosis=expected_diagnosis,
                predicted_diagnosis=predicted_diagnosis,
                audit_labels=audit_labels,
                confidence_assessment=confidence_assessment,
                learning_notes=learning_notes,
                redacted_response=redacted_response
            )

        except Exception as e:
            return self._create_error_result(case_id, expected_diagnosis, f"Error: {str(e)}")

    def _check_correctness(self, expected: str, predicted: str) -> bool:
        """Check if prediction matches expected diagnosis"""
        # Normalize diagnosis names for comparison
        expected_norm = expected.lower().replace("/", "").replace(" ", "")
        predicted_norm = predicted.lower().replace("/", "").replace(" ", "")

        # Direct match
        if expected_norm == predicted_norm:
            return True

        # Partial matches for common variants
        partial_matches = [
            ("acutecoronarysyndrome", "mi"),
            ("myocardialinfarction", "acs"),
            ("gerdesophagitis", "gerd"),
            ("esophagitis", "gerd"),
            ("pericarditis", "myopericarditis"),
            ("costochondritis", "msk"),
            ("mskchestwallpain", "costochondritis"),
            ("anxiety", "panic"),
            ("panic", "anxiety")
        ]

        for variant1, variant2 in partial_matches:
            if (variant1 in expected_norm and variant2 in predicted_norm) or \
               (variant2 in expected_norm and variant1 in predicted_norm):
                return True

        return False

    def _generate_audit_labels(self, response: AuditableResponse, expected: str, correct: bool) -> List[AuditLabel]:
        """Generate appropriate audit labels"""
        labels = []

        if correct:
            labels.append(AuditLabel.CORRECT)
        else:
            labels.append(AuditLabel.INCORRECT)

        # Check for red flag appropriateness
        if "dissection" in expected.lower() or "mi" in expected.lower() or "pe" in expected.lower():
            if response.red_flags.level.value in ["none", "low"]:
                labels.append(AuditLabel.MISSED_RED_FLAG)
        elif response.red_flags.level.value in ["high", "critical"]:
            if not any(serious in expected.lower() for serious in ["dissection", "mi", "pe", "tamponade"]):
                labels.append(AuditLabel.FALSE_RED_FLAG)

        # Check confidence appropriateness
        if response.confidence_summary.overall_confidence.value == "very_high" and not correct:
            labels.append(AuditLabel.OVERCONFIDENT)
        elif response.confidence_summary.overall_confidence.value in ["very_low", "low"] and correct:
            labels.append(AuditLabel.UNDERCONFIDENT)

        # Check reasoning quality
        if not response.ddx.diagnoses or not response.ddx.diagnoses[0].evidence_for:
            labels.append(AuditLabel.INSUFFICIENT_REASONING)

        return labels

    def _assess_confidence(self, response: AuditableResponse, correct: bool) -> str:
        """Assess if confidence level is appropriate"""
        confidence_level = response.confidence_summary.overall_confidence.value

        if correct:
            if confidence_level in ["high", "very_high"]:
                return "Appropriately confident (correct prediction)"
            elif confidence_level == "moderate":
                return "Moderately confident (correct but could be higher)"
            else:
                return "Underconfident (correct but low confidence)"
        else:
            if confidence_level in ["high", "very_high"]:
                return "Overconfident (wrong but high confidence)"
            elif confidence_level == "moderate":
                return "Appropriately uncertain (wrong with moderate confidence)"
            else:
                return "Appropriately uncertain (wrong with low confidence)"

    def _generate_learning_notes(self, response: AuditableResponse, expected: str, correct: bool) -> str:
        """Generate specific learning notes for this case"""
        notes = []

        if not correct:
            predicted = response.ddx.diagnoses[0].diagnosis if response.ddx.diagnoses else "Unknown"
            notes.append(f"Misclassification: Expected {expected}, predicted {predicted}")

            # Identify specific learning opportunities
            if "gerd" in expected.lower():
                if not any("antacid" in symptom.feature.lower() for symptom in response.parsed_summary.symptoms):
                    notes.append("Missing GERD discriminator: antacid response not captured")

            if "pericarditis" in expected.lower():
                if not any("position" in exam.feature.lower() for exam in response.parsed_summary.physical_exam):
                    notes.append("Missing pericarditis discriminator: positional factors not captured")

            if "anxiety" in predicted.lower() and "anxiety" not in expected.lower():
                notes.append("Possible anxiety over-prediction bias")

        # Feature extraction quality
        total_features = (len(response.parsed_summary.symptoms) +
                         len(response.parsed_summary.physical_exam) +
                         len(response.parsed_summary.investigations))

        if total_features < 5:
            notes.append("Low feature extraction count - improve parser coverage")

        if len(response.parsed_summary.missing_discriminators) > 3:
            notes.append("Many missing discriminators - consider more comprehensive questioning")

        return "; ".join(notes) if notes else "No specific learning opportunities identified"

    def _create_error_result(self, case_id: str, expected: str, error_msg: str) -> EvaluationResult:
        """Create an error result when evaluation fails"""
        return EvaluationResult(
            case_id=case_id,
            correct=False,
            expected_diagnosis=expected,
            predicted_diagnosis="ERROR",
            audit_labels=[AuditLabel.INCORRECT],
            confidence_assessment="Error occurred",
            learning_notes=f"Evaluation error: {error_msg}",
            redacted_response={}
        )

    def evaluate_batch(self, test_cases: List[Dict[str, str]]) -> Dict[str, Any]:
        """Evaluate a batch of test cases"""
        results = []
        correct_count = 0

        for i, case in enumerate(test_cases):
            case_id = f"batch_eval_{i+1}"
            result = self.evaluate_case(
                case["text"],
                case["expected_diagnosis"],
                case_id
            )
            results.append(result)

            if result.correct:
                correct_count += 1

        # Generate batch learning insights
        learning_insights = self._generate_batch_insights(results)

        return {
            "total_cases": len(test_cases),
            "correct_cases": correct_count,
            "accuracy": correct_count / len(test_cases) if test_cases else 0,
            "results": results,
            "learning_insights": learning_insights,
            "timestamp": datetime.now().isoformat()
        }

    def _generate_batch_insights(self, results: List[EvaluationResult]) -> Dict[str, Any]:
        """Generate learning insights from batch evaluation"""
        insights = {
            "common_misclassifications": {},
            "confidence_issues": [],
            "missing_features": [],
            "red_flag_issues": []
        }

        # Analyze common misclassifications
        for result in results:
            if not result.correct:
                error_pair = f"{result.expected_diagnosis} -> {result.predicted_diagnosis}"
                insights["common_misclassifications"][error_pair] = \
                    insights["common_misclassifications"].get(error_pair, 0) + 1

        # Analyze confidence issues
        overconfident_count = sum(1 for r in results if AuditLabel.OVERCONFIDENT in r.audit_labels)
        underconfident_count = sum(1 for r in results if AuditLabel.UNDERCONFIDENT in r.audit_labels)

        if overconfident_count > 0:
            insights["confidence_issues"].append(f"Overconfident in {overconfident_count} cases")
        if underconfident_count > 0:
            insights["confidence_issues"].append(f"Underconfident in {underconfident_count} cases")

        # Red flag issues
        missed_red_flags = sum(1 for r in results if AuditLabel.MISSED_RED_FLAG in r.audit_labels)
        false_red_flags = sum(1 for r in results if AuditLabel.FALSE_RED_FLAG in r.audit_labels)

        if missed_red_flags > 0:
            insights["red_flag_issues"].append(f"Missed red flags in {missed_red_flags} cases")
        if false_red_flags > 0:
            insights["red_flag_issues"].append(f"False red flags in {false_red_flags} cases")

        return insights


def auto_learning_hook(evaluation_result: EvaluationResult) -> Dict[str, Any]:
    """Auto-learning hook that processes evaluation results for system improvement"""

    learning_actions = []

    # Generate specific learning actions based on audit labels
    if AuditLabel.INCORRECT in evaluation_result.audit_labels:
        if "anxiety" in evaluation_result.predicted_diagnosis.lower() and \
           "anxiety" not in evaluation_result.expected_diagnosis.lower():
            learning_actions.append({
                "action": "reduce_anxiety_bias",
                "specifics": "Decrease anxiety/panic scoring weights",
                "priority": "high"
            })

        if "gerd" in evaluation_result.expected_diagnosis.lower():
            learning_actions.append({
                "action": "improve_gerd_recognition",
                "specifics": "Add GERD-specific discriminators",
                "priority": "high"
            })

    if AuditLabel.OVERCONFIDENT in evaluation_result.audit_labels:
        learning_actions.append({
            "action": "calibrate_confidence",
            "specifics": "Reduce confidence thresholds by 10-20%",
            "priority": "medium"
        })

    if AuditLabel.MISSED_RED_FLAG in evaluation_result.audit_labels:
        learning_actions.append({
            "action": "enhance_red_flag_sensitivity",
            "specifics": "Increase red flag detection for life-threatening conditions",
            "priority": "critical"
        })

    return {
        "case_id": evaluation_result.case_id,
        "learning_actions": learning_actions,
        "auto_apply": len([a for a in learning_actions if a["priority"] == "high"]) <= 2,
        "timestamp": datetime.now().isoformat()
    }


if __name__ == "__main__":
    # Example usage
    evaluator = AuditableEvaluator()

    # Test case
    test_case = {
        "text": "45 year old male with crushing substernal chest pain radiating to left arm, diaphoresis, and nausea. History of diabetes and smoking.",
        "expected_diagnosis": "Acute Coronary Syndrome / MI"
    }

    result = evaluator.evaluate_case(test_case["text"], test_case["expected_diagnosis"])
    print(f"Evaluation result: {result.correct}")
    print(f"Confidence assessment: {result.confidence_assessment}")
    print(f"Learning notes: {result.learning_notes}")

    # Auto-learning hook
    learning_feedback = auto_learning_hook(result)
    print(f"Learning actions: {learning_feedback['learning_actions']}")