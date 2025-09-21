#!/usr/bin/env python3
"""
Red-flag alert calibration system for CP-2
Ensures life-threatening diagnoses are never missed
"""

import math
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum

from src.data_models import ParsedInput
from src.ddx.knowledge_base import RED_FLAG_DIAGNOSES
from src.scoring.feature_scorer import FeatureBasedScorer, ConfidenceScore


class AlertLevel(Enum):
    """Alert severity levels for red-flag diagnoses"""
    CRITICAL = "CRITICAL"      # P >= 0.15, immediate attention
    HIGH = "HIGH"             # P >= 0.08, urgent evaluation
    MODERATE = "MODERATE"     # P >= 0.03, consider workup
    LOW = "LOW"               # P < 0.03, monitor

    def __lt__(self, other):
        if self.__class__ is other.__class__:
            order = [AlertLevel.LOW, AlertLevel.MODERATE, AlertLevel.HIGH, AlertLevel.CRITICAL]
            return order.index(self) < order.index(other)
        return NotImplemented

    def __le__(self, other):
        if self.__class__ is other.__class__:
            order = [AlertLevel.LOW, AlertLevel.MODERATE, AlertLevel.HIGH, AlertLevel.CRITICAL]
            return order.index(self) <= order.index(other)
        return NotImplemented

    def __gt__(self, other):
        if self.__class__ is other.__class__:
            order = [AlertLevel.LOW, AlertLevel.MODERATE, AlertLevel.HIGH, AlertLevel.CRITICAL]
            return order.index(self) > order.index(other)
        return NotImplemented

    def __ge__(self, other):
        if self.__class__ is other.__class__:
            order = [AlertLevel.LOW, AlertLevel.MODERATE, AlertLevel.HIGH, AlertLevel.CRITICAL]
            return order.index(self) >= order.index(other)
        return NotImplemented


@dataclass
class RedFlagAlert:
    """Red-flag alert with calibrated severity"""
    diagnosis: str
    probability: float
    alert_level: AlertLevel
    clinical_justification: List[str]
    recommended_workup: List[str]
    time_sensitivity: str
    risk_factors: List[str]


class RedFlagCalibrator:
    """
    Calibrates red-flag alerts to ensure no life-threatening condition is missed
    Uses conservative thresholds and clinical reasoning
    """

    def __init__(self):
        self.feature_scorer = FeatureBasedScorer()

        # Conservative thresholds for red-flag diagnoses
        self.alert_thresholds = {
            AlertLevel.CRITICAL: 0.15,   # Any red-flag >= 15% gets critical alert
            AlertLevel.HIGH: 0.08,       # >= 8% gets high alert
            AlertLevel.MODERATE: 0.03,   # >= 3% gets moderate alert
            AlertLevel.LOW: 0.01         # >= 1% gets low alert
        }

        # Time-sensitive workup recommendations
        self.workup_protocols = {
            "Acute Coronary Syndrome / MI": {
                "immediate": ["12-lead ECG", "Troponin I/T", "CK-MB", "Basic metabolic panel"],
                "urgent": ["Chest X-ray", "PT/PTT if anticoagulation planned", "Lipid panel"],
                "time_frame": "Door-to-ECG < 10 minutes, Troponin within 30 minutes"
            },
            "Aortic Dissection": {
                "immediate": ["CT angiography chest/abdomen", "D-dimer", "CBC", "Basic metabolic panel"],
                "urgent": ["Transthoracic echo if unstable", "Type and crossmatch"],
                "time_frame": "CT angiography within 30 minutes if high suspicion"
            },
            "Pulmonary Embolism": {
                "immediate": ["D-dimer", "ABG or pulse oximetry", "Chest X-ray"],
                "urgent": ["CTPA or V/Q scan", "Lower extremity Doppler", "PT/PTT"],
                "time_frame": "Risk stratification within 1 hour, imaging within 4 hours"
            },
            "Tension Pneumothorax": {
                "immediate": ["Chest X-ray (if stable)", "Needle decompression if unstable"],
                "urgent": ["Chest tube placement", "ABG", "Chest CT if diagnosis unclear"],
                "time_frame": "Immediate needle decompression if hemodynamically unstable"
            },
            "Pericardial Tamponade": {
                "immediate": ["Transthoracic echocardiogram", "ECG", "Chest X-ray"],
                "urgent": ["Pericardiocentesis if confirmed", "CBC", "Basic metabolic panel"],
                "time_frame": "Echo within 30 minutes, pericardiocentesis if confirmed"
            },
            "Esophageal Rupture (Boerhaave)": {
                "immediate": ["Chest X-ray", "CT chest with oral contrast", "CBC"],
                "urgent": ["Surgical consultation", "NPO status", "IV antibiotics"],
                "time_frame": "CT with contrast within 2 hours, surgery within 24 hours"
            }
        }

        # Risk factor boosting for red-flag conditions
        self.risk_boosters = {
            "Acute Coronary Syndrome / MI": {
                "cad_history": 0.05,
                "diabetes": 0.03,
                "smoking": 0.03,
                "hypertension": 0.02,
                "hyperlipidemia": 0.02,
                "male_over_45": 0.02,
                "female_over_55": 0.02
            },
            "Aortic Dissection": {
                "hypertension": 0.08,
                "connective_tissue": 0.10,
                "bicuspid_aortic_valve": 0.06,
                "pregnancy": 0.04,
                "cocaine_use": 0.05
            },
            "Pulmonary Embolism": {
                "recent_surgery": 0.08,
                "cancer": 0.06,
                "immobilization": 0.05,
                "oral_contraceptives": 0.03,
                "pregnancy": 0.04,
                "prior_vte": 0.06
            }
        }

    def calibrate_red_flag_alerts(self,
                                ddx_results: List[Dict],
                                parsed: ParsedInput) -> List[RedFlagAlert]:
        """
        Generate calibrated red-flag alerts from DDX results
        Ensures no life-threatening condition is missed
        """
        alerts = []

        for result in ddx_results:
            diagnosis = result.get("dx", "")
            probability = result.get("prob", 0.0)

            if diagnosis in RED_FLAG_DIAGNOSES:
                # Calculate detailed confidence score
                confidence_score = self.feature_scorer.calculate_confidence(
                    diagnosis, parsed, []  # No documents needed for alert calibration
                )

                # Apply risk factor boosting
                boosted_prob = self._apply_risk_boosting(
                    diagnosis, probability, parsed, confidence_score
                )

                # Determine alert level
                alert_level = self._determine_alert_level(boosted_prob)

                # Generate clinical justification
                justification = self._generate_clinical_justification(
                    diagnosis, confidence_score, boosted_prob
                )

                # Get recommended workup
                workup = self._get_recommended_workup(diagnosis, alert_level)

                # Get time sensitivity
                time_sensitivity = self._get_time_sensitivity(diagnosis, alert_level)

                # Extract relevant risk factors
                risk_factors = self._extract_relevant_risk_factors(diagnosis, parsed)

                alert = RedFlagAlert(
                    diagnosis=diagnosis,
                    probability=boosted_prob,
                    alert_level=alert_level,
                    clinical_justification=justification,
                    recommended_workup=workup,
                    time_sensitivity=time_sensitivity,
                    risk_factors=risk_factors
                )

                alerts.append(alert)

        # Sort by probability (highest first)
        alerts.sort(key=lambda x: x.probability, reverse=True)

        return alerts

    def _apply_risk_boosting(self,
                           diagnosis: str,
                           base_prob: float,
                           parsed: ParsedInput,
                           confidence_score: ConfidenceScore) -> float:
        """Apply conservative risk factor boosting for red-flag diagnoses"""

        if diagnosis not in self.risk_boosters:
            return base_prob

        risk_boosts = self.risk_boosters[diagnosis]
        total_boost = 0.0

        # Extract patient risk factors
        patient_risks = set()
        if parsed.risk_factors:
            for attr, value in parsed.risk_factors.model_dump().items():
                if value:
                    patient_risks.add(attr)

        # Add demographic risk factors
        if parsed.demographics:
            if parsed.demographics.age and parsed.demographics.sex:
                if parsed.demographics.sex.lower() == "male" and parsed.demographics.age >= 45:
                    patient_risks.add("male_over_45")
                elif parsed.demographics.sex.lower() == "female" and parsed.demographics.age >= 55:
                    patient_risks.add("female_over_55")

        # Apply risk factor boosts
        for risk, boost in risk_boosts.items():
            if risk in patient_risks:
                total_boost += boost

        # Conservative boosting - cap at 50% increase
        max_boost = base_prob * 0.5
        applied_boost = min(total_boost, max_boost)

        return min(0.95, base_prob + applied_boost)

    def _determine_alert_level(self, probability: float) -> AlertLevel:
        """Determine alert level based on probability thresholds"""

        if probability >= self.alert_thresholds[AlertLevel.CRITICAL]:
            return AlertLevel.CRITICAL
        elif probability >= self.alert_thresholds[AlertLevel.HIGH]:
            return AlertLevel.HIGH
        elif probability >= self.alert_thresholds[AlertLevel.MODERATE]:
            return AlertLevel.MODERATE
        else:
            return AlertLevel.LOW

    def _generate_clinical_justification(self,
                                       diagnosis: str,
                                       confidence_score: ConfidenceScore,
                                       probability: float) -> List[str]:
        """Generate clinical justification for the alert"""

        justification = []

        # Use feature scorer reasoning
        if confidence_score.reasoning:
            justification.extend(confidence_score.reasoning)

        # Add probability-based reasoning
        if probability >= 0.15:
            justification.append(f"High probability ({probability:.1%}) warrants immediate evaluation")
        elif probability >= 0.08:
            justification.append(f"Significant probability ({probability:.1%}) requires urgent workup")
        elif probability >= 0.03:
            justification.append(f"Notable probability ({probability:.1%}) suggests consideration")

        # Add red-flag specific warnings
        red_flag_warnings = {
            "Acute Coronary Syndrome / MI": "Time-sensitive condition - delays increase mortality",
            "Aortic Dissection": "Rapidly fatal if untreated - requires immediate imaging",
            "Pulmonary Embolism": "Can be rapidly fatal - high-risk stratification needed",
            "Tension Pneumothorax": "Immediate life threat - requires urgent decompression",
            "Pericardial Tamponade": "Hemodynamic compromise possible - needs urgent echo",
            "Esophageal Rupture (Boerhaave)": "Mortality increases rapidly with delay - needs surgical evaluation"
        }

        if diagnosis in red_flag_warnings:
            justification.append(red_flag_warnings[diagnosis])

        return justification

    def _get_recommended_workup(self, diagnosis: str, alert_level: AlertLevel) -> List[str]:
        """Get recommended workup based on diagnosis and alert level"""

        if diagnosis not in self.workup_protocols:
            return ["Consider appropriate diagnostic workup for suspected condition"]

        protocol = self.workup_protocols[diagnosis]
        workup = []

        # Always include immediate tests
        workup.extend(protocol.get("immediate", []))

        # Include urgent tests for higher alert levels
        if alert_level in [AlertLevel.CRITICAL, AlertLevel.HIGH]:
            workup.extend(protocol.get("urgent", []))

        return workup

    def _get_time_sensitivity(self, diagnosis: str, alert_level: AlertLevel) -> str:
        """Get time sensitivity guidance"""

        if diagnosis in self.workup_protocols:
            return self.workup_protocols[diagnosis].get("time_frame", "Standard timing")

        # Default time guidance based on alert level
        time_guidance = {
            AlertLevel.CRITICAL: "Immediate evaluation required",
            AlertLevel.HIGH: "Urgent evaluation within 1 hour",
            AlertLevel.MODERATE: "Evaluation within 4 hours",
            AlertLevel.LOW: "Consider during routine workup"
        }

        return time_guidance.get(alert_level, "Standard timing")

    def _extract_relevant_risk_factors(self, diagnosis: str, parsed: ParsedInput) -> List[str]:
        """Extract risk factors relevant to the specific diagnosis"""

        relevant_risks = []

        if not parsed.risk_factors:
            return relevant_risks

        # Get diagnosis-specific risk factors
        if diagnosis in self.risk_boosters:
            diagnosis_risks = set(self.risk_boosters[diagnosis].keys())

            for attr, value in parsed.risk_factors.model_dump().items():
                if value and attr in diagnosis_risks:
                    relevant_risks.append(attr.replace("_", " ").title())

        return relevant_risks

    def generate_alert_summary(self, alerts: List[RedFlagAlert]) -> Dict:
        """Generate summary of red-flag alerts for clinical display"""

        if not alerts:
            return {
                "has_red_flags": False,
                "max_alert_level": None,
                "summary": "No life-threatening conditions identified in differential"
            }

        # Find highest alert level
        max_level = max(alert.alert_level for alert in alerts)

        # Count alerts by level
        level_counts = {}
        for level in AlertLevel:
            level_counts[level.value] = sum(1 for alert in alerts if alert.alert_level == level)

        # Generate summary message
        critical_alerts = [a for a in alerts if a.alert_level == AlertLevel.CRITICAL]
        high_alerts = [a for a in alerts if a.alert_level == AlertLevel.HIGH]

        if critical_alerts:
            summary = f"CRITICAL: {len(critical_alerts)} life-threatening condition(s) require immediate evaluation"
        elif high_alerts:
            summary = f"HIGH: {len(high_alerts)} serious condition(s) require urgent workup"
        else:
            summary = f"Moderate-risk conditions identified - consider appropriate workup"

        return {
            "has_red_flags": True,
            "max_alert_level": max_level.value,
            "alert_counts": level_counts,
            "summary": summary,
            "alerts": [
                {
                    "diagnosis": alert.diagnosis,
                    "probability": alert.probability,
                    "level": alert.alert_level.value,
                    "justification": alert.clinical_justification,
                    "workup": alert.recommended_workup,
                    "timing": alert.time_sensitivity,
                    "risk_factors": alert.risk_factors
                }
                for alert in alerts
            ]
        }


def get_red_flag_calibrator() -> RedFlagCalibrator:
    """Get the red-flag calibrator instance"""
    return RedFlagCalibrator()