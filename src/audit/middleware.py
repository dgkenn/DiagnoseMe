"""
Audit middleware for FastAPI integration with comprehensive monitoring
"""

import time
import uuid
from typing import Any, Dict, List, Optional

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware

from src.data_models import (
    FeatureScore, LearningEvent, ParsedInput, ReasoningAudit,
    SystemPerformanceMetrics, ConfidenceCalibration
)
from .audit_logger import AuditLogger
from .bias_detector import BiasDetector
from .auto_tuner import AutoTuner


class AuditMiddleware(BaseHTTPMiddleware):
    """
    Comprehensive audit middleware that:
    1. Logs all inferences with privacy protection
    2. Detects biases in real-time
    3. Captures learning events
    4. Applies auto-tuning rules
    5. Monitors system performance
    """

    def __init__(self, app, enable_auto_tune: bool = True):
        super().__init__(app)
        self.logger = AuditLogger()
        self.bias_detector = BiasDetector()
        self.auto_tuner = AutoTuner() if enable_auto_tune else None
        self.enable_auto_tune = enable_auto_tune

        # Track performance metrics
        self.current_session_metrics = []
        self.model_version = "1.0.0"  # Should be configurable

    async def dispatch(self, request: Request, call_next):
        """Process request with comprehensive audit tracking"""

        # Generate session ID for this request
        session_id = self.logger.create_session_id()
        request.state.session_id = session_id
        request.state.audit_start_time = time.time()

        # Process request
        response = await call_next(request)

        # Audit the response if it's a diagnosis endpoint
        if self._is_diagnostic_endpoint(request):
            await self._audit_diagnostic_response(request, response)

        return response

    def _is_diagnostic_endpoint(self, request: Request) -> bool:
        """Check if this is a diagnostic endpoint that needs auditing"""
        diagnostic_paths = ["/ddx", "/parse", "/explain"]
        return any(path in str(request.url.path) for path in diagnostic_paths)

    async def _audit_diagnostic_response(self, request: Request, response: Response) -> None:
        """Comprehensive audit of diagnostic response"""

        processing_time = (time.time() - request.state.audit_start_time) * 1000  # ms
        session_id = request.state.session_id

        try:
            # Extract request/response data (this would need to be implemented based on actual API structure)
            audit_data = await self._extract_audit_data(request, response)

            if not audit_data:
                return

            # Log the inference
            self.logger.log_inference(
                session_id=session_id,
                component="diagnostic_engine",
                action="generate_ddx",
                context=audit_data["context"],
                outcome=audit_data["outcome"],
                performance_impact=processing_time,
                safety_flag=audit_data.get("safety_flag", False)
            )

            # Detect biases if we have the necessary data
            if "parsed_input" in audit_data and "feature_scores" in audit_data:
                biases = self.bias_detector.detect_biases(
                    parsed_input=audit_data["parsed_input"],
                    feature_scores=audit_data["feature_scores"],
                    top_diagnosis=audit_data.get("top_diagnosis", ""),
                    top_probability=audit_data.get("top_probability", 0.0)
                )

                # Log bias detections
                for bias in biases:
                    learning_event = LearningEvent(
                        event_type="bias_detected",
                        diagnosis_affected=audit_data.get("top_diagnosis", "unknown"),
                        case_features=self._anonymize_case_features(audit_data["parsed_input"]),
                        failure_mode=bias.bias_type,
                        suggested_fix=bias.mitigation_applied or "manual_review_needed",
                        confidence_in_fix=0.7,
                        safety_assessment="needs_review"
                    )
                    self.logger.log_learning_event(learning_event)

            # Apply auto-tuning if enabled and conditions are met
            if self.enable_auto_tune and self.auto_tuner:
                await self._check_auto_tuning(session_id, audit_data)

            # Update performance tracking
            self._update_performance_metrics(audit_data, processing_time)

        except Exception as e:
            # Log audit errors without breaking the main request
            self.logger.log_system_event(
                event_type="audit_error",
                component="audit_middleware",
                action="process_diagnostic_response",
                outcome=f"error: {str(e)}"
            )

    async def _extract_audit_data(self, request: Request, response: Response) -> Optional[Dict[str, Any]]:
        """Extract audit data from request/response (implementation depends on API structure)"""

        # This is a placeholder - actual implementation would depend on how
        # the FastAPI endpoints store and return diagnostic data

        # For now, return a minimal structure
        return {
            "context": {
                "endpoint": str(request.url.path),
                "method": request.method,
                "status_code": response.status_code
            },
            "outcome": "success" if response.status_code == 200 else "error",
            "safety_flag": False
        }

    def _anonymize_case_features(self, parsed_input: ParsedInput) -> Dict[str, Any]:
        """Create anonymized case features for learning events"""

        # Extract features without PHI
        return {
            "age_group": self._get_age_group(parsed_input.demographics.age),
            "sex": parsed_input.demographics.sex,
            "pain_features": {
                "onset": parsed_input.pain.onset,
                "character": parsed_input.pain.character,
                "radiation": parsed_input.pain.radiation,
                "exertional": parsed_input.pain.exertional
            },
            "risk_factors": [
                rf for rf, present in parsed_input.risk_factors.model_dump().items()
                if present
            ],
            "vital_signs_abnormal": self._categorize_vitals(parsed_input.vitals),
            "lab_results": self._categorize_labs(parsed_input.tests.labs),
            "recognized_features_count": len(parsed_input.recognized_features),
            "negated_features_count": len(parsed_input.negated_features)
        }

    def _get_age_group(self, age: Optional[int]) -> str:
        """Convert age to age group for privacy"""
        if not age:
            return "unknown"
        elif age < 30:
            return "young_adult"
        elif age < 50:
            return "middle_aged"
        elif age < 65:
            return "older_adult"
        else:
            return "elderly"

    def _categorize_vitals(self, vitals) -> List[str]:
        """Categorize vital signs as normal/abnormal without specific values"""
        abnormal = []

        if vitals.heart_rate and (vitals.heart_rate > 100 or vitals.heart_rate < 60):
            abnormal.append("heart_rate_abnormal")
        if vitals.systolic_bp and (vitals.systolic_bp > 140 or vitals.systolic_bp < 90):
            abnormal.append("blood_pressure_abnormal")
        if vitals.spo2 and vitals.spo2 < 95:
            abnormal.append("oxygen_saturation_low")
        if vitals.temperature_c and (vitals.temperature_c > 38.0 or vitals.temperature_c < 36.0):
            abnormal.append("temperature_abnormal")

        return abnormal

    def _categorize_labs(self, labs) -> List[str]:
        """Categorize lab results without specific values"""
        abnormal = []

        if labs.troponin and labs.troponin in ["positive", "elevated", "high"]:
            abnormal.append("troponin_elevated")
        if labs.d_dimer and labs.d_dimer in ["positive", "elevated", "high"]:
            abnormal.append("d_dimer_elevated")
        if labs.bnp and labs.bnp in ["positive", "elevated", "high"]:
            abnormal.append("bnp_elevated")
        if labs.crp:
            abnormal.append("crp_present")

        return abnormal

    async def _check_auto_tuning(self, session_id: str, audit_data: Dict[str, Any]) -> None:
        """Check if auto-tuning rules should be applied"""

        # Get recent learning events
        recent_events = self.logger.get_recent_logs("learning", hours=6)
        learning_events = [
            LearningEvent(**event) for event in recent_events
            if event.get("event_type") in ["precision_failure", "bias_detected", "false_positive"]
        ]

        if len(learning_events) >= 3:  # Minimum threshold for auto-tuning
            # Analyze events and get applicable rules
            applicable_rules = self.auto_tuner.analyze_learning_events(learning_events)

            for rule_id in applicable_rules:
                success, message = self.auto_tuner.apply_rule(rule_id, learning_events)

                self.logger.log_system_event(
                    event_type="auto_tune",
                    component="auto_tuner",
                    action=f"apply_rule_{rule_id}",
                    outcome="success" if success else "failed",
                    context={"message": message, "session_id": session_id}
                )

    def _update_performance_metrics(self, audit_data: Dict[str, Any], processing_time_ms: float) -> None:
        """Update performance metrics tracking"""

        # This would be implemented based on actual system metrics
        # For now, just track basic performance data
        self.current_session_metrics.append({
            "timestamp": time.time(),
            "processing_time_ms": processing_time_ms,
            "endpoint": audit_data["context"].get("endpoint", "unknown"),
            "success": audit_data["outcome"] == "success"
        })

        # Periodically aggregate and log performance metrics
        if len(self.current_session_metrics) >= 20:
            self._aggregate_and_log_metrics()

    def _aggregate_and_log_metrics(self) -> None:
        """Aggregate recent metrics and log performance summary"""

        if not self.current_session_metrics:
            return

        # Calculate aggregated metrics
        processing_times = [m["processing_time_ms"] for m in self.current_session_metrics]
        success_rate = sum(1 for m in self.current_session_metrics if m["success"]) / len(self.current_session_metrics)

        avg_latency = sum(processing_times) / len(processing_times)
        p95_latency = sorted(processing_times)[int(0.95 * len(processing_times))]

        # Create performance metrics (simplified)
        metrics = SystemPerformanceMetrics(
            precision_by_diagnosis={},  # Would be populated from actual evaluation data
            recall_by_diagnosis={},
            average_confidence=0.8,  # Placeholder
            calibration_error=0.1,  # Placeholder
            processing_latency_p95=p95_latency,
            bias_detection_rate=0.05,  # Placeholder
            auto_tune_application_count=0,  # Would track actual applications
            safety_violations=0
        )

        self.logger.log_performance_metrics(metrics)

        # Clear metrics buffer
        self.current_session_metrics.clear()

    def create_enhanced_reasoning_audit(self,
                                      session_id: str,
                                      parsed_input: ParsedInput,
                                      feature_scores: List[FeatureScore],
                                      ranking_explanation: str,
                                      processing_time_ms: float) -> ReasoningAudit:
        """Create comprehensive reasoning audit trail"""

        # Detect biases
        biases = self.bias_detector.detect_biases(
            parsed_input=parsed_input,
            feature_scores=feature_scores,
            top_diagnosis=feature_scores[0].feature_name if feature_scores else "unknown",
            top_probability=feature_scores[0].confidence if feature_scores else 0.0
        )

        # Create confidence calibration
        raw_confidence = max((score.confidence for score in feature_scores), default=0.0)
        confidence_calibration = ConfidenceCalibration(
            raw_confidence=raw_confidence,
            calibrated_confidence=self._calibrate_confidence(raw_confidence),
            calibration_method="sigmoid_platt_scaling",
            uncertainty_sources=["feature_extraction_uncertainty", "model_uncertainty"],
            reliability_score=0.8  # Would be calculated based on historical performance
        )

        # Create comprehensive audit
        audit = ReasoningAudit(
            session_id=session_id,
            input_hash=self.logger.hash_input(str(parsed_input.model_dump())),
            nlp_extraction=self._extract_nlp_summary(parsed_input),
            feature_scores=feature_scores,
            bias_detections=biases,
            confidence_calibration=confidence_calibration,
            ranking_explanation=ranking_explanation,
            alternative_interpretations=self._generate_alternatives(feature_scores),
            system_confidence=confidence_calibration.reliability_score,
            processing_time_ms=processing_time_ms,
            model_version=self.model_version
        )

        return audit

    def _calibrate_confidence(self, raw_confidence: float) -> float:
        """Apply confidence calibration (simplified Platt scaling)"""
        # This would use actual calibration parameters learned from validation data
        # For now, apply a simple transformation
        import math
        sigmoid_input = math.log(raw_confidence / (1 - raw_confidence + 1e-6))
        calibrated = 1 / (1 + math.exp(-(0.8 * sigmoid_input + 0.1)))
        return calibrated

    def _extract_nlp_summary(self, parsed_input: ParsedInput) -> Dict[str, Any]:
        """Extract summary of what NLP extracted"""
        return {
            "demographics_extracted": bool(parsed_input.demographics.age or parsed_input.demographics.sex),
            "pain_features_count": len([f for f in [
                parsed_input.pain.onset, parsed_input.pain.character,
                parsed_input.pain.radiation, parsed_input.pain.exertional
            ] if f]),
            "symptoms_extracted": len([s for s in [
                parsed_input.associated.dyspnea, parsed_input.associated.diaphoresis,
                parsed_input.associated.syncope, parsed_input.associated.palpitations
            ] if s]),
            "risk_factors_count": len([rf for rf in parsed_input.risk_factors.model_dump().values() if rf]),
            "test_results_count": len([t for t in [
                parsed_input.tests.labs.troponin, parsed_input.tests.labs.d_dimer,
                parsed_input.tests.ecg, len(parsed_input.tests.imaging)
            ] if t]),
            "recognized_features": len(parsed_input.recognized_features),
            "negated_features": len(parsed_input.negated_features)
        }

    def _generate_alternatives(self, feature_scores: List[FeatureScore]) -> List[str]:
        """Generate alternative interpretations of the case"""
        alternatives = []

        if len(feature_scores) >= 2:
            # Alternative interpretation based on second-highest scoring features
            alternatives.append(f"Could also consider diagnosis supported by {feature_scores[1].feature_name}")

        # Check for conflicting evidence
        positive_features = [s for s in feature_scores if s.contribution > 0]
        negative_features = [s for s in feature_scores if s.contribution < 0]

        if len(negative_features) > 0:
            alternatives.append("Conflicting evidence suggests alternative diagnoses may be considered")

        if len(positive_features) < 2:
            alternatives.append("Limited supporting evidence - consider broader differential")

        return alternatives