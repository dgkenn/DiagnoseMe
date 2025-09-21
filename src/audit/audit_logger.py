"""
Privacy-safe audit logging with PHI redaction and structured audit trails
"""

import hashlib
import json
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.data_models import AuditLog, LearningEvent, SystemPerformanceMetrics


class PHIRedactor:
    """Redact personally identifiable health information from audit logs"""

    # Patterns for detecting potential PHI
    PHI_PATTERNS = {
        'age_specific': r'\b(?:age|aged?)\s*:?\s*(\d{1,3})\b',
        'date_birth': r'\b(?:dob|born|birth)\s*:?\s*[\d/\-\.]+\b',
        'name_like': r'\b[A-Z][a-z]+\s+[A-Z][a-z]+\b',  # Potential names
        'mrn': r'\b(?:mrn|medical record)\s*:?\s*[\d\-]+\b',
        'ssn': r'\b\d{3}[-.]?\d{2}[-.]?\d{4}\b',
        'phone': r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b',
        'email': r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
        'specific_dates': r'\b\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4}\b'
    }

    @classmethod
    def redact_text(cls, text: str) -> str:
        """Redact PHI from text while preserving clinical relevance"""
        if not text:
            return text

        redacted = text

        # Replace specific patterns
        for pattern_name, pattern in cls.PHI_PATTERNS.items():
            if pattern_name == 'age_specific':
                # Keep age ranges but redact specific ages
                redacted = re.sub(pattern, lambda m: f"age {cls._age_bucket(int(m.group(1)))}", redacted)
            else:
                # Generic redaction
                redacted = re.sub(pattern, f"[REDACTED_{pattern_name.upper()}]", redacted, flags=re.IGNORECASE)

        return redacted

    @staticmethod
    def _age_bucket(age: int) -> str:
        """Convert specific age to age range for privacy"""
        if age < 18:
            return "<18"
        elif age < 30:
            return "18-29"
        elif age < 50:
            return "30-49"
        elif age < 65:
            return "50-64"
        elif age < 80:
            return "65-79"
        else:
            return "80+"

    @classmethod
    def anonymize_dict(cls, data: Dict[str, Any]) -> Dict[str, Any]:
        """Recursively anonymize dictionary data"""
        anonymized = {}

        for key, value in data.items():
            if isinstance(value, str):
                anonymized[key] = cls.redact_text(value)
            elif isinstance(value, dict):
                anonymized[key] = cls.anonymize_dict(value)
            elif isinstance(value, list):
                anonymized[key] = [
                    cls.anonymize_dict(item) if isinstance(item, dict)
                    else cls.redact_text(item) if isinstance(item, str)
                    else item
                    for item in value
                ]
            else:
                anonymized[key] = value

        return anonymized


class AuditLogger:
    """Privacy-safe audit logging system"""

    def __init__(self, log_dir: Optional[Path] = None):
        self.log_dir = log_dir or Path("logs/audit")
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.redactor = PHIRedactor()

        # Create separate log files for different types
        self.inference_log = self.log_dir / "inference_audit.jsonl"
        self.learning_log = self.log_dir / "learning_events.jsonl"
        self.performance_log = self.log_dir / "performance_metrics.jsonl"
        self.system_log = self.log_dir / "system_events.jsonl"

    def create_session_id(self) -> str:
        """Generate unique session ID"""
        return str(uuid.uuid4())

    def hash_input(self, input_text: str) -> str:
        """Create anonymized hash of input for correlation without storing PHI"""
        # Use consistent hash for same input (useful for debugging recurring issues)
        return hashlib.sha256(input_text.encode()).hexdigest()[:16]

    def log_inference(self, session_id: str, component: str, action: str,
                     context: Dict[str, Any], outcome: str,
                     performance_impact: Optional[float] = None,
                     safety_flag: bool = False) -> None:
        """Log inference event with privacy protection"""

        anonymized_context = self.redactor.anonymize_dict(context)

        log_entry = AuditLog(
            log_id=str(uuid.uuid4()),
            event_type="inference",
            session_id=session_id,
            component=component,
            action=action,
            outcome=outcome,
            performance_impact=performance_impact,
            safety_flag=safety_flag,
            anonymized_context=anonymized_context
        )

        self._write_log(self.inference_log, log_entry.model_dump())

    def log_learning_event(self, event: LearningEvent) -> None:
        """Log learning event for recursive improvement"""

        # Anonymize case features
        anonymized_event = event.model_copy()
        anonymized_event.case_features = self.redactor.anonymize_dict(event.case_features)

        self._write_log(self.learning_log, anonymized_event.model_dump())

    def log_performance_metrics(self, metrics: SystemPerformanceMetrics) -> None:
        """Log system performance metrics"""
        self._write_log(self.performance_log, metrics.model_dump())

    def log_system_event(self, event_type: str, component: str, action: str,
                        outcome: str, context: Optional[Dict[str, Any]] = None) -> None:
        """Log system-level events (auto-tune applications, etc.)"""

        anonymized_context = {}
        if context:
            anonymized_context = self.redactor.anonymize_dict(context)

        log_entry = AuditLog(
            log_id=str(uuid.uuid4()),
            event_type=event_type,
            session_id="system",
            component=component,
            action=action,
            outcome=outcome,
            anonymized_context=anonymized_context
        )

        self._write_log(self.system_log, log_entry.model_dump())

    def _write_log(self, log_file: Path, log_data: Dict[str, Any]) -> None:
        """Write log entry to file in JSON Lines format"""
        with open(log_file, 'a', encoding='utf-8') as f:
            f.write(json.dumps(log_data, default=str) + '\n')

    def get_recent_logs(self, log_type: str = "inference",
                       hours: int = 24, limit: int = 100) -> List[Dict[str, Any]]:
        """Retrieve recent logs for analysis"""

        log_file_map = {
            "inference": self.inference_log,
            "learning": self.learning_log,
            "performance": self.performance_log,
            "system": self.system_log
        }

        log_file = log_file_map.get(log_type)
        if not log_file or not log_file.exists():
            return []

        cutoff_time = datetime.utcnow().timestamp() - (hours * 3600)
        recent_logs = []

        try:
            with open(log_file, 'r', encoding='utf-8') as f:
                for line in f:
                    if not line.strip():
                        continue

                    try:
                        log_entry = json.loads(line)
                        log_time = datetime.fromisoformat(log_entry.get('timestamp', '1970-01-01')).timestamp()

                        if log_time >= cutoff_time:
                            recent_logs.append(log_entry)

                        if len(recent_logs) >= limit:
                            break

                    except (json.JSONDecodeError, ValueError):
                        continue

        except FileNotFoundError:
            pass

        return recent_logs[-limit:]  # Return most recent entries

    def analyze_patterns(self, hours: int = 24) -> Dict[str, Any]:
        """Analyze recent audit logs for patterns and issues"""

        inference_logs = self.get_recent_logs("inference", hours)
        learning_logs = self.get_recent_logs("learning", hours)

        analysis = {
            "total_inferences": len(inference_logs),
            "safety_flags": sum(1 for log in inference_logs if log.get('safety_flag', False)),
            "learning_events": len(learning_logs),
            "common_failures": {},
            "performance_issues": [],
            "bias_detections": []
        }

        # Analyze failure patterns
        for log in learning_logs:
            failure_mode = log.get('failure_mode', 'unknown')
            analysis["common_failures"][failure_mode] = analysis["common_failures"].get(failure_mode, 0) + 1

        # Analyze performance issues
        for log in inference_logs:
            if log.get('performance_impact', 0) > 1.0:  # Slow responses
                analysis["performance_issues"].append({
                    "component": log.get('component'),
                    "impact": log.get('performance_impact'),
                    "timestamp": log.get('timestamp')
                })

        return analysis