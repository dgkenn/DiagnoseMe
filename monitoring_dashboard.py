#!/usr/bin/env python3
"""
Real-time Monitoring Dashboard for DiagnoseME System
Tracks accuracy, latency, error rates, and system health
"""

import time
import json
import asyncio
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, asdict
from pathlib import Path
import requests
from collections import defaultdict, deque

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class HealthMetrics:
    """System health metrics"""
    timestamp: datetime
    api_status: bool
    response_time_ms: float
    memory_usage_mb: Optional[float] = None
    cpu_usage_pct: Optional[float] = None


@dataclass
class AccuracyMetrics:
    """Diagnostic accuracy metrics"""
    timestamp: datetime
    case_id: str
    expected_diagnosis: str
    predicted_top1: str
    predicted_prob: float
    top1_correct: bool
    top3_correct: bool
    latency_ms: float


@dataclass
class SystemAlert:
    """System alert/warning"""
    timestamp: datetime
    level: str  # INFO, WARNING, ERROR, CRITICAL
    component: str
    message: str
    details: Dict[str, Any]


class MonitoringDashboard:
    """Real-time monitoring dashboard"""

    def __init__(self, api_url: str = "http://127.0.0.1:8010"):
        self.api_url = api_url
        self.health_history: deque = deque(maxlen=1000)  # Last 1000 health checks
        self.accuracy_history: deque = deque(maxlen=500)  # Last 500 evaluations
        self.alerts: deque = deque(maxlen=100)  # Last 100 alerts

        # Performance tracking windows
        self.minute_window = deque(maxlen=60)   # 1 minute
        self.hour_window = deque(maxlen=3600)   # 1 hour

        # Thresholds for alerts
        self.thresholds = {
            'latency_ms': 500,          # Alert if latency > 500ms
            'error_rate': 0.05,         # Alert if error rate > 5%
            'top1_accuracy': 0.20,      # Alert if accuracy < 20%
            'top3_accuracy': 0.50,      # Alert if Top-3 < 50%
            'response_time_ms': 2000    # Alert if API response > 2s
        }

        # Counters for current session
        self.session_stats = {
            'total_requests': 0,
            'successful_requests': 0,
            'failed_requests': 0,
            'start_time': datetime.now()
        }

    def check_api_health(self) -> HealthMetrics:
        """Check API health and response time"""
        start_time = time.time()

        try:
            response = requests.get(f"{self.api_url}/health", timeout=5)
            response_time = (time.time() - start_time) * 1000

            health = HealthMetrics(
                timestamp=datetime.now(),
                api_status=response.status_code == 200,
                response_time_ms=response_time
            )

            # Check for slow response alert
            if response_time > self.thresholds['response_time_ms']:
                self.add_alert("WARNING", "api",
                             f"Slow API response: {response_time:.1f}ms",
                             {"response_time_ms": response_time})

            return health

        except Exception as e:
            health = HealthMetrics(
                timestamp=datetime.now(),
                api_status=False,
                response_time_ms=0.0
            )

            self.add_alert("ERROR", "api", f"API health check failed: {str(e)}", {"error": str(e)})
            return health

    def evaluate_case(self, case_text: str, expected_diagnosis: str, case_id: str = None) -> AccuracyMetrics:
        """Evaluate a single case and track metrics"""
        start_time = time.time()
        case_id = case_id or f"LIVE_{int(time.time())}"

        try:
            response = requests.post(
                f"{self.api_url}/ddx",
                json={"presentation": case_text},
                timeout=30
            )

            latency = (time.time() - start_time) * 1000
            self.session_stats['total_requests'] += 1

            if response.status_code == 200:
                self.session_stats['successful_requests'] += 1
                result = response.json()
                ddx = result.get('final_output', {}).get('ddx', [])

                if ddx:
                    predicted_top1 = ddx[0]['diagnosis']
                    predicted_prob = ddx[0]['prob']

                    # Map expected diagnosis for comparison
                    diagnosis_mapping = {
                        'Acute Coronary Syndrome / MI': 'acs_mi',
                        'Aortic Dissection': 'aortic_dissection',
                        'Pulmonary Embolism': 'pe',
                        'Pneumothorax': 'pneumothorax',
                        'Pericarditis/Myopericarditis': 'pericarditis',
                        'Costochondritis/MSK chest wall pain': 'costochondritis',
                        'GERD/Esophagitis': 'gerd',
                        'Anxiety/Panic': 'anxiety',
                        'Pneumonia': 'pneumonia'
                    }

                    expected_code = diagnosis_mapping.get(expected_diagnosis,
                                                        expected_diagnosis.lower().replace(' ', '_'))

                    # Check accuracy
                    top1_correct = predicted_top1 == expected_code
                    top3_correct = any(d['diagnosis'] == expected_code for d in ddx[:3])

                    metrics = AccuracyMetrics(
                        timestamp=datetime.now(),
                        case_id=case_id,
                        expected_diagnosis=expected_diagnosis,
                        predicted_top1=predicted_top1,
                        predicted_prob=predicted_prob,
                        top1_correct=top1_correct,
                        top3_correct=top3_correct,
                        latency_ms=latency
                    )

                    # Check for performance alerts
                    if latency > self.thresholds['latency_ms']:
                        self.add_alert("WARNING", "performance",
                                     f"High latency: {latency:.1f}ms",
                                     {"case_id": case_id, "latency_ms": latency})

                    return metrics
                else:
                    raise Exception("No DDX returned")

            else:
                self.session_stats['failed_requests'] += 1
                raise Exception(f"API error: {response.status_code} - {response.text}")

        except Exception as e:
            self.session_stats['failed_requests'] += 1
            latency = (time.time() - start_time) * 1000

            self.add_alert("ERROR", "evaluation", f"Case evaluation failed: {str(e)}",
                         {"case_id": case_id, "error": str(e)})

            return AccuracyMetrics(
                timestamp=datetime.now(),
                case_id=case_id,
                expected_diagnosis=expected_diagnosis,
                predicted_top1="ERROR",
                predicted_prob=0.0,
                top1_correct=False,
                top3_correct=False,
                latency_ms=latency
            )

    def add_alert(self, level: str, component: str, message: str, details: Dict[str, Any]):
        """Add system alert"""
        alert = SystemAlert(
            timestamp=datetime.now(),
            level=level,
            component=component,
            message=message,
            details=details
        )
        self.alerts.append(alert)

        # Log alert
        log_func = getattr(logger, level.lower(), logger.info)
        log_func(f"[{component}] {message} - {details}")

    def get_current_metrics(self) -> Dict[str, Any]:
        """Get current system metrics summary"""
        now = datetime.now()

        # Recent health data (last 5 minutes)
        recent_health = [h for h in self.health_history
                        if (now - h.timestamp).total_seconds() < 300]

        # Recent accuracy data (last hour)
        recent_accuracy = [a for a in self.accuracy_history
                          if (now - a.timestamp).total_seconds() < 3600]

        # Calculate metrics
        if recent_health:
            avg_response_time = sum(h.response_time_ms for h in recent_health) / len(recent_health)
            api_uptime = sum(1 for h in recent_health if h.api_status) / len(recent_health)
        else:
            avg_response_time = 0.0
            api_uptime = 0.0

        if recent_accuracy:
            top1_accuracy = sum(1 for a in recent_accuracy if a.top1_correct) / len(recent_accuracy)
            top3_accuracy = sum(1 for a in recent_accuracy if a.top3_correct) / len(recent_accuracy)
            avg_latency = sum(a.latency_ms for a in recent_accuracy) / len(recent_accuracy)
            latencies = sorted([a.latency_ms for a in recent_accuracy])
            p50_latency = latencies[len(latencies)//2] if latencies else 0
            p95_latency = latencies[int(0.95 * len(latencies))] if latencies else 0
        else:
            top1_accuracy = 0.0
            top3_accuracy = 0.0
            avg_latency = 0.0
            p50_latency = 0.0
            p95_latency = 0.0

        # Error rate
        total_requests = self.session_stats['total_requests']
        error_rate = (self.session_stats['failed_requests'] / total_requests
                     if total_requests > 0 else 0.0)

        # Recent alerts
        recent_alerts = [a for a in self.alerts
                        if (now - a.timestamp).total_seconds() < 3600]

        return {
            "timestamp": now.isoformat(),
            "api_health": {
                "uptime_pct": api_uptime * 100,
                "avg_response_time_ms": avg_response_time,
                "status": "healthy" if api_uptime > 0.95 else "degraded" if api_uptime > 0.5 else "down"
            },
            "accuracy_metrics": {
                "top1_accuracy": top1_accuracy,
                "top3_accuracy": top3_accuracy,
                "cases_evaluated": len(recent_accuracy),
                "avg_latency_ms": avg_latency,
                "p50_latency_ms": p50_latency,
                "p95_latency_ms": p95_latency
            },
            "error_metrics": {
                "error_rate": error_rate,
                "total_requests": total_requests,
                "failed_requests": self.session_stats['failed_requests'],
                "success_rate": 1.0 - error_rate
            },
            "alerts": {
                "recent_count": len(recent_alerts),
                "critical_count": len([a for a in recent_alerts if a.level == "CRITICAL"]),
                "warning_count": len([a for a in recent_alerts if a.level == "WARNING"]),
                "latest_alerts": [asdict(a) for a in list(self.alerts)[-5:]]  # Last 5 alerts
            },
            "session_stats": {
                **self.session_stats,
                "uptime_minutes": (now - self.session_stats['start_time']).total_seconds() / 60
            }
        }

    def run_continuous_monitoring(self, health_check_interval: int = 60):
        """Run continuous monitoring loop"""
        logger.info("Starting continuous monitoring...")

        try:
            while True:
                # Health check
                health = self.check_api_health()
                self.health_history.append(health)

                # Log current status
                metrics = self.get_current_metrics()
                logger.info(f"System Status: {metrics['api_health']['status']} | "
                          f"Accuracy: {metrics['accuracy_metrics']['top1_accuracy']:.1%} | "
                          f"Latency: {metrics['accuracy_metrics']['p50_latency_ms']:.1f}ms | "
                          f"Errors: {metrics['error_metrics']['error_rate']:.1%}")

                # Save metrics to file
                with open('monitoring_metrics.json', 'w') as f:
                    json.dump(metrics, f, indent=2, default=str)

                time.sleep(health_check_interval)

        except KeyboardInterrupt:
            logger.info("Monitoring stopped by user")
        except Exception as e:
            logger.error(f"Monitoring error: {e}")
            self.add_alert("CRITICAL", "monitoring", f"Monitoring system failed: {str(e)}", {"error": str(e)})

    def run_test_evaluation(self, test_file: str = "100_test_cases.json", max_cases: int = 10):
        """Run evaluation on test cases"""
        logger.info(f"Running test evaluation on {max_cases} cases...")

        try:
            with open(test_file, 'r') as f:
                test_cases = json.load(f)

            for i, case in enumerate(test_cases[:max_cases]):
                logger.info(f"Evaluating case {i+1}/{max_cases}: {case.get('case_id', f'TC{i:03d}')}")

                metrics = self.evaluate_case(
                    case['text'],
                    case['expected_diagnosis'],
                    case.get('case_id', f'TC{i:03d}')
                )

                self.accuracy_history.append(metrics)

                # Small delay to avoid overwhelming the API
                time.sleep(0.1)

            # Final metrics
            final_metrics = self.get_current_metrics()
            logger.info(f"Evaluation complete. Top-1: {final_metrics['accuracy_metrics']['top1_accuracy']:.1%}, "
                       f"Top-3: {final_metrics['accuracy_metrics']['top3_accuracy']:.1%}")

            return final_metrics

        except Exception as e:
            logger.error(f"Test evaluation failed: {e}")
            self.add_alert("ERROR", "evaluation", f"Test evaluation failed: {str(e)}", {"error": str(e)})
            return None


def main():
    """Main monitoring function"""
    dashboard = MonitoringDashboard()

    # Run initial test evaluation
    print("Running initial test evaluation...")
    dashboard.run_test_evaluation(max_cases=15)

    # Display current metrics
    metrics = dashboard.get_current_metrics()
    print("\n=== CURRENT SYSTEM METRICS ===")
    print(f"API Status: {metrics['api_health']['status']}")
    print(f"Top-1 Accuracy: {metrics['accuracy_metrics']['top1_accuracy']:.1%}")
    print(f"Top-3 Accuracy: {metrics['accuracy_metrics']['top3_accuracy']:.1%}")
    print(f"P50 Latency: {metrics['accuracy_metrics']['p50_latency_ms']:.1f}ms")
    print(f"P95 Latency: {metrics['accuracy_metrics']['p95_latency_ms']:.1f}ms")
    print(f"Error Rate: {metrics['error_metrics']['error_rate']:.1%}")
    print(f"Recent Alerts: {metrics['alerts']['recent_count']}")

    # Save dashboard state
    with open('dashboard_state.json', 'w') as f:
        json.dump({
            'metrics': metrics,
            'health_history_count': len(dashboard.health_history),
            'accuracy_history_count': len(dashboard.accuracy_history),
            'alerts_count': len(dashboard.alerts)
        }, f, indent=2, default=str)

    print(f"\nMonitoring dashboard initialized. Metrics saved to monitoring_metrics.json")
    print("To run continuous monitoring, call: dashboard.run_continuous_monitoring()")


if __name__ == "__main__":
    main()