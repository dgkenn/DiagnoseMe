#!/usr/bin/env python3
"""
E2E Reporters - JSON, Markdown, and JUnit output formatters
"""

import json
import xml.etree.ElementTree as ET
from datetime import datetime
from typing import Dict, List, Any, Optional
from pathlib import Path

try:
    from .validators import ValidationResult
except ImportError:
    from validators import ValidationResult

class E2EReporter:
    """Generates E2E diagnostic reports in multiple formats"""

    def __init__(self, base_url: str, version: str = "mvp_v1.0"):
        self.base_url = base_url
        self.version = version
        self.timestamp = datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")

    def generate_acceptance_json(self,
                                api_results: Dict[str, Any],
                                artifact_results: Dict[str, Any],
                                test_results: Dict[str, Any],
                                latency_data: Dict[str, float],
                                config: Dict[str, Any]) -> Dict[str, Any]:
        """Generate the final acceptance JSON"""

        # Determine which endpoints are present
        endpoints_present = []
        if api_results.get("health_ok"):
            endpoints_present.append("health")
        if api_results.get("state_reset_ok"):
            endpoints_present.append("case/reset")
        if api_results.get("ddx_ok"):
            endpoints_present.append("ddx")
        if api_results.get("clarify_ok"):
            endpoints_present.append("clarify")
        if api_results.get("rerank_ok"):
            endpoints_present.append("rerank")

        # Extract gates snapshot from artifacts
        gates_snapshot = {}

        if artifact_results.get("coverage", {}).get("passed"):
            coverage_details = artifact_results["coverage"].get("details", {})
            if "coverage_by_dx" in coverage_details:
                gates_snapshot["coverage"] = coverage_details["coverage_by_dx"]

        if artifact_results.get("calibration", {}).get("passed"):
            cal_details = artifact_results["calibration"].get("details", {})
            gates_snapshot["calibration"] = {
                "ece": cal_details.get("ece", 0),
                "brier": cal_details.get("brier", 0)
            }

        if artifact_results.get("conformal", {}).get("passed"):
            conf_details = artifact_results["conformal"].get("details", {})
            gates_snapshot["conformal"] = {
                "coverage_actual": conf_details.get("coverage", 0),
                "avg_set_size": conf_details.get("set_size", 0)
            }

        # Collect artifacts seen
        artifacts_seen = []
        artifact_paths = [
            "lr_cache.json",
            "coverage_report.json",
            "calibration_summary.json",
            "final_evaluation.json",
            "pdt_seed.json",
            "dependency_graph.yml",
            "evidence_conflicts.json"
        ]

        for artifact in artifact_paths:
            if Path(artifact).exists() or Path(f"artifacts/{artifact}").exists():
                artifacts_seen.append(artifact)

        # Generate notes
        notes = []
        if not api_results.get("state_reset_ok"):
            notes.append({"warn": "/case/reset endpoint not available; using mock for tests"})

        if artifact_results.get("conflicts", {}).get("details", {}).get("total_conflicts", 0) > 0:
            conflict_count = artifact_results["conflicts"]["details"]["total_conflicts"]
            notes.append({"info": f"Found {conflict_count} evidence conflicts (non-severe)"})

        # Check if conformal set sizes are reasonable
        if gates_snapshot.get("conformal", {}).get("avg_set_size", 0) > 0:
            set_size = gates_snapshot["conformal"]["avg_set_size"]
            notes.append({"info": f"conformal set sizes: mean {set_size:.1f} across live calls"})

        acceptance_json = {
            "datetime_utc": self.timestamp,
            "base": self.base_url,
            "version": self.version,
            "scope": {
                "adults_only": config.get("adults_only", True),
                "complaint": config.get("complaint", "chest_pain"),
                "public_mode": config.get("public_mode", True)
            },
            "latency_ms": latency_data,
            "artifact_checks": {
                "lr_cache_ok": artifact_results.get("lr_cache", {}).get("passed", False),
                "coverage_ok": artifact_results.get("coverage", {}).get("passed", False),
                "calibration_ok": artifact_results.get("calibration", {}).get("passed", False),
                "conformal_ok": artifact_results.get("conformal", {}).get("passed", False),
                "pdt_ok": artifact_results.get("pdt_deps", {}).get("passed", False),
                "dependency_graph_ok": artifact_results.get("pdt_deps", {}).get("passed", False),
                "conflicts_ok": artifact_results.get("conflicts", {}).get("passed", False)
            },
            "api_checks": api_results,
            "notes": notes,
            "artifacts_seen": artifacts_seen,
            "gates_snapshot": gates_snapshot
        }

        return acceptance_json

    def generate_remediation_json(self, failures: List[Dict[str, str]]) -> Dict[str, Any]:
        """Generate remediation JSON when critical failures occur"""

        return {
            "datetime_utc": self.timestamp,
            "base": self.base_url,
            "remediation": failures
        }

    def generate_markdown_report(self,
                                acceptance_json: Dict[str, Any],
                                detailed_results: Dict[str, Any]) -> str:
        """Generate Markdown report"""

        md_lines = []

        # Header
        md_lines.extend([
            "# DiagnoseME E2E Diagnostic Report",
            "",
            f"**Generated**: {acceptance_json['datetime_utc']}",
            f"**Base URL**: {acceptance_json['base']}",
            f"**Version**: {acceptance_json['version']}",
            "",
            "## Executive Summary",
            ""
        ])

        # Overall status
        artifact_checks = acceptance_json["artifact_checks"]
        api_checks = acceptance_json["api_checks"]

        total_artifact_checks = len(artifact_checks)
        passed_artifact_checks = sum(1 for v in artifact_checks.values() if v)

        total_api_checks = len(api_checks)
        passed_api_checks = sum(1 for v in api_checks.values() if v)

        md_lines.extend([
            f"- **Artifact Checks**: {passed_artifact_checks}/{total_artifact_checks} passed",
            f"- **API Checks**: {passed_api_checks}/{total_api_checks} passed",
            f"- **Latency**: P95 = {acceptance_json['latency_ms'].get('p95', 0):.0f}ms",
            ""
        ])

        # Latency details
        md_lines.extend([
            "## Performance",
            "",
            "| Metric | Value |",
            "|--------|-------|",
        ])

        latency = acceptance_json["latency_ms"]
        for metric, value in latency.items():
            if isinstance(value, (int, float)):
                md_lines.append(f"| {metric.upper()} | {value:.0f}ms |")

        md_lines.append("")

        # Artifact checks
        md_lines.extend([
            "## Artifact Validation",
            "",
            "| Check | Status | Details |",
            "|-------|--------|---------|",
        ])

        for check, passed in artifact_checks.items():
            status = "✅ PASS" if passed else "❌ FAIL"
            details = detailed_results.get("artifacts", {}).get(check, {}).get("message", "")
            md_lines.append(f"| {check} | {status} | {details} |")

        md_lines.append("")

        # API checks
        md_lines.extend([
            "## API Validation",
            "",
            "| Check | Status | Details |",
            "|-------|--------|---------|",
        ])

        for check, passed in api_checks.items():
            status = "✅ PASS" if passed else "❌ FAIL"
            details = detailed_results.get("api", {}).get(check, {}).get("message", "")
            md_lines.append(f"| {check} | {status} | {details} |")

        md_lines.append("")

        # Gates snapshot
        if acceptance_json.get("gates_snapshot"):
            md_lines.extend([
                "## Quality Gates",
                ""
            ])

            gates = acceptance_json["gates_snapshot"]

            if "calibration" in gates:
                cal = gates["calibration"]
                md_lines.extend([
                    f"**Calibration**: ECE = {cal.get('ece', 0):.3f}, Brier = {cal.get('brier', 0):.3f}",
                    ""
                ])

            if "conformal" in gates:
                conf = gates["conformal"]
                md_lines.extend([
                    f"**Conformal**: Coverage = {conf.get('coverage_actual', 0):.3f}, Avg Set Size = {conf.get('avg_set_size', 0):.1f}",
                    ""
                ])

            if "coverage" in gates:
                cov = gates["coverage"]
                md_lines.extend([
                    "**Evidence Coverage**:",
                    ""
                ])
                for dx, coverage in cov.items():
                    md_lines.append(f"- {dx}: {coverage:.2f}")
                md_lines.append("")

        # Notes
        if acceptance_json.get("notes"):
            md_lines.extend([
                "## Notes",
                ""
            ])

            for note in acceptance_json["notes"]:
                if "warn" in note:
                    md_lines.append(f"⚠️ **Warning**: {note['warn']}")
                elif "info" in note:
                    md_lines.append(f"ℹ️ **Info**: {note['info']}")

            md_lines.append("")

        return "\n".join(md_lines)

    def generate_junit_xml(self,
                          acceptance_json: Dict[str, Any],
                          detailed_results: Dict[str, Any]) -> str:
        """Generate JUnit XML report"""

        # Create root testsuite element
        testsuite = ET.Element("testsuite")
        testsuite.set("name", "DiagnoseME_E2E_Diagnostic")
        testsuite.set("timestamp", self.timestamp)

        total_tests = 0
        failures = 0
        errors = 0

        # Add artifact check test cases
        for check_name, passed in acceptance_json["artifact_checks"].items():
            total_tests += 1
            testcase = ET.SubElement(testsuite, "testcase")
            testcase.set("classname", "ArtifactChecks")
            testcase.set("name", check_name)
            testcase.set("time", "0.1")  # Mock timing

            if not passed:
                failures += 1
                failure = ET.SubElement(testcase, "failure")
                failure.set("message", f"Artifact check {check_name} failed")

                details = detailed_results.get("artifacts", {}).get(check_name, {})
                failure.text = details.get("message", f"{check_name} validation failed")

        # Add API check test cases
        for check_name, passed in acceptance_json["api_checks"].items():
            total_tests += 1
            testcase = ET.SubElement(testsuite, "testcase")
            testcase.set("classname", "APIChecks")
            testcase.set("name", check_name)
            testcase.set("time", "0.1")  # Mock timing

            if not passed:
                failures += 1
                failure = ET.SubElement(testcase, "failure")
                failure.set("message", f"API check {check_name} failed")

                details = detailed_results.get("api", {}).get(check_name, {})
                failure.text = details.get("message", f"{check_name} validation failed")

        # Set testsuite attributes
        testsuite.set("tests", str(total_tests))
        testsuite.set("failures", str(failures))
        testsuite.set("errors", str(errors))

        # Convert to string
        return ET.tostring(testsuite, encoding="unicode")

    def save_reports(self,
                    acceptance_json: Dict[str, Any],
                    detailed_results: Dict[str, Any],
                    markdown_path: Optional[str] = None,
                    junit_path: Optional[str] = None) -> Dict[str, str]:
        """Save reports to files and return paths"""

        saved_files = {}

        # Always save JSON
        json_path = "e2e_acceptance.json"
        with open(json_path, 'w') as f:
            json.dump(acceptance_json, f, indent=2)
        saved_files["json"] = json_path

        # Save Markdown if requested
        if markdown_path:
            md_content = self.generate_markdown_report(acceptance_json, detailed_results)
            with open(markdown_path, 'w', encoding='utf-8') as f:
                f.write(md_content)
            saved_files["markdown"] = markdown_path

        # Save JUnit if requested
        if junit_path:
            junit_content = self.generate_junit_xml(acceptance_json, detailed_results)
            with open(junit_path, 'w', encoding='utf-8') as f:
                f.write(junit_content)
            saved_files["junit"] = junit_path

        return saved_files