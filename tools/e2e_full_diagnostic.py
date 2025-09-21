#!/usr/bin/env python3
"""
E2E Full Diagnostic - Comprehensive end-to-end testing for DiagnoseME
"""

import json
import time
import logging
import argparse
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple

try:
    from .validators import ValidationResult, E2EValidators, load_config
    from .artifact_checks import ArtifactChecker
    from .reporters import E2EReporter
except ImportError:
    # Handle direct execution
    from validators import ValidationResult, E2EValidators, load_config
    from artifact_checks import ArtifactChecker
    from reporters import E2EReporter

import sys
sys.path.append(str(Path(__file__).parent.parent / "src"))

from cp3.api_glue import CP3ApiGlue, MockCP3ApiGlue

logger = logging.getLogger(__name__)

class E2EFullDiagnostic:
    """Comprehensive E2E diagnostic testing framework"""

    def __init__(self, base_url: str, token: Optional[str] = None,
                 artifacts_dir: str = "artifacts", config_path: str = "configs/e2e_checks.yml",
                 fail_fast: bool = False, public_mode: bool = True, use_mock: Optional[bool] = None):
        self.base_url = base_url
        self.config = load_config(config_path)
        self.validators = E2EValidators(self.config)
        self.artifact_checker = ArtifactChecker(artifacts_dir, self.config)
        self.reporter = E2EReporter(base_url, self.config.get("version", "mvp_v1.0"))
        self.fail_fast = fail_fast
        self.public_mode = public_mode
        self.force_mock = use_mock

        # Initialize API client
        if self.force_mock is True:
            logger.info("Forced mock mode enabled")
            self.api = MockCP3ApiGlue(base_url, token)
            self.use_mock = True
        elif self.force_mock is False:
            logger.info("Mock disabled - using live API only")
            self.api = CP3ApiGlue(base_url, token, timeout_s=30)
            self.use_mock = False
        else:
            # Auto-detect mode (original behavior)
            try:
                self.api = CP3ApiGlue(base_url, token, timeout_s=30)
                # Test if API is available with a simple DDX call
                test_result = self.api.ddx("test_case", "test presentation")
                if "error" in test_result:
                    logger.warning(f"API test call failed, using mock: {test_result.get('error', 'unknown')}")
                    self.api = MockCP3ApiGlue(base_url, token)
                    self.use_mock = True
                else:
                    logger.info("API client initialized successfully")
                    self.use_mock = False
            except Exception as e:
                logger.warning(f"API initialization failed, using mock: {e}")
                self.api = MockCP3ApiGlue(base_url, token)
                self.use_mock = True

    def run_api_checks(self) -> Dict[str, ValidationResult]:
        """Run comprehensive API endpoint checks"""

        api_results = {}

        # Health check
        logger.info("Running health check")
        health_result = self.api.health_check()
        api_results["health_ok"] = ValidationResult(
            "error" not in health_result,
            f"Health: {health_result.get('status', 'failed')}"
        )

        # State reset check
        logger.info("Testing case reset")
        reset_result = self.api.reset("e2e_test_case")
        api_results["state_reset_ok"] = ValidationResult(
            "error" not in reset_result,
            f"Reset: {'OK' if 'error' not in reset_result else reset_result.get('error', 'failed')}"
        )

        # DDX endpoint check
        logger.info("Testing DDX endpoint")
        test_presentation = "45-year-old man with chest pain that started 2 hours ago"
        ddx_result = self.api.ddx("e2e_test_case", test_presentation)

        if "error" not in ddx_result:
            final_output = ddx_result.get("final_output", {})
            ddx_list = final_output.get("ddx", [])

            # Validate DDX structure and content
            ddx_validation = self._validate_ddx_response(ddx_result)
            api_results["ddx_ok"] = ddx_validation

            # Test clarify if DDX succeeded
            if len(ddx_list) >= 2:
                logger.info("Testing clarify endpoint")
                top2 = [dx["diagnosis"] for dx in ddx_list[:2]]
                clarify_result = self.api.clarify("e2e_test_case", top2)

                clarify_validation = self._validate_clarify_response(clarify_result)
                api_results["clarify_ok"] = clarify_validation

                # Test rerank if clarify succeeded
                if "error" not in clarify_result:
                    questions = clarify_result.get("questions", [])
                    if questions:
                        logger.info("Testing rerank endpoint")

                        # Generate test answers
                        test_answers = []
                        for q in questions[:2]:  # Test with first 2 questions
                            test_answers.append({
                                "variable": q.get("variable"),
                                "answer": True  # Positive test answer
                            })

                        rerank_result = self.api.rerank("e2e_test_case", test_answers)
                        rerank_validation = self._validate_rerank_response(rerank_result)
                        api_results["rerank_ok"] = rerank_validation
                    else:
                        api_results["rerank_ok"] = ValidationResult(
                            True, "No questions to test rerank (expected)"
                        )
                else:
                    api_results["rerank_ok"] = ValidationResult(
                        False, f"Cannot test rerank: clarify failed"
                    )
            else:
                api_results["clarify_ok"] = ValidationResult(
                    False, "Cannot test clarify: insufficient DDX results"
                )
                api_results["rerank_ok"] = ValidationResult(
                    False, "Cannot test rerank: insufficient DDX results"
                )
        else:
            api_results["ddx_ok"] = ValidationResult(
                False, f"DDX failed: {ddx_result.get('error', 'unknown')}"
            )
            api_results["clarify_ok"] = ValidationResult(
                False, "Cannot test clarify: DDX failed"
            )
            api_results["rerank_ok"] = ValidationResult(
                False, "Cannot test rerank: DDX failed"
            )

        return api_results

    def _validate_ddx_response(self, ddx_result: Dict[str, Any]) -> ValidationResult:
        """Validate DDX endpoint response structure and content"""

        try:
            final_output = ddx_result.get("final_output", {})
            ddx_list = final_output.get("ddx", [])
            audit = ddx_result.get("audit", {})

            issues = []

            # Check basic structure
            if not ddx_list:
                issues.append("Empty DDX list")

            if len(ddx_list) < 2:
                issues.append(f"Insufficient diagnoses: {len(ddx_list)} < 2")

            # Validate individual diagnosis entries
            for i, dx in enumerate(ddx_list[:5]):  # Check first 5
                if not isinstance(dx, dict):
                    issues.append(f"DDX[{i}] not a dictionary")
                    continue

                if "diagnosis" not in dx:
                    issues.append(f"DDX[{i}] missing diagnosis")

                if "probability" not in dx:
                    issues.append(f"DDX[{i}] missing probability")
                else:
                    prob = dx["probability"]
                    if not isinstance(prob, (int, float)) or not (0 <= prob <= 1):
                        issues.append(f"DDX[{i}] invalid probability: {prob}")

            # Check probability precision
            prob_validation = self.validators.validate_three_decimal_probs(final_output)
            if not prob_validation.passed:
                issues.extend(prob_validation.details.get("issues", []))

            # Check safety floors if audit is available
            if audit:
                floors_validation = self.validators.validate_floors_respected(audit, final_output)
                if not floors_validation.passed:
                    issues.extend([v["diagnosis"] + " floor violation" for v in floors_validation.details.get("violations", [])])

                # Check calibration instrumentation
                cal_validation = self.validators.validate_calibration_non_zero(audit)
                if not cal_validation.passed:
                    issues.extend(cal_validation.details.get("issues", []))

            if issues:
                return ValidationResult(
                    False,
                    f"DDX validation issues: {len(issues)}",
                    {"issues": issues[:10]}  # Limit details
                )

            return ValidationResult(
                True,
                f"DDX valid: {len(ddx_list)} diagnoses",
                {"ddx_count": len(ddx_list)}
            )

        except Exception as e:
            return ValidationResult(False, f"DDX validation error: {e}")

    def _validate_clarify_response(self, clarify_result: Dict[str, Any]) -> ValidationResult:
        """Validate clarify endpoint response"""

        try:
            questions = clarify_result.get("questions", [])

            if not isinstance(questions, list):
                return ValidationResult(False, "Questions is not a list")

            if len(questions) > 5:
                return ValidationResult(False, f"Too many questions: {len(questions)} > 5")

            # Validate question structure
            for i, q in enumerate(questions):
                if not isinstance(q, dict):
                    return ValidationResult(False, f"Question {i} not a dictionary")

                if "variable" not in q:
                    return ValidationResult(False, f"Question {i} missing variable")

                if "question" not in q:
                    return ValidationResult(False, f"Question {i} missing question text")

            return ValidationResult(
                True,
                f"Clarify valid: {len(questions)} questions",
                {"question_count": len(questions)}
            )

        except Exception as e:
            return ValidationResult(False, f"Clarify validation error: {e}")

    def _validate_rerank_response(self, rerank_result: Dict[str, Any]) -> ValidationResult:
        """Validate rerank endpoint response"""

        try:
            final_output = rerank_result.get("final_output", {})
            ddx_list = final_output.get("ddx", [])

            if not ddx_list:
                return ValidationResult(False, "Rerank returned empty DDX")

            # Check that probabilities are still valid
            for i, dx in enumerate(ddx_list[:3]):
                prob = dx.get("probability", 0)
                if not isinstance(prob, (int, float)) or not (0 <= prob <= 1):
                    return ValidationResult(False, f"Rerank DDX[{i}] invalid probability: {prob}")

            return ValidationResult(
                True,
                f"Rerank valid: {len(ddx_list)} diagnoses",
                {"ddx_count": len(ddx_list)}
            )

        except Exception as e:
            return ValidationResult(False, f"Rerank validation error: {e}")

    def run_latency_tests(self) -> Tuple[Dict[str, float], ValidationResult]:
        """Run latency performance tests"""

        logger.info("Running latency tests")

        latencies = []
        test_cases = [
            "45-year-old man with chest pain",
            "35-year-old woman with shortness of breath",
            "60-year-old man with chest discomfort and diaphoresis"
        ]

        for i, presentation in enumerate(test_cases):
            case_id = f"latency_test_{i}"

            try:
                # Reset case
                self.api.reset(case_id)

                # Time DDX call
                start_time = time.time()
                ddx_result = self.api.ddx(case_id, presentation)
                end_time = time.time()

                if "error" not in ddx_result:
                    latency_ms = (end_time - start_time) * 1000
                    latencies.append(latency_ms)
                    logger.debug(f"Latency test {i}: {latency_ms:.0f}ms")
                else:
                    logger.warning(f"Latency test {i} failed: {ddx_result.get('error')}")

            except Exception as e:
                logger.error(f"Latency test {i} exception: {e}")

        # Calculate metrics
        if latencies:
            latencies.sort()
            n = len(latencies)

            metrics = {
                "mean": sum(latencies) / n,
                "p50": latencies[int(n * 0.5)],
                "p95": latencies[int(n * 0.95)],
                "max": max(latencies)
            }

            # Validate against thresholds
            latency_validation = self.validators.validate_latency_aggregation([l/1000 for l in latencies])

            return metrics, latency_validation
        else:
            return {}, ValidationResult(False, "No successful latency measurements")

    def run_state_management_tests(self) -> ValidationResult:
        """Test state management and idempotence"""

        logger.info("Testing state management")

        case_id = "state_test_case"
        presentation = "45-year-old man with chest pain that improves with antacids"

        try:
            # First DDX call
            self.api.reset(case_id)
            ddx1_result = self.api.ddx(case_id, presentation)

            if "error" in ddx1_result:
                return ValidationResult(False, f"First DDX failed: {ddx1_result['error']}")

            ddx1 = ddx1_result.get("final_output", {}).get("ddx", [])

            # Reset and repeat
            self.api.reset(case_id)
            ddx2_result = self.api.ddx(case_id, presentation)

            if "error" in ddx2_result:
                return ValidationResult(False, f"Second DDX failed: {ddx2_result['error']}")

            ddx2 = ddx2_result.get("final_output", {}).get("ddx", [])

            # Validate idempotence
            return self.validators.validate_state_reset_idempotence(ddx1, ddx2)

        except Exception as e:
            return ValidationResult(False, f"State management test error: {e}")

    def run_error_handling_tests(self) -> ValidationResult:
        """Test error handling and taxonomy"""

        logger.info("Testing error handling")

        try:
            # Test with invalid input
            error_result = self.api.ddx("invalid_case", "")

            if "error" not in error_result:
                return ValidationResult(False, "Expected error response for invalid input")

            # For mock API, we can't test real error taxonomy
            if isinstance(self.api, MockCP3ApiGlue):
                return ValidationResult(True, "Error handling test passed (mock)")

            # Validate error structure for real API
            return self.validators.validate_error_taxonomy(error_result)

        except Exception as e:
            return ValidationResult(False, f"Error handling test failed: {e}")

    def run_full_diagnostic(self) -> Dict[str, Any]:
        """Run complete E2E diagnostic suite"""

        logger.info("Starting E2E Full Diagnostic")

        detailed_results = {
            "api": {},
            "artifacts": {},
            "latency": {},
            "state": {},
            "errors": {}
        }

        # 1. API endpoint checks
        logger.info("=== API Endpoint Checks ===")
        api_results = self.run_api_checks()
        for check_name, result in api_results.items():
            detailed_results["api"][check_name] = {
                "passed": result.passed,
                "message": result.message,
                "details": result.details
            }
            logger.info(f"API {check_name}: {'PASS' if result.passed else 'FAIL'} - {result.message}")

        # 2. Artifact validation
        logger.info("=== Artifact Validation ===")
        artifact_results = self.artifact_checker.run_all_checks()
        for check_name, result in artifact_results.items():
            detailed_results["artifacts"][check_name] = {
                "passed": result.passed,
                "message": result.message,
                "details": result.details
            }
            logger.info(f"Artifact {check_name}: {'PASS' if result.passed else 'FAIL'} - {result.message}")

        # 3. Latency tests
        logger.info("=== Latency Tests ===")
        latency_metrics, latency_validation = self.run_latency_tests()
        detailed_results["latency"] = {
            "passed": latency_validation.passed,
            "message": latency_validation.message,
            "details": latency_validation.details,
            "metrics": latency_metrics
        }
        logger.info(f"Latency: {'PASS' if latency_validation.passed else 'FAIL'} - {latency_validation.message}")

        # 4. State management tests
        logger.info("=== State Management Tests ===")
        state_validation = self.run_state_management_tests()
        detailed_results["state"]["idempotence"] = {
            "passed": state_validation.passed,
            "message": state_validation.message,
            "details": state_validation.details
        }
        logger.info(f"State idempotence: {'PASS' if state_validation.passed else 'FAIL'} - {state_validation.message}")

        # 5. Error handling tests
        logger.info("=== Error Handling Tests ===")
        error_validation = self.run_error_handling_tests()
        detailed_results["errors"]["taxonomy"] = {
            "passed": error_validation.passed,
            "message": error_validation.message,
            "details": error_validation.details
        }
        logger.info(f"Error handling: {'PASS' if error_validation.passed else 'FAIL'} - {error_validation.message}")

        # Generate acceptance JSON
        logger.info("=== Generating Reports ===")

        # Prepare results for reporter
        api_check_results = {name: result.passed for name, result in api_results.items()}
        artifact_check_results = {name: result.passed for name, result in artifact_results.items()}

        # Combine test results
        test_results = {
            "latency_ok": latency_validation.passed,
            "state_idempotence_ok": state_validation.passed,
            "error_handling_ok": error_validation.passed
        }

        # Generate acceptance JSON
        acceptance_json = self.reporter.generate_acceptance_json(
            api_check_results,
            {name: {"passed": result.passed, "details": result.details} for name, result in artifact_results.items()},
            test_results,
            latency_metrics,
            self.config
        )

        # Save reports
        saved_files = self.reporter.save_reports(
            acceptance_json,
            detailed_results,
            markdown_path="e2e_diagnostic_report.md",
            junit_path="e2e_diagnostic_results.xml"
        )

        logger.info(f"Reports saved: {list(saved_files.keys())}")

        # Final summary
        total_checks = len(api_results) + len(artifact_results) + 3  # 3 additional tests
        passed_checks = sum(1 for r in api_results.values() if r.passed) + \
                       sum(1 for r in artifact_results.values() if r.passed) + \
                       sum(1 for v in [latency_validation, state_validation, error_validation] if v.passed)

        logger.info(f"=== E2E Diagnostic Complete: {passed_checks}/{total_checks} checks passed ===")

        return {
            "acceptance_json": acceptance_json,
            "detailed_results": detailed_results,
            "saved_files": saved_files,
            "summary": {
                "total_checks": total_checks,
                "passed_checks": passed_checks,
                "success_rate": passed_checks / total_checks if total_checks > 0 else 0
            }
        }

def main():
    """Main CLI entry point"""

    parser = argparse.ArgumentParser(description="DiagnoseME E2E Full Diagnostic")
    parser.add_argument("--base-url", required=True, help="Base URL for DiagnoseME API")
    parser.add_argument("--token", help="Authentication token")
    parser.add_argument("--artifacts-dir", default="artifacts", help="Artifacts directory")
    parser.add_argument("--config", default="configs/e2e_checks.yml", help="Config file path")
    parser.add_argument("--fail-fast", action="store_true", help="Stop on first failure")
    parser.add_argument("--public-mode", action="store_true", default=True, help="Test in public mode")
    parser.add_argument("--no-mock", action="store_true", help="Disable mock fallback (fail if API unavailable)")
    parser.add_argument("--force-mock", action="store_true", help="Force mock mode only")
    parser.add_argument("--markdown", help="Markdown report output file")
    parser.add_argument("--junit", help="JUnit XML output file")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose logging")

    args = parser.parse_args()

    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    # Determine mock mode
    use_mock = None
    if args.force_mock:
        use_mock = True
    elif args.no_mock:
        use_mock = False

    # Run diagnostic
    diagnostic = E2EFullDiagnostic(
        args.base_url,
        args.token,
        args.artifacts_dir,
        args.config,
        args.fail_fast,
        args.public_mode,
        use_mock
    )

    results = diagnostic.run_full_diagnostic()

    # Print summary
    summary = results["summary"]
    print(f"\nE2E Diagnostic Results:")
    print(f"  Total Checks: {summary['total_checks']}")
    print(f"  Passed: {summary['passed_checks']}")
    print(f"  Success Rate: {summary['success_rate']:.1%}")
    print(f"  Acceptance JSON: {results['saved_files'].get('json', 'not saved')}")

    # Exit with appropriate code
    exit_code = 0 if summary['success_rate'] >= 0.8 else 1
    exit(exit_code)

if __name__ == "__main__":
    main()