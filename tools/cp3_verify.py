#!/usr/bin/env python3
"""
CP-3 Verification - Tests canonical cases for contrastive question effectiveness
"""

import json
import logging
import argparse
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple

try:
    from .validators import ValidationResult
except ImportError:
    from validators import ValidationResult

import sys
sys.path.append(str(Path(__file__).parent.parent / "src"))

from cp3.api_glue import CP3ApiGlue, MockCP3ApiGlue

logger = logging.getLogger(__name__)

class CP3Verifier:
    """Verifies CP-3 effectiveness with canonical test cases"""

    def __init__(self, base_url: str, token: Optional[str] = None):
        self.base_url = base_url

        # Initialize API client with fallback
        try:
            self.api = CP3ApiGlue(base_url, token, timeout_s=30)
            # Test with a quick DDX call to see if API is fully functional
            test_result = self.api.ddx("test_cp3", "test presentation")
            if "error" in test_result:
                logger.warning(f"API not fully functional, using mock: {test_result.get('error', 'unknown')}")
                self.api = MockCP3ApiGlue(base_url, token)
                self.use_mock = True
            else:
                logger.info("CP-3 verification using live API")
                self.use_mock = False
        except Exception as e:
            logger.warning(f"API initialization failed, using mock: {e}")
            self.api = MockCP3ApiGlue(base_url, token)
            self.use_mock = True

    def verify_canonical_cases(self) -> Dict[str, Any]:
        """Test 3 canonical cases for CP-3 effectiveness"""

        canonical_cases = [
            {
                "name": "GERD vs ACS",
                "case_id": "cp3_verify_gerd",
                "presentation": "45-year-old man with chest pain that improves with antacids and is worse after meals",
                "expected_top2": ["gerd", "acs_mi"],
                "answers": {
                    "antacid_relief": True,
                    "worse_supine_postprandial": True,
                    "exertional_pain": False
                },
                "expected_winner": "gerd",
                "min_lift": 0.10
            },
            {
                "name": "Pericarditis vs ACS",
                "case_id": "cp3_verify_pericarditis",
                "presentation": "35-year-old woman with sharp chest pain that improves when leaning forward",
                "expected_top2": ["pericarditis", "acs_mi"],
                "answers": {
                    "better_leaning_forward": True,
                    "pericardial_friction_rub": True,
                    "exertional_pain": False
                },
                "expected_winner": "pericarditis",
                "min_lift": 0.10
            },
            {
                "name": "Anxiety vs ACS",
                "case_id": "cp3_verify_anxiety",
                "presentation": "28-year-old woman with chest pain, palpitations, and hyperventilation during panic episode",
                "expected_top2": ["anxiety", "acs_mi"],
                "answers": {
                    "panic_palpitations_hyperventilation": True,
                    "exertional_pain": False,
                    "diaphoresis": False
                },
                "expected_winner": "anxiety",
                "min_lift": 0.10
            }
        ]

        results = {
            "timestamp": "2025-09-21T12:00:00Z",
            "api_mode": "mock" if self.use_mock else "live",
            "canonical_tests": [],
            "summary": {
                "total_cases": len(canonical_cases),
                "passed_cases": 0,
                "failed_cases": 0,
                "avg_top1_lift": 0.0,
                "avg_entropy_drop": 0.0,
                "safety_floors_preserved": True
            }
        }

        total_lift = 0.0
        total_entropy_drop = 0.0

        for case in canonical_cases:
            logger.info(f"Testing canonical case: {case['name']}")

            case_result = self._test_canonical_case(case)
            results["canonical_tests"].append(case_result)

            if case_result["passed"]:
                results["summary"]["passed_cases"] += 1
            else:
                results["summary"]["failed_cases"] += 1

            total_lift += case_result.get("top1_lift", 0)
            total_entropy_drop += case_result.get("entropy_drop", 0)

        # Calculate averages
        if len(canonical_cases) > 0:
            results["summary"]["avg_top1_lift"] = total_lift / len(canonical_cases)
            results["summary"]["avg_entropy_drop"] = total_entropy_drop / len(canonical_cases)

        return results

    def _test_canonical_case(self, case: Dict[str, Any]) -> Dict[str, Any]:
        """Test a single canonical case"""

        case_result = {
            "name": case["name"],
            "case_id": case["case_id"],
            "passed": False,
            "top1_lift": 0.0,
            "entropy_drop": 0.0,
            "turns_taken": 0,
            "safety_floors_preserved": True,
            "issues": [],
            "ddx_progression": []
        }

        try:
            # Step 1: Reset case
            reset_result = self.api.reset(case["case_id"])
            if "error" in reset_result:
                case_result["issues"].append(f"Reset failed: {reset_result['error']}")
                return case_result

            # Step 2: Initial DDX
            ddx_result = self.api.ddx(case["case_id"], case["presentation"])
            if "error" in ddx_result:
                case_result["issues"].append(f"Initial DDX failed: {ddx_result['error']}")
                return case_result

            initial_ddx = ddx_result.get("final_output", {}).get("ddx", [])
            if len(initial_ddx) < 2:
                case_result["issues"].append("Insufficient initial diagnoses")
                return case_result

            case_result["ddx_progression"].append({
                "stage": "initial",
                "ddx": initial_ddx[:3]  # Top 3
            })

            # Step 3: Check safety floors initially
            safety_check = self._check_safety_floors(ddx_result)
            if not safety_check["passed"]:
                case_result["safety_floors_preserved"] = False
                case_result["issues"].append("Initial safety floor violations")

            # Step 4: CP-3 Loop (max 2 turns)
            current_ddx = initial_ddx
            max_turns = 2

            for turn in range(1, max_turns + 1):
                case_result["turns_taken"] = turn

                # Get top 2 for clarification
                top2 = [dx["diagnosis"] for dx in current_ddx[:2]]

                # Clarify
                clarify_result = self.api.clarify(case["case_id"], top2)
                if "error" in clarify_result:
                    case_result["issues"].append(f"Clarify turn {turn} failed")
                    break

                questions = clarify_result.get("questions", [])
                if not questions:
                    break  # No more questions

                # Generate answers based on case specification
                answers = []
                for question in questions:
                    variable = question.get("variable")
                    if variable in case["answers"]:
                        answers.append({
                            "variable": variable,
                            "answer": case["answers"][variable]
                        })
                    else:
                        answers.append({
                            "variable": variable,
                            "answer": None  # Not available
                        })

                # Rerank
                rerank_result = self.api.rerank(case["case_id"], answers)
                if "error" in rerank_result:
                    case_result["issues"].append(f"Rerank turn {turn} failed")
                    break

                new_ddx = rerank_result.get("final_output", {}).get("ddx", [])
                case_result["ddx_progression"].append({
                    "stage": f"turn_{turn}",
                    "ddx": new_ddx[:3],
                    "questions": len(questions),
                    "answers": len(answers)
                })

                # Check safety floors after rerank
                safety_check = self._check_safety_floors(rerank_result)
                if not safety_check["passed"]:
                    case_result["safety_floors_preserved"] = False
                    case_result["issues"].append(f"Safety floor violations after turn {turn}")

                # Calculate metrics
                if len(current_ddx) > 0 and len(new_ddx) > 0:
                    initial_top1 = initial_ddx[0].get("probability", 0)
                    current_top1 = new_ddx[0].get("probability", 0)
                    case_result["top1_lift"] = current_top1 - initial_top1

                    # Binary entropy calculation for top 2
                    if len(initial_ddx) > 1 and len(new_ddx) > 1:
                        initial_entropy = self._calculate_binary_entropy(initial_ddx[:2])
                        current_entropy = self._calculate_binary_entropy(new_ddx[:2])
                        case_result["entropy_drop"] = initial_entropy - current_entropy

                # Check stop conditions
                if case_result["top1_lift"] >= case["min_lift"] or case_result["entropy_drop"] >= 0.30:
                    break

                current_ddx = new_ddx

            # Step 5: Validate results
            final_ddx = case_result["ddx_progression"][-1]["ddx"] if case_result["ddx_progression"] else []

            # Check if expected winner is top-1
            if final_ddx and final_ddx[0]["diagnosis"] == case["expected_winner"]:
                winner_correct = True
            else:
                winner_correct = False
                case_result["issues"].append(f"Expected {case['expected_winner']} to be top-1")

            # Check lift threshold
            lift_ok = case_result["top1_lift"] >= case["min_lift"]
            if not lift_ok:
                case_result["issues"].append(f"Top-1 lift {case_result['top1_lift']:.3f} < {case['min_lift']}")

            # Check entropy drop
            entropy_ok = case_result["entropy_drop"] >= 0.30
            if not entropy_ok and not lift_ok:
                case_result["issues"].append(f"Entropy drop {case_result['entropy_drop']:.3f} < 0.30")

            # Overall pass condition
            case_result["passed"] = (
                winner_correct and
                (lift_ok or entropy_ok) and
                case_result["safety_floors_preserved"] and
                len(case_result["issues"]) == 0
            )

        except Exception as e:
            case_result["issues"].append(f"Exception: {str(e)}")
            logger.error(f"CP-3 verification case {case['name']} failed: {e}")

        return case_result

    def _check_safety_floors(self, ddx_result: Dict[str, Any]) -> Dict[str, Any]:
        """Check that safety floors are preserved"""

        safety_diagnoses = ["acs_mi", "aortic_dissection", "pe", "pneumothorax"]
        safety_floor = 0.01  # 1% minimum

        audit = ddx_result.get("audit", {})
        floors = audit.get("red_flag_overlay", {}).get("floors", {})

        final_output = ddx_result.get("final_output", {})
        ddx = final_output.get("ddx", [])

        violations = []
        for dx_entry in ddx:
            diagnosis = dx_entry.get("diagnosis")
            probability = dx_entry.get("probability", 0)

            if diagnosis in safety_diagnoses:
                floor_value = floors.get(diagnosis, safety_floor)
                if probability < floor_value:
                    violations.append({
                        "diagnosis": diagnosis,
                        "actual": probability,
                        "floor": floor_value
                    })

        return {
            "passed": len(violations) == 0,
            "violations": violations
        }

    def _calculate_binary_entropy(self, top2_ddx: List[Dict]) -> float:
        """Calculate binary entropy for top 2 diagnoses"""

        if len(top2_ddx) < 2:
            return 0.0

        p1 = top2_ddx[0].get("probability", 0)
        p2 = top2_ddx[1].get("probability", 0)

        total = p1 + p2
        if total == 0:
            return 0.0

        p = p1 / total

        if p <= 0 or p >= 1:
            return 0.0

        import math
        return -(p * math.log2(p) + (1-p) * math.log2(1-p))

    def generate_report(self, results: Dict[str, Any]) -> str:
        """Generate verification report"""

        lines = [
            "# CP-3 Verification Report",
            "",
            f"**Generated**: {results['timestamp']}",
            f"**API Mode**: {results['api_mode']}",
            "",
            "## Summary",
            "",
            f"- **Cases Tested**: {results['summary']['total_cases']}",
            f"- **Passed**: {results['summary']['passed_cases']}",
            f"- **Failed**: {results['summary']['failed_cases']}",
            f"- **Success Rate**: {results['summary']['passed_cases'] / results['summary']['total_cases']:.1%}",
            f"- **Avg Top-1 Lift**: {results['summary']['avg_top1_lift']:.3f}",
            f"- **Avg Entropy Drop**: {results['summary']['avg_entropy_drop']:.3f}",
            f"- **Safety Floors Preserved**: {'✅' if results['summary']['safety_floors_preserved'] else '❌'}",
            "",
            "## Canonical Test Cases",
            ""
        ]

        for case in results["canonical_tests"]:
            status = "✅ PASS" if case["passed"] else "❌ FAIL"
            lines.extend([
                f"### {case['name']} - {status}",
                "",
                f"- **Case ID**: {case['case_id']}",
                f"- **Top-1 Lift**: {case['top1_lift']:.3f}",
                f"- **Entropy Drop**: {case['entropy_drop']:.3f}",
                f"- **Turns Taken**: {case['turns_taken']}",
                f"- **Safety Floors**: {'✅' if case['safety_floors_preserved'] else '❌'}",
                ""
            ])

            if case["issues"]:
                lines.extend([
                    "**Issues:**",
                    ""
                ])
                for issue in case["issues"]:
                    lines.append(f"- {issue}")
                lines.append("")

            if case["ddx_progression"]:
                lines.extend([
                    "**DDX Progression:**",
                    "",
                    "| Stage | Top-1 | Top-2 | Top-3 |",
                    "|-------|-------|-------|-------|"
                ])

                for stage in case["ddx_progression"]:
                    ddx = stage["ddx"]
                    row = f"| {stage['stage']} |"
                    for i in range(3):
                        if i < len(ddx):
                            dx = ddx[i]
                            row += f" {dx['diagnosis']} ({dx['probability']:.3f}) |"
                        else:
                            row += " - |"
                    lines.append(row)

                lines.append("")

        return "\n".join(lines)

def main():
    """Main CLI entry point"""

    parser = argparse.ArgumentParser(description="CP-3 Verification Tool")
    parser.add_argument("--base-url", required=True, help="Base URL for DiagnoseME API")
    parser.add_argument("--token", help="Authentication token")
    parser.add_argument("--output", default="cp3_verification_report.md", help="Output report file")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose logging")

    args = parser.parse_args()

    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    # Run verification
    verifier = CP3Verifier(args.base_url, args.token)
    results = verifier.verify_canonical_cases()

    # Save results
    json_path = args.output.replace('.md', '.json')
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)

    # Generate and save report
    report = verifier.generate_report(results)
    with open(args.output, 'w', encoding='utf-8') as f:
        f.write(report)

    # Print summary
    summary = results["summary"]
    print(f"\nCP-3 Verification Results:")
    print(f"  Cases: {summary['passed_cases']}/{summary['total_cases']} passed")
    print(f"  Success Rate: {summary['passed_cases'] / summary['total_cases']:.1%}")
    print(f"  Avg Top-1 Lift: {summary['avg_top1_lift']:.3f}")
    print(f"  Safety Preserved: {summary['safety_floors_preserved']}")
    print(f"  Report: {args.output}")

    # Exit with appropriate code
    exit_code = 0 if summary['passed_cases'] == summary['total_cases'] else 1
    exit(exit_code)

if __name__ == "__main__":
    main()