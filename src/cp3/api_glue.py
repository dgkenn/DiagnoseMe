#!/usr/bin/env python3
"""
CP-3 API Glue
Optional API helpers for DiagnoseME endpoints
"""

import requests
import time
import logging
from typing import Dict, List, Any, Optional, Union

logger = logging.getLogger(__name__)

class CP3ApiGlue:
    """API client for CP-3 integration with DiagnoseME endpoints"""

    def __init__(self, base: str, token: Optional[str] = None, timeout_s: int = 60):
        self.base = base.rstrip('/')
        self.token = token
        self.timeout = timeout_s

        # Setup session
        self.session = requests.Session()
        if token:
            self.session.headers.update({"Authorization": f"Bearer {token}"})

        self.session.headers.update({
            "Content-Type": "application/json",
            "User-Agent": "CP3-ApiGlue/1.0"
        })

        logger.info(f"CP3ApiGlue initialized for {self.base}")

    def reset(self, case_id: str) -> Dict[str, Any]:
        """Reset case state via /case/reset"""
        try:
            response = self.session.post(
                f"{self.base}/case/reset",
                json={"case_id": case_id},
                timeout=self.timeout
            )

            if response.status_code == 200:
                result = response.json()
                logger.debug(f"Reset case {case_id}: {result.get('cleared', [])}")
                return result
            else:
                logger.error(f"Reset failed for {case_id}: {response.status_code}")
                return {"error": f"Reset failed: {response.status_code}"}

        except Exception as e:
            logger.error(f"Reset request failed for {case_id}: {e}")
            return {"error": str(e)}

    def ddx(self, case_id: str, presentation: str, **modal_texts) -> Dict[str, Any]:
        """Get differential diagnosis via /ddx"""
        payload = {
            "case_id": case_id,
            "presentation": presentation
        }

        # Add optional modal inputs
        if modal_texts:
            payload.update(modal_texts)

        try:
            response = self.session.post(
                f"{self.base}/ddx",
                json=payload,
                timeout=self.timeout
            )

            if response.status_code == 200:
                result = response.json()
                ddx_list = result.get("final_output", {}).get("ddx", [])
                logger.debug(f"DDX for {case_id}: {len(ddx_list)} diagnoses")
                return result
            else:
                logger.error(f"DDX failed for {case_id}: {response.status_code}")
                return {"error": f"DDX failed: {response.status_code}"}

        except Exception as e:
            logger.error(f"DDX request failed for {case_id}: {e}")
            return {"error": str(e)}

    def clarify(self, case_id: str, top2: Optional[List[str]] = None) -> Dict[str, Any]:
        """Get clarification questions via /clarify"""
        payload = {"case_id": case_id}
        if top2:
            payload["top2"] = top2

        try:
            response = self.session.post(
                f"{self.base}/clarify",
                json=payload,
                timeout=self.timeout
            )

            if response.status_code == 200:
                result = response.json()
                questions = result.get("questions", [])
                logger.debug(f"Clarify for {case_id}: {len(questions)} questions")
                return result
            else:
                logger.error(f"Clarify failed for {case_id}: {response.status_code}")
                return {"error": f"Clarify failed: {response.status_code}"}

        except Exception as e:
            logger.error(f"Clarify request failed for {case_id}: {e}")
            return {"error": str(e)}

    def rerank(self, case_id: str, answers: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Update rankings via /rerank with clarification answers"""
        payload = {
            "case_id": case_id,
            "answers": answers
        }

        try:
            response = self.session.post(
                f"{self.base}/rerank",
                json=payload,
                timeout=self.timeout
            )

            if response.status_code == 200:
                result = response.json()
                ddx_list = result.get("final_output", {}).get("ddx", [])
                logger.debug(f"Rerank for {case_id}: {len(ddx_list)} diagnoses")
                return result
            else:
                logger.error(f"Rerank failed for {case_id}: {response.status_code}")
                return {"error": f"Rerank failed: {response.status_code}"}

        except Exception as e:
            logger.error(f"Rerank request failed for {case_id}: {e}")
            return {"error": str(e)}

    def health_check(self) -> Dict[str, Any]:
        """Check API health via /health"""
        try:
            response = self.session.get(
                f"{self.base}/health",
                timeout=self.timeout
            )

            if response.status_code == 200:
                result = response.json()
                logger.debug(f"Health check OK: {result.get('status', 'unknown')}")
                return result
            else:
                logger.error(f"Health check failed: {response.status_code}")
                return {"error": f"Health check failed: {response.status_code}"}

        except Exception as e:
            logger.error(f"Health check request failed: {e}")
            return {"error": str(e)}

    def run_cp3_loop(self, case_id: str, presentation: str, answers_map: Dict[str, Any],
                     max_turns: int = 2) -> Dict[str, Any]:
        """
        Run a complete CP-3 loop: reset -> ddx -> clarify -> rerank

        Args:
            case_id: Case identifier
            presentation: Clinical presentation
            answers_map: Map of variable -> answer for simulation
            max_turns: Maximum CP-3 turns

        Returns:
            Summary of the loop execution
        """

        loop_summary = {
            "case_id": case_id,
            "turns": [],
            "final_ddx": [],
            "metrics": {},
            "errors": []
        }

        try:
            # Step 1: Reset case state
            reset_result = self.reset(case_id)
            if "error" in reset_result:
                loop_summary["errors"].append(f"Reset failed: {reset_result['error']}")
                return loop_summary

            # Step 2: Initial DDX
            ddx_result = self.ddx(case_id, presentation)
            if "error" in ddx_result:
                loop_summary["errors"].append(f"Initial DDX failed: {ddx_result['error']}")
                return loop_summary

            initial_ddx = ddx_result.get("final_output", {}).get("ddx", [])
            if len(initial_ddx) < 2:
                loop_summary["errors"].append("Insufficient diagnoses for CP-3")
                return loop_summary

            current_ddx = initial_ddx
            turn = 0

            # CP-3 loop
            while turn < max_turns:
                turn += 1
                turn_data = {"turn": turn, "questions": [], "answers": []}

                # Get top 2 for clarification
                top2 = [dx["diagnosis"] for dx in current_ddx[:2]]

                # Get clarification questions
                clarify_result = self.clarify(case_id, top2)
                if "error" in clarify_result:
                    loop_summary["errors"].append(f"Clarify turn {turn} failed: {clarify_result['error']}")
                    break

                questions = clarify_result.get("questions", [])
                if not questions:
                    break  # No more questions

                turn_data["questions"] = questions

                # Generate answers from answers_map
                answers = []
                for question in questions:
                    variable = question.get("variable")
                    if variable in answers_map:
                        answer_value = answers_map[variable]
                        answers.append({
                            "variable": variable,
                            "answer": answer_value
                        })
                    else:
                        # "Not available" answer
                        answers.append({
                            "variable": variable,
                            "answer": None
                        })

                turn_data["answers"] = answers

                # Rerank with answers
                rerank_result = self.rerank(case_id, answers)
                if "error" in rerank_result:
                    loop_summary["errors"].append(f"Rerank turn {turn} failed: {rerank_result['error']}")
                    break

                new_ddx = rerank_result.get("final_output", {}).get("ddx", [])
                turn_data["ddx_after"] = new_ddx

                # Check stop conditions
                if self._should_stop(current_ddx, new_ddx, turn, max_turns):
                    current_ddx = new_ddx
                    loop_summary["turns"].append(turn_data)
                    break

                current_ddx = new_ddx
                loop_summary["turns"].append(turn_data)

            # Final metrics
            loop_summary["final_ddx"] = current_ddx
            loop_summary["metrics"] = self._calculate_loop_metrics(initial_ddx, current_ddx, loop_summary["turns"])

        except Exception as e:
            logger.error(f"CP-3 loop failed for {case_id}: {e}")
            loop_summary["errors"].append(f"Loop exception: {str(e)}")

        return loop_summary

    def _should_stop(self, old_ddx: List[Dict], new_ddx: List[Dict], turn: int, max_turns: int) -> bool:
        """Check if CP-3 loop should stop"""

        # Max turns reached
        if turn >= max_turns:
            return True

        # Check for significant changes
        if len(old_ddx) > 0 and len(new_ddx) > 0:
            old_top1 = old_ddx[0].get("probability", 0)
            new_top1 = new_ddx[0].get("probability", 0)

            # Top-1 lift threshold
            if new_top1 - old_top1 >= 0.10:  # 10% lift
                return True

            # Entropy drop (simplified binary entropy for top 2)
            if len(old_ddx) > 1 and len(new_ddx) > 1:
                old_top2 = old_ddx[1].get("probability", 0)
                new_top2 = new_ddx[1].get("probability", 0)

                old_binary_sum = old_top1 + old_top2
                new_binary_sum = new_top1 + new_top2

                if old_binary_sum > 0 and new_binary_sum > 0:
                    old_entropy = self._binary_entropy(old_top1 / old_binary_sum)
                    new_entropy = self._binary_entropy(new_top1 / new_binary_sum)

                    entropy_drop = old_entropy - new_entropy
                    if entropy_drop >= 0.30:  # 30% entropy reduction
                        return True

        return False

    def _binary_entropy(self, p: float) -> float:
        """Calculate binary entropy"""
        import math
        if p <= 0 or p >= 1:
            return 0
        return -(p * math.log2(p) + (1-p) * math.log2(1-p))

    def _calculate_loop_metrics(self, initial_ddx: List[Dict], final_ddx: List[Dict],
                               turns: List[Dict]) -> Dict[str, Any]:
        """Calculate metrics for the CP-3 loop"""

        metrics = {
            "turns_taken": len(turns),
            "questions_asked": sum(len(turn.get("questions", [])) for turn in turns),
            "top1_lift": 0.0,
            "entropy_drop": 0.0
        }

        if initial_ddx and final_ddx:
            initial_top1 = initial_ddx[0].get("probability", 0)
            final_top1 = final_ddx[0].get("probability", 0)
            metrics["top1_lift"] = final_top1 - initial_top1

        return metrics

# Mock API glue for testing when server is unavailable
class MockCP3ApiGlue(CP3ApiGlue):
    """Mock API glue for testing"""

    def __init__(self, base: str = "http://localhost:8000", token: Optional[str] = None, timeout_s: int = 60):
        self.base = base
        self.token = token
        self.timeout = timeout_s
        logger.info("MockCP3ApiGlue initialized")

    def reset(self, case_id: str) -> Dict[str, Any]:
        return {
            "case_id": case_id,
            "cleared": ["features", "clarify_history"],
            "timestamp": "2025-09-21T12:00:00Z"
        }

    def ddx(self, case_id: str, presentation: str, **modal_texts) -> Dict[str, Any]:
        # Simple mock based on presentation keywords
        if "antacid" in presentation.lower() or "gerd" in presentation.lower():
            ddx = [
                {"diagnosis": "gerd", "probability": 0.40},
                {"diagnosis": "acs_mi", "probability": 0.25}
            ]
        elif "exertion" in presentation.lower():
            ddx = [
                {"diagnosis": "acs_mi", "probability": 0.45},
                {"diagnosis": "gerd", "probability": 0.20}
            ]
        else:
            ddx = [
                {"diagnosis": "anxiety", "probability": 0.35},
                {"diagnosis": "gerd", "probability": 0.30}
            ]

        return {
            "request_meta": {"case_id": case_id},
            "final_output": {"ddx": ddx}
        }

    def clarify(self, case_id: str, top2: Optional[List[str]] = None) -> Dict[str, Any]:
        if top2 and len(top2) >= 2:
            if "acs_mi" in top2 and "gerd" in top2:
                questions = [
                    {"variable": "antacid_relief", "question": "Did antacids relieve the pain?"},
                    {"variable": "exertional_pain", "question": "Is the pain brought on by exertion?"}
                ]
            else:
                questions = [
                    {"variable": "pleuritic_quality", "question": "Is the pain sharp and worse with breathing?"}
                ]
        else:
            questions = []

        return {
            "case_id": case_id,
            "questions": questions
        }

    def rerank(self, case_id: str, answers: List[Dict[str, Any]]) -> Dict[str, Any]:
        # Simulate reranking based on answers
        ddx = [
            {"diagnosis": "gerd", "probability": 0.50},
            {"diagnosis": "acs_mi", "probability": 0.20}
        ]

        # Adjust based on answers
        for answer in answers:
            variable = answer.get("variable")
            value = answer.get("answer")

            if variable == "antacid_relief" and value is True:
                # Boost GERD
                ddx[0]["probability"] = 0.60
                ddx[1]["probability"] = 0.15
            elif variable == "exertional_pain" and value is True:
                # Boost ACS
                ddx[0]["probability"] = 0.30
                ddx[1]["probability"] = 0.45

        return {
            "request_meta": {"case_id": case_id},
            "final_output": {"ddx": ddx}
        }

    def health_check(self) -> Dict[str, Any]:
        return {"status": "ok", "version": "mock_v1.0"}