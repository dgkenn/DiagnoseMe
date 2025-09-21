#!/usr/bin/env python3
"""
CP-3 Optimizer
Tune selector hyperparameters on synthetic or user-provided adult chest-pain cases
Supports offline simulation and live API evaluation
"""

import math
import copy
import logging
import statistics
from typing import Dict, List, Any, Optional, Union, Tuple
from itertools import product

from .config import config_loader
from .selector import CP3Selector
from .api_glue import CP3ApiGlue, MockCP3ApiGlue

logger = logging.getLogger(__name__)

# Built-in synthetic adult chest-pain cases (no PHI)
BUILT_IN_CASES = [
    {
        "id": "gerd_leaning",
        "presentation": "45-year-old male with burning chest pain worse after meals, relieved by antacids",
        "answers": {
            "antacid_relief": True,
            "worse_supine_postprandial": True,
            "exertional_pain": False,
            "radiation_arm_jaw": False
        },
        "expected_top1": "gerd"
    },
    {
        "id": "pericarditis_leaning",
        "presentation": "28-year-old female with sharp chest pain better when leaning forward",
        "answers": {
            "better_leaning_forward": True,
            "pericardial_friction_rub": True,
            "exertional_pain": False,
            "antacid_relief": False
        },
        "expected_top1": "pericarditis"
    },
    {
        "id": "anxiety_leaning",
        "presentation": "32-year-old female with chest tightness starting with panic and hyperventilation",
        "answers": {
            "panic_palpitations_hyperventilation": True,
            "exertional_pain": False,
            "antacid_relief": False,
            "chest_wall_tenderness_reproducible": False
        },
        "expected_top1": "anxiety"
    },
    {
        "id": "pe_leaning",
        "presentation": "55-year-old female with sharp chest pain worse with breathing after long flight",
        "answers": {
            "pleuritic_quality": True,
            "d_dimer_positive": True,
            "fever_productive_cough": False,
            "wells_pe_strata": True
        },
        "expected_top1": "pe"
    }
]

class CP3Optimizer:
    """
    Tune selector hyperparameters on synthetic or user-provided adult chest-pain cases.
    Supports offline simulation and live API evaluation (/case/reset, /ddx, /clarify, /rerank).
    """

    def __init__(self, pdt: Dict[str, Any], qbank: Dict[str, Any], cfg: Dict[str, Any],
                 api: Optional[Union[CP3ApiGlue, MockCP3ApiGlue]] = None):
        self.pdt = pdt
        self.qbank = qbank
        self.cfg = cfg
        self.api = api
        self.config = config_loader.load_config()

        logger.info(f"CP3Optimizer initialized with {len(self.pdt.get('pairs', []))} PDT pairs")

    def optimize(
        self,
        cases: Optional[List[Dict[str, Any]]] = None,
        mode: str = "offline",
        grid: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Returns a summary dict with best settings and metrics:
        {
          "best": {"k":3,"absent_mode":"symmetric","q_present_default":0.5,"bucket_cap":1},
          "metrics": {...aggregate...},
          "by_case": [...],
          "ablation": {"k": {...}, "absent_mode": {...}, ...}
        }
        """

        if cases is None:
            cases = BUILT_IN_CASES

        if grid is None:
            grid = self._default_grid()

        logger.info(f"Optimizing CP-3 with {len(cases)} cases in {mode} mode")

        # Generate all parameter combinations
        param_combinations = list(product(*grid.values()))
        param_names = list(grid.keys())

        best_score = float('-inf')
        best_params = None
        all_results = []

        for combination in param_combinations:
            params = dict(zip(param_names, combination))

            # Test this parameter set
            result = self._evaluate_params(params, cases, mode)
            result["params"] = params
            all_results.append(result)

            # Calculate composite score
            score = self._calculate_composite_score(result)
            result["composite_score"] = score

            if score > best_score:
                best_score = score
                best_params = params

            logger.debug(f"Params {params}: score={score:.3f}")

        # Generate summary
        summary = {
            "best": best_params,
            "metrics": self._aggregate_metrics([r for r in all_results if r["params"] == best_params][0]),
            "by_case": self._get_best_case_results(all_results, best_params),
            "ablation": self._generate_ablation_study(all_results, param_names)
        }

        logger.info(f"Optimization complete. Best params: {best_params}, score: {best_score:.3f}")

        return summary

    def _default_grid(self) -> Dict[str, List[Any]]:
        """Default hyperparameter grid"""
        return {
            "k": [1, 2, 3],
            "absent_mode": ["symmetric", "zero"],
            "q_present_default": [0.35, 0.5, 0.65],
            "bucket_cap": [1, 2]
        }

    def _evaluate_params(self, params: Dict[str, Any], cases: List[Dict[str, Any]],
                        mode: str) -> Dict[str, Any]:
        """Evaluate a specific parameter set"""

        # Create temporary config with these params
        temp_cfg = copy.deepcopy(self.cfg)
        temp_cfg.update(params)

        results = {
            "case_results": [],
            "violations": 0,
            "total_turns": [],
            "top1_lifts": [],
            "entropy_drops": []
        }

        for case in cases:
            case_result = self._evaluate_case(case, temp_cfg, mode)
            results["case_results"].append(case_result)

            # Aggregate metrics
            if "error" not in case_result:
                results["total_turns"].append(case_result.get("turns", 0))
                results["top1_lifts"].append(case_result.get("top1_lift", 0))
                results["entropy_drops"].append(case_result.get("entropy_drop", 0))
            else:
                results["violations"] += 1

        return results

    def _evaluate_case(self, case: Dict[str, Any], cfg: Dict[str, Any], mode: str) -> Dict[str, Any]:
        """Evaluate a single case"""

        case_id = case["id"]
        presentation = case["presentation"]
        answers = case.get("answers", {})

        try:
            if mode == "offline":
                return self._simulate_offline(case_id, presentation, answers, cfg)
            elif mode == "api":
                return self._evaluate_api(case_id, presentation, answers, cfg)
            else:
                raise ValueError(f"Unknown mode: {mode}")

        except Exception as e:
            logger.error(f"Case evaluation failed for {case_id}: {e}")
            return {"error": str(e), "case_id": case_id}

    def _simulate_offline(self, case_id: str, presentation: str, answers: Dict[str, Any],
                         cfg: Dict[str, Any]) -> Dict[str, Any]:
        """Simulate CP-3 loop offline using contrastive deltas"""

        # Create selector with these params
        selector = CP3Selector(self.pdt, self.qbank, cfg)

        # Mock initial probabilities (simplified)
        current_probs = self._get_mock_initial_probs(presentation)
        observed = {}

        turn = 0
        max_turns = cfg.get("max_turns", 2)
        initial_top1 = max(current_probs.values())

        turns_data = []

        while turn < max_turns:
            turn += 1

            # Get top 2 diagnoses
            sorted_dx = sorted(current_probs.items(), key=lambda x: x[1], reverse=True)
            if len(sorted_dx) < 2:
                break

            top_pair = (sorted_dx[0][0], sorted_dx[1][0])
            pA, pB = sorted_dx[0][1], sorted_dx[1][1]

            # Select questions
            questions = selector.select(top_pair, pA, pB, observed, cfg.get("k", 3))
            if not questions:
                break

            turn_data = {
                "turn": turn,
                "pair": list(top_pair),
                "pA": pA,
                "pB": pB,
                "questions": questions,
                "answers": []
            }

            # Simulate answers and apply contrastive deltas
            entropy_before = self._calculate_binary_entropy(pA, pB)

            for question in questions:
                variable = question["variable"]
                cLLR = question["cLLR"]

                # Get answer from case
                if variable in answers:
                    answer = answers[variable]
                    observed[variable] = answer

                    # Apply contrastive delta
                    if answer is True:
                        # Present case: A gets +0.5*cLLR, B gets -0.5*cLLR
                        delta_A = 0.5 * cLLR
                        delta_B = -0.5 * cLLR
                    else:
                        # Absent case: depends on absent_mode
                        if cfg.get("absent_mode") == "symmetric":
                            delta_A = -0.5 * cLLR
                            delta_B = 0.5 * cLLR
                        else:  # "zero" mode
                            delta_A = 0
                            delta_B = 0

                    # Update probabilities (simplified logit space)
                    current_probs[top_pair[0]] = self._update_prob_with_delta(current_probs[top_pair[0]], delta_A)
                    current_probs[top_pair[1]] = self._update_prob_with_delta(current_probs[top_pair[1]], delta_B)

                    turn_data["answers"].append({
                        "variable": variable,
                        "answer": answer,
                        "delta_A": delta_A,
                        "delta_B": delta_B
                    })

                else:
                    # "Not available" - no delta
                    turn_data["answers"].append({
                        "variable": variable,
                        "answer": None
                    })

            # Renormalize probabilities
            total = sum(current_probs.values())
            if total > 0:
                for dx in current_probs:
                    current_probs[dx] /= total

            # Update turn data
            sorted_dx_after = sorted(current_probs.items(), key=lambda x: x[1], reverse=True)
            pA_after = sorted_dx_after[0][1] if sorted_dx_after else 0
            pB_after = sorted_dx_after[1][1] if len(sorted_dx_after) > 1 else 0

            entropy_after = self._calculate_binary_entropy(pA_after, pB_after)

            turn_data["pA_after"] = pA_after
            turn_data["pB_after"] = pB_after
            turn_data["entropy_drop"] = entropy_before - entropy_after

            turns_data.append(turn_data)

            # Check stop conditions
            top1_lift = pA_after - initial_top1
            if top1_lift >= cfg.get("min_top1_lift", 0.10) or \
               (entropy_before - entropy_after) >= cfg.get("min_entropy_drop", 0.30):
                break

        final_top1 = max(current_probs.values()) if current_probs else 0

        return {
            "case_id": case_id,
            "mode": "offline",
            "turns": len(turns_data),
            "top1_lift": final_top1 - initial_top1,
            "entropy_drop": sum(t.get("entropy_drop", 0) for t in turns_data),
            "questions_asked": sum(len(t.get("questions", [])) for t in turns_data),
            "turns_data": turns_data,
            "final_probs": current_probs
        }

    def _evaluate_api(self, case_id: str, presentation: str, answers: Dict[str, Any],
                     cfg: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluate using live API"""

        if not self.api:
            return {"error": "No API client configured"}

        try:
            # Run CP-3 loop via API
            loop_result = self.api.run_cp3_loop(
                case_id=case_id,
                presentation=presentation,
                answers_map=answers,
                max_turns=cfg.get("max_turns", 2)
            )

            if loop_result.get("errors"):
                return {"error": f"API errors: {loop_result['errors']}"}

            # Extract metrics
            metrics = loop_result.get("metrics", {})

            return {
                "case_id": case_id,
                "mode": "api",
                "turns": metrics.get("turns_taken", 0),
                "top1_lift": metrics.get("top1_lift", 0),
                "entropy_drop": metrics.get("entropy_drop", 0),
                "questions_asked": metrics.get("questions_asked", 0),
                "api_result": loop_result
            }

        except Exception as e:
            return {"error": f"API evaluation failed: {str(e)}"}

    def _get_mock_initial_probs(self, presentation: str) -> Dict[str, float]:
        """Get mock initial probabilities based on presentation"""

        # Simple keyword-based initial probabilities
        if "antacid" in presentation.lower() or "meal" in presentation.lower():
            return {"gerd": 0.40, "acs_mi": 0.25, "anxiety": 0.20, "costochondritis": 0.15}
        elif "exertion" in presentation.lower():
            return {"acs_mi": 0.45, "gerd": 0.20, "anxiety": 0.20, "pe": 0.15}
        elif "panic" in presentation.lower():
            return {"anxiety": 0.50, "acs_mi": 0.20, "gerd": 0.20, "pe": 0.10}
        elif "breathing" in presentation.lower() or "breath" in presentation.lower():
            return {"pe": 0.35, "pneumonia": 0.25, "anxiety": 0.25, "pneumothorax": 0.15}
        else:
            return {"gerd": 0.30, "acs_mi": 0.25, "anxiety": 0.25, "costochondritis": 0.20}

    def _update_prob_with_delta(self, prob: float, delta: float) -> float:
        """Update probability with logit delta"""
        # Convert to logit, apply delta, convert back
        logit = math.log(max(prob, 1e-10) / max(1 - prob, 1e-10))
        new_logit = logit + delta
        new_prob = 1 / (1 + math.exp(-new_logit))
        return max(1e-10, min(1 - 1e-10, new_prob))

    def _calculate_binary_entropy(self, pA: float, pB: float) -> float:
        """Calculate binary entropy for two probabilities"""
        total = pA + pB
        if total <= 0:
            return 0

        p = pA / total
        if p <= 0 or p >= 1:
            return 0

        return -(p * math.log2(p) + (1-p) * math.log2(1-p))

    def _calculate_composite_score(self, result: Dict[str, Any]) -> float:
        """Calculate composite optimization score"""

        if "error" in result or not result["case_results"]:
            return float('-inf')

        # Extract metrics
        top1_lifts = result.get("top1_lifts", [])
        entropy_drops = result.get("entropy_drops", [])
        turns = result.get("total_turns", [])
        violations = result.get("violations", 0)

        # Weights (from config or defaults)
        w1 = 1.0  # Top-1 lift
        w2 = 0.5  # Entropy drop
        w3 = 0.25 # Turns (penalty)
        w4 = 2.0  # Violations (penalty)

        # Calculate means
        mean_top1_lift = statistics.mean(top1_lifts) if top1_lifts else 0
        mean_entropy_drop = statistics.mean(entropy_drops) if entropy_drops else 0
        mean_turns = statistics.mean(turns) if turns else 0

        # Composite score
        score = (w1 * mean_top1_lift +
                w2 * mean_entropy_drop -
                w3 * mean_turns -
                w4 * violations)

        return score

    def _aggregate_metrics(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """Aggregate metrics from best result"""

        top1_lifts = result.get("top1_lifts", [])
        entropy_drops = result.get("entropy_drops", [])
        turns = result.get("total_turns", [])
        violations = result.get("violations", 0)

        return {
            "mean_top1_lift": statistics.mean(top1_lifts) if top1_lifts else 0,
            "mean_entropy_drop": statistics.mean(entropy_drops) if entropy_drops else 0,
            "median_turns": statistics.median(turns) if turns else 0,
            "violations": violations,
            "cases_evaluated": len(result.get("case_results", []))
        }

    def _get_best_case_results(self, all_results: List[Dict], best_params: Dict) -> List[Dict]:
        """Get case-by-case results for best parameters"""

        for result in all_results:
            if result["params"] == best_params:
                return result.get("case_results", [])

        return []

    def _generate_ablation_study(self, all_results: List[Dict], param_names: List[str]) -> Dict[str, Any]:
        """Generate ablation study showing parameter effects"""

        ablation = {}

        for param_name in param_names:
            param_effects = {}

            # Group results by this parameter value
            for result in all_results:
                param_value = result["params"][param_name]
                score = result.get("composite_score", 0)

                if param_value not in param_effects:
                    param_effects[param_value] = []
                param_effects[param_value].append(score)

            # Calculate mean scores
            param_summary = {}
            for value, scores in param_effects.items():
                param_summary[str(value)] = {
                    "mean_score": statistics.mean(scores),
                    "count": len(scores)
                }

            ablation[param_name] = param_summary

        return ablation

def main():
    """CLI entry point for optimizer"""
    import argparse
    import json
    import os

    parser = argparse.ArgumentParser(description="CP-3 Optimizer")
    parser.add_argument("--mode", choices=["offline", "api"], default="offline",
                       help="Optimization mode")
    parser.add_argument("--base", default="http://localhost:8000",
                       help="API base URL for API mode")
    parser.add_argument("--token", help="API token")
    parser.add_argument("--cases", help="JSON file with custom cases")

    args = parser.parse_args()

    # Load configuration
    pdt = config_loader.load_pdt_data()
    qbank = config_loader.load_qbank_data()
    cfg = config_loader.load_config().__dict__

    # Setup API client for API mode
    api = None
    if args.mode == "api":
        try:
            # Try to reach the API
            import requests
            response = requests.get(f"{args.base}/health", timeout=5)
            if response.status_code == 200:
                api = CP3ApiGlue(args.base, args.token)
            else:
                logger.warning("API not reachable, using mock")
                api = MockCP3ApiGlue()
        except:
            logger.warning("API not reachable, using mock")
            api = MockCP3ApiGlue()

    # Load cases
    cases = None
    if args.cases and os.path.exists(args.cases):
        with open(args.cases, 'r') as f:
            cases = json.load(f)

    # Create optimizer and run
    optimizer = CP3Optimizer(pdt, qbank, cfg, api)
    result = optimizer.optimize(cases=cases, mode=args.mode)

    # Output result
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()