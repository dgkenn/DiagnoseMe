#!/usr/bin/env python3
"""
CP-3 Selector (Primer)
Pair-aware, contrastive question selector for adults with chest pain
"""

import math
import logging
from typing import Dict, List, Any, Optional, Tuple, Union
from dataclasses import dataclass

from .config import config_loader

logger = logging.getLogger(__name__)

@dataclass
class QuestionPick:
    """A selected question with metadata"""
    variable: str
    question: str
    gain: float
    bucket: str
    cLLR: float
    pair: Tuple[str, str]

class CP3Selector:
    """
    Pair-aware, contrastive question selector for adults with chest pain.
    Goal: choose up to k questions that maximize expected separation between the
    top-2 candidate diagnoses (A vs B) while respecting bucket caps and safety.
    """

    def __init__(self, pdt: Dict[str, Any], qbank: Dict[str, Any], cfg: Dict[str, Any]):
        self.pdt = pdt
        self.qbank = qbank
        self.cfg = cfg
        self.config = config_loader.load_config()
        self.bucket_caps = config_loader.get_bucket_caps()

        # Build question lookup
        self._build_question_lookup()

        logger.info(f"CP3Selector initialized with {len(self.pdt.get('pairs', []))} PDT pairs")

    def _build_question_lookup(self):
        """Build variable -> question text lookup"""
        self.variable_to_question = {}

        # Add from question bank
        for q in self.qbank.get("questions", []):
            variable = q.get("variable")
            text = q.get("text")
            if variable and text:
                self.variable_to_question[variable] = text

        logger.debug(f"Built question lookup with {len(self.variable_to_question)} questions")

    def select(
        self,
        pair: Tuple[str, str],
        pA: float, pB: float,
        observed: Dict[str, Union[bool, None]],
        k: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Returns a list of up to k picks:
        [{"variable","question","gain","bucket","cLLR","pair":["A","B"]}, ...]
        - 'gain' is the expected increase in |logit pA − logit pB|
        - enforce per-bucket cap (e.g., 1) to avoid double counting
        - only adults and chest-pain variables are considered
        """

        if k is None:
            k = self.config.k_default

        # Check scope compliance
        metadata = {"pair": pair}
        if not self._is_scope_compliant(metadata):
            logger.warning(f"Scope violation for pair {pair}, returning empty selection")
            return []

        # Find PDT entry for this pair
        pdt_entry = self._find_pdt_entry(pair)
        if not pdt_entry:
            logger.warning(f"No PDT entry found for pair {pair}")
            return []

        # Calculate gains for all unobserved discriminators
        candidates = []
        for discriminator in pdt_entry.get("discriminators", []):
            variable = discriminator.get("variable")
            if not variable or observed.get(variable) is not None:
                continue  # Already observed

            gain = self._calculate_gain(pA, pB, discriminator)
            if gain > 0:  # Only consider positive gains
                candidates.append({
                    "variable": variable,
                    "gain": gain,
                    "bucket": discriminator.get("bucket", "unknown"),
                    "cLLR": discriminator.get("cLLR", 0.0),
                    "discriminator": discriminator
                })

        # Sort by gain (descending)
        candidates.sort(key=lambda x: x["gain"], reverse=True)

        # Apply bucket caps
        selected = self._apply_bucket_caps(candidates, observed)

        # Take top k
        selected = selected[:k]

        # Convert to response format
        picks = []
        for candidate in selected:
            question_text = self._get_question_text(candidate["variable"], pdt_entry)

            picks.append({
                "variable": candidate["variable"],
                "question": question_text,
                "gain": round(candidate["gain"], 3),
                "bucket": candidate["bucket"],
                "cLLR": candidate["cLLR"],
                "pair": list(pair)
            })

        logger.info(f"Selected {len(picks)} questions for pair {pair} with gains: "
                   f"{[p['gain'] for p in picks]}")

        return picks

    def _find_pdt_entry(self, pair: Tuple[str, str]) -> Optional[Dict[str, Any]]:
        """Find PDT entry for the given diagnosis pair"""
        for entry in self.pdt.get("pairs", []):
            entry_pair = entry.get("pair", [])
            if len(entry_pair) == 2:
                # Check both orientations
                if (entry_pair[0] == pair[0] and entry_pair[1] == pair[1]) or \
                   (entry_pair[0] == pair[1] and entry_pair[1] == pair[0]):
                    return entry
        return None

    def _calculate_gain(self, pA: float, pB: float, discriminator: Dict[str, Any]) -> float:
        """Calculate expected gain for a discriminator"""
        cLLR = discriminator.get("cLLR", 0.0)
        q_present = self.config.q_present_default

        # Convert probabilities to logits
        zA = self._logit(pA)
        zB = self._logit(pB)

        # Current separation
        current_sep = abs(zA - zB)

        # Present case: both diagnoses shift
        zA_present = zA + 0.5 * cLLR
        zB_present = zB - 0.5 * cLLR
        sep_present = abs(zA_present - zB_present)

        # Absent case (depends on mode)
        if self.config.absent_mode == "symmetric":
            zA_absent = zA - 0.5 * cLLR
            zB_absent = zB + 0.5 * cLLR
            sep_absent = abs(zA_absent - zB_absent)
        else:  # "zero" mode
            sep_absent = current_sep

        # Expected gain
        expected_sep = q_present * sep_present + (1 - q_present) * sep_absent
        gain = expected_sep - current_sep

        return max(0, gain)  # Only positive gains

    def _logit(self, p: float) -> float:
        """Convert probability to logit, handling edge cases"""
        p = max(1e-10, min(1 - 1e-10, p))  # Clamp to avoid log(0)
        return math.log(p / (1 - p))

    def _apply_bucket_caps(self, candidates: List[Dict[str, Any]],
                          observed: Dict[str, Union[bool, None]]) -> List[Dict[str, Any]]:
        """Apply bucket caps to prevent over-counting correlated evidence"""

        # Count how many variables are already observed per bucket
        bucket_counts = {}
        for variable, value in observed.items():
            if value is not None:
                # Find bucket for this variable
                bucket = self._get_variable_bucket(variable)
                if bucket:
                    bucket_counts[bucket] = bucket_counts.get(bucket, 0) + 1

        selected = []
        for candidate in candidates:
            bucket = candidate["bucket"]

            # Check bucket cap
            current_count = bucket_counts.get(bucket, 0)
            cap = self.bucket_caps.get(bucket, self.config.bucket_cap)

            if current_count < cap:
                selected.append(candidate)
                bucket_counts[bucket] = current_count + 1

        return selected

    def _get_variable_bucket(self, variable: str) -> Optional[str]:
        """Get bucket for a variable from variables data"""
        variables_data = config_loader.load_variables_data()

        for var_config in variables_data.get("variables", []):
            if var_config.get("variable_canonical") == variable:
                return var_config.get("bucket")

        return None

    def _get_question_text(self, variable: str, pdt_entry: Dict[str, Any]) -> str:
        """Get question text for a variable"""

        # First, try PDT cp3_questions
        cp3_questions = pdt_entry.get("cp3_questions", [])
        for question in cp3_questions:
            # Simple heuristic: if question mentions variable concepts
            if self._question_matches_variable(question, variable):
                return question

        # Fallback to question bank
        if variable in self.variable_to_question:
            return self.variable_to_question[variable]

        # Last resort: generate basic question
        return f"Is {variable.replace('_', ' ')} present?"

    def _question_matches_variable(self, question: str, variable: str) -> bool:
        """Check if a question matches a variable"""
        question_lower = question.lower()

        # Variable-specific matching
        matches = {
            "antacid_relief": ["antacid", "tums", "gi cocktail"],
            "exertional_pain": ["exertion", "activity", "exercise"],
            "better_leaning_forward": ["leaning forward", "sitting up"],
            "radiation_arm_jaw": ["radiate", "arm", "jaw"],
            "pleuritic_quality": ["deep breath", "breathing"],
            "chest_wall_tenderness_reproducible": ["pressing", "reproduce"],
            "panic_palpitations_hyperventilation": ["panic", "palpitation", "hyperventilation"],
            "asymmetric_pulses_bp": ["pulse", "blood pressure", "arms"],
            "fever_productive_cough": ["fever", "cough"],
            "worse_supine_postprandial": ["meals", "lying"]
        }

        keywords = matches.get(variable, [variable.replace("_", " ")])
        return any(keyword in question_lower for keyword in keywords)

    def _is_scope_compliant(self, metadata: Dict[str, Any]) -> bool:
        """Check if request is compliant with adults-only and chest-pain-only scope"""

        # Check adults-only
        if not config_loader.is_adults_only_context(metadata):
            return False

        # Check chest-pain-only
        if not config_loader.is_chest_pain_context(metadata):
            return False

        return True

def main():
    """CLI entry point for selector"""
    import argparse
    import json

    parser = argparse.ArgumentParser(description="CP-3 Question Selector")
    parser.add_argument("--pair", nargs=2, required=True, help="Diagnosis pair (A B)")
    parser.add_argument("--pA", type=float, required=True, help="Probability of A")
    parser.add_argument("--pB", type=float, required=True, help="Probability of B")
    parser.add_argument("--observed", default="{}", help="Observed variables as JSON")
    parser.add_argument("--k", type=int, default=3, help="Number of questions to select")

    args = parser.parse_args()

    # Load data
    pdt = config_loader.load_pdt_data()
    qbank = config_loader.load_qbank_data()
    cfg = config_loader.load_config()

    # Parse observed
    try:
        observed = json.loads(args.observed)
    except json.JSONDecodeError:
        observed = {}

    # Create selector and run
    selector = CP3Selector(pdt, qbank, cfg.__dict__)
    picks = selector.select(tuple(args.pair), args.pA, args.pB, observed, args.k)

    # Output as JSON
    print(json.dumps(picks, indent=2))

if __name__ == "__main__":
    main()