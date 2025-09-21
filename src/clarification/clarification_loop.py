#!/usr/bin/env python3
"""
CP-3 Clarification Loop Orchestrator
Implements policy-compliant clarification dialog with entropy triggers
"""

from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from enum import Enum

from .entropy_detector import EntropyDetector, UncertaintyAnalysis
from .discriminator_questions import DiscriminatorQuestionGenerator, DiscriminatorQuestion


class ClarificationAction(Enum):
    PROCEED = "proceed"  # Confidence sufficient, proceed with diagnosis
    CLARIFY = "clarify"  # Ask clarification questions
    ABSTAIN = "abstain"  # Insufficient information, recommend tests


@dataclass
class ClarificationTurn:
    turn_number: int
    questions_asked: List[DiscriminatorQuestion]
    responses_received: List[str]
    uncertainty_before: UncertaintyAnalysis
    uncertainty_after: Optional[UncertaintyAnalysis]
    information_gained: float


@dataclass
class ClarificationSession:
    session_id: str
    initial_ddx: List[Dict[str, Any]]
    turns: List[ClarificationTurn]
    final_action: ClarificationAction
    final_ddx: List[Dict[str, Any]]
    total_information_gained: float
    session_reasoning: List[str]


class ClarificationLoop:
    """Main orchestrator for CP-3 clarification loop"""

    def __init__(self):
        self.entropy_detector = EntropyDetector()
        self.question_generator = DiscriminatorQuestionGenerator()
        self.max_turns = 2  # Policy limit

    def should_trigger_clarification(self, ddx_results: List[Dict[str, Any]]) -> Tuple[bool, UncertaintyAnalysis]:
        """Determine if clarification should be triggered based on policy criteria"""

        uncertainty_analysis = self.entropy_detector.analyze_uncertainty(ddx_results)
        return uncertainty_analysis.should_clarify, uncertainty_analysis

    def generate_clarification_questions(self, ddx_results: List[Dict[str, Any]],
                                       turn_number: int = 1) -> List[DiscriminatorQuestion]:
        """Generate targeted clarification questions for current DDX state"""

        # Policy: Choose 1-3 questions that maximize expected information gain
        max_questions = min(3, max(1, len(ddx_results) // 2))

        questions = self.question_generator.select_discriminator_questions(
            ddx_results, max_questions=max_questions
        )

        return questions

    def process_clarification_responses(self, questions: List[DiscriminatorQuestion],
                                      responses: List[str],
                                      original_ddx: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Process clarification responses and update DDX probabilities"""

        # This is a simplified implementation
        # In practice, would update the diagnostic model with new information
        updated_ddx = original_ddx.copy()

        for question, response in zip(questions, responses):
            # Adjust probabilities based on responses
            self._update_probabilities_from_response(updated_ddx, question, response)

        # Re-normalize probabilities
        total_prob = sum(result.get("prob", 0.0) for result in updated_ddx)
        if total_prob > 0:
            for result in updated_ddx:
                result["prob"] = result.get("prob", 0.0) / total_prob

        # Sort by probability
        updated_ddx.sort(key=lambda x: x.get("prob", 0.0), reverse=True)

        return updated_ddx

    def _update_probabilities_from_response(self, ddx_results: List[Dict[str, Any]],
                                          question: DiscriminatorQuestion,
                                          response: str) -> None:
        """Update diagnosis probabilities based on clarification response"""

        response_lower = response.lower()

        for result in ddx_results:
            diagnosis = result["dx"]
            current_prob = result.get("prob", 0.0)

            # Check if this diagnosis is targeted by the question
            is_targeted = any(target in diagnosis for target in question.target_diagnoses)

            if not is_targeted:
                continue

            # Simple probability adjustment based on response matching
            expected_response = question.expected_responses.get(diagnosis, "").lower()

            if expected_response and any(word in response_lower for word in expected_response.split()):
                # Response supports this diagnosis - more aggressive boost
                boost_factor = 1.5 + (question.information_gain_score * 0.5)
                result["prob"] = min(0.95, current_prob * boost_factor)
            elif "no" in response_lower or "not" in response_lower:
                # Response contradicts this diagnosis - more aggressive penalty
                penalty_factor = 0.4 - (question.information_gain_score * 0.2)
                result["prob"] = max(0.05, current_prob * penalty_factor)

    def run_clarification_session(self, initial_ddx: List[Dict[str, Any]],
                                session_id: str = "cp3_session") -> ClarificationSession:
        """Run a complete clarification session following CP-3 policy"""

        # Initialize session
        session = ClarificationSession(
            session_id=session_id,
            initial_ddx=initial_ddx.copy(),
            turns=[],
            final_action=ClarificationAction.PROCEED,
            final_ddx=initial_ddx.copy(),
            total_information_gained=0.0,
            session_reasoning=[]
        )

        # Check if clarification is needed
        should_clarify, initial_uncertainty = self.should_trigger_clarification(initial_ddx)

        if not should_clarify:
            session.final_action = ClarificationAction.PROCEED
            session.session_reasoning.append("Initial confidence sufficient - no clarification needed")
            return session

        session.session_reasoning.append(f"Clarification triggered: {', '.join(initial_uncertainty.reasoning)}")

        current_ddx = initial_ddx.copy()
        previous_uncertainty = initial_uncertainty

        # Clarification loop (max 2 turns per policy)
        for turn_num in range(1, self.max_turns + 1):
            # Generate questions
            questions = self.generate_clarification_questions(current_ddx, turn_num)

            if not questions:
                session.session_reasoning.append(f"Turn {turn_num}: No discriminator questions available")
                break

            # Create turn record
            turn = ClarificationTurn(
                turn_number=turn_num,
                questions_asked=questions,
                responses_received=[],  # Would be filled by actual user responses
                uncertainty_before=previous_uncertainty,
                uncertainty_after=None,
                information_gained=0.0
            )

            session.turns.append(turn)
            session.session_reasoning.append(f"Turn {turn_num}: Generated {len(questions)} questions")

            # Simulate responses for demonstration (in practice, wait for user input)
            simulated_responses = self._simulate_responses(questions, current_ddx)
            turn.responses_received = simulated_responses

            # Process responses and update DDX
            current_ddx = self.process_clarification_responses(
                questions, simulated_responses, current_ddx
            )

            # Analyze new uncertainty state
            current_uncertainty = self.entropy_detector.analyze_uncertainty(current_ddx)
            turn.uncertainty_after = current_uncertainty

            # Calculate information gained
            if previous_uncertainty.entropy > 0:
                entropy_reduction = previous_uncertainty.entropy - current_uncertainty.entropy
                turn.information_gained = max(0, entropy_reduction)
                session.total_information_gained += turn.information_gained

            # Check stopping criteria
            should_stop, stop_reason = self.entropy_detector.should_stop_clarification(
                previous_uncertainty, current_uncertainty, turn_num
            )

            session.session_reasoning.append(f"Turn {turn_num}: {stop_reason}")

            if should_stop:
                break

            previous_uncertainty = current_uncertainty

        # Determine final action
        final_uncertainty = self.entropy_detector.analyze_uncertainty(current_ddx)

        if final_uncertainty.should_clarify and final_uncertainty.uncertainty_level.value in ["high", "critical"]:
            session.final_action = ClarificationAction.ABSTAIN
            session.session_reasoning.append("Final action: ABSTAIN - Insufficient information for confident diagnosis")
        else:
            session.final_action = ClarificationAction.PROCEED
            session.session_reasoning.append("Final action: PROCEED - Sufficient confidence achieved")

        session.final_ddx = current_ddx

        return session

    def _simulate_responses(self, questions: List[DiscriminatorQuestion],
                          current_ddx: List[Dict[str, Any]]) -> List[str]:
        """Simulate user responses for demonstration purposes"""

        # In practice, this would wait for actual user input
        # For now, return responses that support the top diagnosis
        responses = []
        top_diagnosis = current_ddx[0]["dx"] if current_ddx else ""

        for question in questions:
            # Generate response that supports the top diagnosis
            expected_response = question.expected_responses.get(top_diagnosis, "")

            if question.question_id == "crushing_vs_sharp":
                if "Acute Coronary Syndrome" in top_diagnosis:
                    responses.append("The pain feels like crushing pressure")
                elif "Pericarditis" in top_diagnosis:
                    responses.append("The pain is sharp and stabbing")
                elif "GERD" in top_diagnosis:
                    responses.append("The pain is burning")
                else:
                    responses.append("The pain feels like crushing pressure")

            elif question.question_id == "radiation_pattern":
                if "Acute Coronary Syndrome" in top_diagnosis:
                    responses.append("Yes, it radiates to my left arm and jaw")
                elif "Aortic Dissection" in top_diagnosis:
                    responses.append("Yes, it radiates to my back")
                else:
                    responses.append("Yes, it radiates to my left arm")

            elif question.question_id == "autonomic_symptoms":
                if "Acute Coronary Syndrome" in top_diagnosis:
                    responses.append("Yes, I'm sweating and feel nauseous")
                else:
                    responses.append("Yes, I feel sweaty")

            elif question.question_id == "positional_changes":
                if "Pericarditis" in top_diagnosis:
                    responses.append("Yes, it's better when I sit forward")
                elif "GERD" in top_diagnosis:
                    responses.append("Yes, it's worse when I lie down")
                else:
                    responses.append("Yes, it changes with position")

            elif question.question_id == "recent_stimulant_use":
                if "Cocaine" in top_diagnosis:
                    responses.append("Yes, I used cocaine earlier today")
                else:
                    responses.append("No, I haven't used any stimulants")

            else:
                # Default: provide response that supports top diagnosis if available
                if expected_response:
                    responses.append(f"Yes, {expected_response.split(',')[0]}")
                else:
                    responses.append("Yes, that matches my symptoms")

        return responses

    def generate_abstention_response(self, ddx_results: List[Dict[str, Any]],
                                   uncertainty_analysis: UncertaintyAnalysis) -> Dict[str, Any]:
        """Generate appropriate abstention response with next steps"""

        abstention_questions = self.question_generator.get_abstention_questions()

        return {
            "action": "abstain",
            "reasoning": uncertainty_analysis.reasoning,
            "message": "Need more information for confident diagnosis",
            "recommended_questions": [q.question_text for q in abstention_questions],
            "suggested_workup": self._generate_workup_recommendations(ddx_results),
            "uncertainty_metrics": {
                "entropy": uncertainty_analysis.entropy,
                "top1_confidence": uncertainty_analysis.top1_prob,
                "uncertainty_level": uncertainty_analysis.uncertainty_level.value
            }
        }

    def _generate_workup_recommendations(self, ddx_results: List[Dict[str, Any]]) -> List[str]:
        """Generate workup recommendations based on top diagnoses"""

        recommendations = []
        top_diagnoses = [result["dx"] for result in ddx_results[:3]]

        # Basic workup for chest pain
        recommendations.extend([
            "12-lead ECG",
            "Chest X-ray",
            "Basic metabolic panel"
        ])

        # Add specific tests based on differential
        if any("Acute Coronary Syndrome" in dx or "MI" in dx for dx in top_diagnoses):
            recommendations.extend(["Troponin I/T", "CK-MB"])

        if any("Pulmonary Embolism" in dx for dx in top_diagnoses):
            recommendations.extend(["D-dimer", "CTPA if indicated"])

        if any("Aortic Dissection" in dx for dx in top_diagnoses):
            recommendations.extend(["CT Chest with contrast", "TEE if indicated"])

        return list(set(recommendations))  # Remove duplicates