"""
Clarification loop harness for DiagnoseMe recursive trainer
Simulates the CP-3 clarification process with information gain analysis
"""

import math
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
import random
from collections import defaultdict

import requests


@dataclass
class ClarificationTurn:
    """Single turn in the clarification loop"""
    turn_number: int
    question_text: str
    question_bucket: str
    answer_text: str
    answer_mapping: Dict[str, float]
    information_gain: float
    delta_top1: float
    diagnoses_before: List[Dict[str, Any]]
    diagnoses_after: List[Dict[str, Any]]
    entropy_before: float
    entropy_after: float


@dataclass
class ClarificationSession:
    """Complete clarification session for a case"""
    case_id: str
    initial_diagnoses: List[Dict[str, Any]]
    final_diagnoses: List[Dict[str, Any]]
    turns: List[ClarificationTurn]
    total_turns: int
    total_delta_top1: float
    total_entropy_reduction: float
    session_successful: bool
    termination_reason: str


class ClarificationHarness:
    """Harness for testing clarification loop performance"""

    def __init__(self, config):
        self.config = config
        self.endpoint = config.endpoint

        # Clarification parameters
        self.max_turns = 5
        self.min_information_gain = 0.05
        self.min_delta_top1 = 0.02
        self.entropy_threshold = 0.1

        # Question selection parameters
        self.candidate_questions_limit = 20
        self.bucket_diversity_weight = 0.3

    def run_clarification_for_case(self, case: Dict[str, Any]) -> ClarificationSession:
        """Run complete clarification loop for a single case"""

        case_id = case.get("case_id", "unknown")

        # Get initial diagnosis
        initial_diagnoses = self._get_initial_diagnosis(case)
        if not initial_diagnoses:
            return self._create_failed_session(case_id, "Failed to get initial diagnosis")

        current_diagnoses = initial_diagnoses
        turns = []

        # Add clarification context
        clarification_context = {
            "patient_presentation": case.get("presentation", ""),
            "current_diagnoses": current_diagnoses,
            "previous_answers": []
        }

        for turn_num in range(1, self.max_turns + 1):

            # Check termination conditions
            if self._should_terminate(current_diagnoses, turns):
                termination_reason = self._get_termination_reason(current_diagnoses, turns)
                break

            # Get candidate questions
            questions = self._get_candidate_questions(clarification_context)
            if not questions:
                termination_reason = "No candidate questions available"
                break

            # Select best question
            selected_question = self._select_best_question(
                questions, current_diagnoses, clarification_context
            )

            if not selected_question:
                termination_reason = "No suitable question found"
                break

            # Simulate answer (or use provided answer if available)
            answer_info = self._get_answer_for_question(case, selected_question, turn_num)

            # Get updated diagnosis
            updated_context = clarification_context.copy()
            updated_context["previous_answers"].append({
                "question": selected_question["text"],
                "answer": answer_info["text"],
                "bucket": selected_question.get("bucket", "unknown")
            })

            new_diagnoses = self._get_diagnosis_with_clarification(case, updated_context)
            if not new_diagnoses:
                termination_reason = f"Failed to get updated diagnosis at turn {turn_num}"
                break

            # Calculate information gain metrics
            entropy_before = self._calculate_entropy(current_diagnoses)
            entropy_after = self._calculate_entropy(new_diagnoses)
            information_gain = entropy_before - entropy_after

            delta_top1 = 0.0
            if current_diagnoses and new_diagnoses:
                delta_top1 = new_diagnoses[0].get("p", 0.0) - current_diagnoses[0].get("p", 0.0)

            # Create turn record
            turn = ClarificationTurn(
                turn_number=turn_num,
                question_text=selected_question["text"],
                question_bucket=selected_question.get("bucket", "unknown"),
                answer_text=answer_info["text"],
                answer_mapping=answer_info.get("mapping", {}),
                information_gain=information_gain,
                delta_top1=delta_top1,
                diagnoses_before=current_diagnoses,
                diagnoses_after=new_diagnoses,
                entropy_before=entropy_before,
                entropy_after=entropy_after
            )

            turns.append(turn)
            current_diagnoses = new_diagnoses
            clarification_context = updated_context

            # Check if we made sufficient progress
            if information_gain < self.min_information_gain and delta_top1 < self.min_delta_top1:
                termination_reason = "Insufficient information gain"
                break

        else:
            termination_reason = "Maximum turns reached"

        # Calculate session metrics
        total_delta_top1 = 0.0
        total_entropy_reduction = 0.0

        if turns:
            if initial_diagnoses and current_diagnoses:
                total_delta_top1 = current_diagnoses[0].get("p", 0.0) - initial_diagnoses[0].get("p", 0.0)

            initial_entropy = self._calculate_entropy(initial_diagnoses)
            final_entropy = self._calculate_entropy(current_diagnoses)
            total_entropy_reduction = initial_entropy - final_entropy

        session_successful = (
            len(turns) > 0 and
            total_delta_top1 >= self.min_delta_top1 and
            total_entropy_reduction >= 0.1
        )

        return ClarificationSession(
            case_id=case_id,
            initial_diagnoses=initial_diagnoses,
            final_diagnoses=current_diagnoses,
            turns=turns,
            total_turns=len(turns),
            total_delta_top1=total_delta_top1,
            total_entropy_reduction=total_entropy_reduction,
            session_successful=session_successful,
            termination_reason=termination_reason
        )

    def _get_initial_diagnosis(self, case: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
        """Get initial diagnosis from the DDx endpoint"""

        try:
            response = requests.post(
                f"{self.endpoint}/ddx",
                json={
                    "presentation": case.get("presentation", ""),
                    "patient_info": case.get("patient_info", {}),
                    "include_audit": False
                },
                timeout=self.config.timeout
            )

            if response.status_code == 200:
                data = response.json()
                return data.get("diagnoses", [])

        except Exception as e:
            print(f"Error getting initial diagnosis: {e}")

        return None

    def _get_candidate_questions(self, context: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Get candidate questions for clarification"""

        try:
            response = requests.post(
                f"{self.endpoint}/clarify",
                json={
                    "presentation": context.get("patient_presentation", ""),
                    "current_diagnoses": context.get("current_diagnoses", []),
                    "previous_answers": context.get("previous_answers", []),
                    "max_questions": self.candidate_questions_limit,
                    "include_metadata": True
                },
                timeout=self.config.timeout
            )

            if response.status_code == 200:
                data = response.json()
                return data.get("questions", [])

        except Exception as e:
            print(f"Error getting candidate questions: {e}")

        return []

    def _select_best_question(self, questions: List[Dict[str, Any]],
                            current_diagnoses: List[Dict[str, Any]],
                            context: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Select the best question based on information gain potential"""

        if not questions:
            return None

        # Score questions based on multiple criteria
        scored_questions = []

        for question in questions:
            score = self._score_question(question, current_diagnoses, context)
            scored_questions.append((score, question))

        # Sort by score (descending)
        scored_questions.sort(key=lambda x: x[0], reverse=True)

        # Return the highest-scoring question
        return scored_questions[0][1] if scored_questions else None

    def _score_question(self, question: Dict[str, Any],
                       current_diagnoses: List[Dict[str, Any]],
                       context: Dict[str, Any]) -> float:
        """Score a question based on expected information gain"""

        score = 0.0

        # Base information gain score
        predicted_ig = question.get("predicted_information_gain", 0.0)
        score += predicted_ig * 1.0

        # Bucket diversity bonus
        used_buckets = set()
        for answer in context.get("previous_answers", []):
            used_buckets.add(answer.get("bucket", "unknown"))

        question_bucket = question.get("bucket", "unknown")
        if question_bucket not in used_buckets:
            score += self.bucket_diversity_weight

        # Diagnosis uncertainty bonus
        if current_diagnoses:
            top1_prob = current_diagnoses[0].get("p", 0.0)
            uncertainty = 1.0 - top1_prob
            score += uncertainty * 0.2

        # Question relevance score
        relevance = question.get("relevance_score", 0.5)
        score += relevance * 0.3

        return score

    def _get_answer_for_question(self, case: Dict[str, Any],
                               question: Dict[str, Any],
                               turn_num: int) -> Dict[str, Any]:
        """Get answer for a question (simulated or from case data)"""

        # Check if case has predefined answers
        case_answers = case.get("clarification_answers", [])

        for answer_data in case_answers:
            if (answer_data.get("question", "").lower() in question["text"].lower() or
                answer_data.get("turn", 0) == turn_num):
                return {
                    "text": answer_data["answer"],
                    "mapping": answer_data.get("mapping", {}),
                    "confidence": answer_data.get("confidence", 1.0)
                }

        # Simulate answer based on question type and case ground truth
        return self._simulate_answer(question, case)

    def _simulate_answer(self, question: Dict[str, Any], case: Dict[str, Any]) -> Dict[str, Any]:
        """Simulate realistic answer to a question"""

        question_text = question["text"].lower()
        bucket = question.get("bucket", "unknown")

        # Extract ground truth from case
        ground_truth = case.get("ground_truth", {})
        correct_diagnosis = ground_truth.get("diagnosis", "")

        # Simple simulation based on question keywords and ground truth
        answer_text = "No"
        confidence = 0.8
        mapping = {"yes": 0.0, "no": 1.0}

        # Keyword-based answer simulation
        if any(keyword in question_text for keyword in ["pain", "hurt", "ache"]):
            pain_symptoms = ground_truth.get("symptoms", [])
            if any("pain" in symptom.lower() for symptom in pain_symptoms):
                answer_text = "Yes"
                mapping = {"yes": 1.0, "no": 0.0}

        elif any(keyword in question_text for keyword in ["fever", "temperature"]):
            vital_signs = ground_truth.get("vital_signs", {})
            if vital_signs.get("temperature", 0) > 38.0:
                answer_text = "Yes"
                mapping = {"yes": 1.0, "no": 0.0}

        elif any(keyword in question_text for keyword in ["history", "before", "previous"]):
            medical_history = ground_truth.get("medical_history", [])
            if medical_history:
                answer_text = "Yes"
                mapping = {"yes": 0.8, "no": 0.2}

        # Add some randomness for realism
        if random.random() < 0.1:  # 10% chance of flipping answer
            if answer_text == "Yes":
                answer_text = "No"
                mapping = {"yes": 0.2, "no": 0.8}
            else:
                answer_text = "Yes"
                mapping = {"yes": 0.8, "no": 0.2}

        return {
            "text": answer_text,
            "mapping": mapping,
            "confidence": confidence
        }

    def _get_diagnosis_with_clarification(self, case: Dict[str, Any],
                                        context: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
        """Get updated diagnosis with clarification context"""

        try:
            response = requests.post(
                f"{self.endpoint}/ddx",
                json={
                    "presentation": case.get("presentation", ""),
                    "patient_info": case.get("patient_info", {}),
                    "clarification_answers": context.get("previous_answers", []),
                    "include_audit": False
                },
                timeout=self.config.timeout
            )

            if response.status_code == 200:
                data = response.json()
                return data.get("diagnoses", [])

        except Exception as e:
            print(f"Error getting updated diagnosis: {e}")

        return None

    def _calculate_entropy(self, diagnoses: List[Dict[str, Any]]) -> float:
        """Calculate entropy of diagnosis probability distribution"""

        if not diagnoses:
            return 0.0

        entropy = 0.0
        for diagnosis in diagnoses:
            p = diagnosis.get("p", 0.0)
            if p > 0:
                entropy -= p * math.log2(p)

        return entropy

    def _should_terminate(self, current_diagnoses: List[Dict[str, Any]],
                         turns: List[ClarificationTurn]) -> bool:
        """Check if clarification should terminate"""

        # Terminate if high confidence in top diagnosis
        if current_diagnoses and current_diagnoses[0].get("p", 0.0) > 0.9:
            return True

        # Terminate if low entropy
        entropy = self._calculate_entropy(current_diagnoses)
        if entropy < self.entropy_threshold:
            return True

        # Terminate if last few turns had low information gain
        if len(turns) >= 2:
            recent_gains = [turn.information_gain for turn in turns[-2:]]
            if all(gain < self.min_information_gain for gain in recent_gains):
                return True

        return False

    def _get_termination_reason(self, current_diagnoses: List[Dict[str, Any]],
                              turns: List[ClarificationTurn]) -> str:
        """Get reason for termination"""

        if current_diagnoses and current_diagnoses[0].get("p", 0.0) > 0.9:
            return "High confidence achieved"

        entropy = self._calculate_entropy(current_diagnoses)
        if entropy < self.entropy_threshold:
            return "Low entropy achieved"

        if len(turns) >= 2:
            recent_gains = [turn.information_gain for turn in turns[-2:]]
            if all(gain < self.min_information_gain for gain in recent_gains):
                return "Diminishing information gain"

        return "Natural termination"

    def _create_failed_session(self, case_id: str, reason: str) -> ClarificationSession:
        """Create a failed clarification session"""

        return ClarificationSession(
            case_id=case_id,
            initial_diagnoses=[],
            final_diagnoses=[],
            turns=[],
            total_turns=0,
            total_delta_top1=0.0,
            total_entropy_reduction=0.0,
            session_successful=False,
            termination_reason=reason
        )

    def analyze_clarification_patterns(self, sessions: List[ClarificationSession]) -> Dict[str, Any]:
        """Analyze patterns across multiple clarification sessions"""

        if not sessions:
            return {"error": "No sessions to analyze"}

        # Basic statistics
        total_sessions = len(sessions)
        successful_sessions = sum(1 for s in sessions if s.session_successful)
        success_rate = successful_sessions / total_sessions

        # Turn statistics
        turn_counts = [s.total_turns for s in sessions]
        avg_turns = sum(turn_counts) / len(turn_counts) if turn_counts else 0

        # Delta top1 statistics
        delta_top1_values = [s.total_delta_top1 for s in sessions if s.total_delta_top1 > 0]
        avg_delta_top1 = sum(delta_top1_values) / len(delta_top1_values) if delta_top1_values else 0

        # Entropy reduction statistics
        entropy_reductions = [s.total_entropy_reduction for s in sessions if s.total_entropy_reduction > 0]
        avg_entropy_reduction = sum(entropy_reductions) / len(entropy_reductions) if entropy_reductions else 0

        # Question bucket analysis
        bucket_usage = defaultdict(int)
        bucket_effectiveness = defaultdict(list)

        for session in sessions:
            for turn in session.turns:
                bucket = turn.question_bucket
                bucket_usage[bucket] += 1
                bucket_effectiveness[bucket].append(turn.information_gain)

        bucket_stats = {}
        for bucket, gains in bucket_effectiveness.items():
            bucket_stats[bucket] = {
                "usage_count": bucket_usage[bucket],
                "avg_information_gain": sum(gains) / len(gains) if gains else 0
            }

        # Termination reasons
        termination_reasons = defaultdict(int)
        for session in sessions:
            termination_reasons[session.termination_reason] += 1

        return {
            "session_count": total_sessions,
            "success_rate": success_rate,
            "avg_turns_per_session": avg_turns,
            "avg_delta_top1": avg_delta_top1,
            "avg_entropy_reduction": avg_entropy_reduction,
            "bucket_statistics": dict(bucket_stats),
            "termination_reasons": dict(termination_reasons),
            "sessions_with_improvement": len(delta_top1_values),
            "sessions_with_entropy_reduction": len(entropy_reductions)
        }