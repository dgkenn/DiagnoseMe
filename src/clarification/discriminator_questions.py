#!/usr/bin/env python3
"""
Discriminator Question System for CP-3 Clarification Loop
Generates targeted questions to distinguish between top differential diagnoses
"""

from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from enum import Enum

class QuestionType(Enum):
    SYMPTOM_CHARACTER = "symptom_character"
    TIMING_ONSET = "timing_onset"
    ASSOCIATED_SYMPTOMS = "associated_symptoms"
    RISK_FACTORS = "risk_factors"
    RESPONSE_TO_TREATMENT = "response_to_treatment"
    PHYSICAL_EXAM = "physical_exam"
    DIAGNOSTIC_TESTS = "diagnostic_tests"

@dataclass
class DiscriminatorQuestion:
    question_id: str
    question_text: str
    question_type: QuestionType
    target_diagnoses: List[str]
    expected_responses: Dict[str, str]  # diagnosis -> expected response
    information_gain_score: float
    clinical_importance: float

class DiscriminatorQuestionGenerator:
    """Generates discriminator questions based on top differential diagnoses"""

    def __init__(self):
        self.question_database = self._build_question_database()

    def _build_question_database(self) -> Dict[str, List[DiscriminatorQuestion]]:
        """Build database of discriminator questions for chest pain diagnoses"""

        questions = {
            # Pain Character Questions
            "pain_character": [
                DiscriminatorQuestion(
                    question_id="crushing_vs_sharp",
                    question_text="Can you describe the quality of your chest pain? Is it crushing/pressure-like, sharp/stabbing, burning, or tearing?",
                    question_type=QuestionType.SYMPTOM_CHARACTER,
                    target_diagnoses=["Acute Coronary Syndrome / MI", "Pericarditis/Myopericarditis", "GERD/Esophagitis", "Aortic Dissection"],
                    expected_responses={
                        "Acute Coronary Syndrome / MI": "crushing, pressure, squeezing",
                        "Pericarditis/Myopericarditis": "sharp, stabbing, pleuritic",
                        "GERD/Esophagitis": "burning, gnawing",
                        "Aortic Dissection": "tearing, ripping, sharp"
                    },
                    information_gain_score=0.9,
                    clinical_importance=0.95
                ),
                DiscriminatorQuestion(
                    question_id="radiation_pattern",
                    question_text="Does the pain spread or radiate anywhere? For example, to your arms, jaw, neck, or back?",
                    question_type=QuestionType.SYMPTOM_CHARACTER,
                    target_diagnoses=["Acute Coronary Syndrome / MI", "Aortic Dissection", "GERD/Esophagitis"],
                    expected_responses={
                        "Acute Coronary Syndrome / MI": "left arm, jaw, both arms",
                        "Aortic Dissection": "back, between shoulder blades",
                        "GERD/Esophagitis": "throat, neck (atypical)"
                    },
                    information_gain_score=0.85,
                    clinical_importance=0.9
                )
            ],

            # Timing and Onset Questions
            "timing_onset": [
                DiscriminatorQuestion(
                    question_id="onset_pattern",
                    question_text="How did the pain start? Was it sudden (within seconds), gradual (over minutes to hours), or related to a specific activity?",
                    question_type=QuestionType.TIMING_ONSET,
                    target_diagnoses=["Acute Coronary Syndrome / MI", "Aortic Dissection", "Pulmonary Embolism", "Pneumothorax"],
                    expected_responses={
                        "Acute Coronary Syndrome / MI": "gradual or with exertion",
                        "Aortic Dissection": "sudden, maximal at onset",
                        "Pulmonary Embolism": "sudden",
                        "Pneumothorax": "sudden, often at rest"
                    },
                    information_gain_score=0.8,
                    clinical_importance=0.9
                ),
                DiscriminatorQuestion(
                    question_id="exertional_pattern",
                    question_text="Is the pain brought on by physical activity or emotional stress? Does it get better with rest?",
                    question_type=QuestionType.TIMING_ONSET,
                    target_diagnoses=["Acute Coronary Syndrome / MI", "Aortic Stenosis / HOCM", "Anxiety/Panic"],
                    expected_responses={
                        "Acute Coronary Syndrome / MI": "yes, worse with exertion, better with rest",
                        "Aortic Stenosis / HOCM": "yes, worse with exertion",
                        "Anxiety/Panic": "often with emotional stress, not physical exertion"
                    },
                    information_gain_score=0.75,
                    clinical_importance=0.85
                )
            ],

            # Positional and Environmental Questions
            "positional": [
                DiscriminatorQuestion(
                    question_id="positional_changes",
                    question_text="Does the pain change when you change positions, such as sitting forward, lying flat, or taking deep breaths?",
                    question_type=QuestionType.SYMPTOM_CHARACTER,
                    target_diagnoses=["Pericarditis/Myopericarditis", "GERD/Esophagitis", "Costochondritis/MSK chest wall pain"],
                    expected_responses={
                        "Pericarditis/Myopericarditis": "better sitting forward, worse lying flat",
                        "GERD/Esophagitis": "worse lying down, especially after meals",
                        "Costochondritis/MSK chest wall pain": "worse with movement, deep breaths"
                    },
                    information_gain_score=0.8,
                    clinical_importance=0.8
                )
            ],

            # Associated Symptoms
            "associated_symptoms": [
                DiscriminatorQuestion(
                    question_id="autonomic_symptoms",
                    question_text="Have you experienced sweating, nausea, vomiting, or lightheadedness along with the chest pain?",
                    question_type=QuestionType.ASSOCIATED_SYMPTOMS,
                    target_diagnoses=["Acute Coronary Syndrome / MI", "Aortic Dissection", "Pulmonary Embolism"],
                    expected_responses={
                        "Acute Coronary Syndrome / MI": "diaphoresis, nausea common",
                        "Aortic Dissection": "severe symptoms, syncope possible",
                        "Pulmonary Embolism": "lightheadedness, syncope"
                    },
                    information_gain_score=0.7,
                    clinical_importance=0.8
                ),
                DiscriminatorQuestion(
                    question_id="respiratory_symptoms",
                    question_text="Are you experiencing shortness of breath, cough, or difficulty breathing?",
                    question_type=QuestionType.ASSOCIATED_SYMPTOMS,
                    target_diagnoses=["Pulmonary Embolism", "Pneumothorax", "Pneumonia", "Acute Coronary Syndrome / MI"],
                    expected_responses={
                        "Pulmonary Embolism": "sudden dyspnea, may have cough",
                        "Pneumothorax": "sudden dyspnea",
                        "Pneumonia": "dyspnea with productive cough, fever",
                        "Acute Coronary Syndrome / MI": "dyspnea on exertion or at rest"
                    },
                    information_gain_score=0.75,
                    clinical_importance=0.85
                )
            ],

            # Substance Use and Recent Events
            "recent_events": [
                DiscriminatorQuestion(
                    question_id="recent_stimulant_use",
                    question_text="Have you used any stimulants recently, such as cocaine, amphetamines, or energy drinks with high caffeine?",
                    question_type=QuestionType.RISK_FACTORS,
                    target_diagnoses=["Cocaine/Amphetamine Ischemia", "Anxiety/Panic"],
                    expected_responses={
                        "Cocaine/Amphetamine Ischemia": "yes, within hours",
                        "Anxiety/Panic": "possible caffeine excess"
                    },
                    information_gain_score=0.95,
                    clinical_importance=0.95
                ),
                DiscriminatorQuestion(
                    question_id="recent_illness_travel",
                    question_text="Have you had any recent illness, surgery, long travel, or been immobilized recently?",
                    question_type=QuestionType.RISK_FACTORS,
                    target_diagnoses=["Pulmonary Embolism", "Pericarditis/Myopericarditis", "Pneumonia"],
                    expected_responses={
                        "Pulmonary Embolism": "recent surgery, travel, immobilization",
                        "Pericarditis/Myopericarditis": "recent viral illness",
                        "Pneumonia": "recent illness, respiratory symptoms"
                    },
                    information_gain_score=0.8,
                    clinical_importance=0.8
                )
            ],

            # Response to Interventions
            "treatment_response": [
                DiscriminatorQuestion(
                    question_id="medication_response",
                    question_text="Have you tried any medications for the pain? Did antacids, nitroglycerin, or pain relievers help?",
                    question_type=QuestionType.RESPONSE_TO_TREATMENT,
                    target_diagnoses=["GERD/Esophagitis", "Acute Coronary Syndrome / MI", "Costochondritis/MSK chest wall pain"],
                    expected_responses={
                        "GERD/Esophagitis": "antacids provide relief",
                        "Acute Coronary Syndrome / MI": "nitroglycerin may help",
                        "Costochondritis/MSK chest wall pain": "NSAIDs may help"
                    },
                    information_gain_score=0.8,
                    clinical_importance=0.75
                )
            ],

            # Anti-ACS Bias Mitigation Questions (from patch plan)
            "anti_acs_discriminators": [
                DiscriminatorQuestion(
                    question_id="gerd_acs_q1",
                    question_text="Does the chest discomfort improve with antacids (Tums, Mylanta, etc.)?",
                    question_type=QuestionType.RESPONSE_TO_TREATMENT,
                    target_diagnoses=["GERD/Esophagitis", "Acute Coronary Syndrome / MI"],
                    expected_responses={
                        "GERD/Esophagitis": "Yes, significantly better",
                        "Acute Coronary Syndrome / MI": "No improvement"
                    },
                    information_gain_score=0.85,
                    clinical_importance=0.90
                ),
                DiscriminatorQuestion(
                    question_id="peri_acs_q1",
                    question_text="Does the chest pain get better when you lean forward or sit up?",
                    question_type=QuestionType.SYMPTOM_CHARACTER,
                    target_diagnoses=["Pericarditis/Myopericarditis", "Acute Coronary Syndrome / MI"],
                    expected_responses={
                        "Pericarditis/Myopericarditis": "Yes, much better",
                        "Acute Coronary Syndrome / MI": "No change"
                    },
                    information_gain_score=0.90,
                    clinical_importance=0.95
                ),
                DiscriminatorQuestion(
                    question_id="anx_acs_q1",
                    question_text="Are you experiencing a rapid or pounding heartbeat along with the chest discomfort?",
                    question_type=QuestionType.ASSOCIATED_SYMPTOMS,
                    target_diagnoses=["Anxiety/Panic", "Acute Coronary Syndrome / MI"],
                    expected_responses={
                        "Anxiety/Panic": "Yes, very noticeable",
                        "Acute Coronary Syndrome / MI": "No"
                    },
                    information_gain_score=0.75,
                    clinical_importance=0.80
                )
            ]
        }

        # Flatten the database
        all_questions = []
        for category, question_list in questions.items():
            all_questions.extend(question_list)

        return questions

    def select_discriminator_questions(self, ddx_results: List[Dict[str, Any]],
                                     max_questions: int = 3) -> List[DiscriminatorQuestion]:
        """Select the most informative questions for the top differential diagnoses"""

        if not ddx_results:
            return []

        # Get top diagnoses (those with significant probability)
        top_diagnoses = []
        for result in ddx_results:
            if result.get("prob", 0.0) >= 0.1:  # 10% threshold for consideration
                top_diagnoses.append(result["dx"])

        if len(top_diagnoses) < 2:
            return []  # Need at least 2 diagnoses to discriminate

        # Score all questions based on relevance to top diagnoses
        scored_questions = []

        for category, questions in self.question_database.items():
            for question in questions:
                relevance_score = self._calculate_relevance_score(question, top_diagnoses)
                if relevance_score > 0:
                    scored_questions.append((question, relevance_score))

        # Sort by score and return top questions
        scored_questions.sort(key=lambda x: x[1], reverse=True)

        return [question for question, score in scored_questions[:max_questions]]

    def _calculate_relevance_score(self, question: DiscriminatorQuestion,
                                 top_diagnoses: List[str]) -> float:
        """Calculate how relevant a question is for discriminating between top diagnoses"""

        # Count how many top diagnoses this question can help distinguish
        relevant_diagnoses = 0
        for diagnosis in top_diagnoses:
            if any(target in diagnosis for target in question.target_diagnoses):
                relevant_diagnoses += 1

        if relevant_diagnoses < 2:
            return 0.0  # Question must be relevant to at least 2 top diagnoses

        # Score based on number of relevant diagnoses and question quality
        base_score = relevant_diagnoses / len(top_diagnoses)
        return base_score * question.information_gain_score * question.clinical_importance

    def generate_followup_questions(self, original_question: DiscriminatorQuestion,
                                  response: str) -> List[DiscriminatorQuestion]:
        """Generate follow-up questions based on the response to an initial question"""

        followup_questions = []

        # Simple rule-based follow-ups
        if original_question.question_id == "crushing_vs_sharp":
            if "crushing" in response.lower() or "pressure" in response.lower():
                followup_questions.append(DiscriminatorQuestion(
                    question_id="crushing_followup",
                    question_text="Does this crushing pain radiate to your left arm, jaw, or both arms?",
                    question_type=QuestionType.SYMPTOM_CHARACTER,
                    target_diagnoses=["Acute Coronary Syndrome / MI"],
                    expected_responses={"Acute Coronary Syndrome / MI": "yes, classic radiation"},
                    information_gain_score=0.8,
                    clinical_importance=0.9
                ))

        elif original_question.question_id == "recent_stimulant_use":
            if "yes" in response.lower() or "cocaine" in response.lower():
                followup_questions.append(DiscriminatorQuestion(
                    question_id="stimulant_timing",
                    question_text="How long ago did you use the stimulant? Was it within the last few hours?",
                    question_type=QuestionType.TIMING_ONSET,
                    target_diagnoses=["Cocaine/Amphetamine Ischemia"],
                    expected_responses={"Cocaine/Amphetamine Ischemia": "within 2-6 hours"},
                    information_gain_score=0.9,
                    clinical_importance=0.95
                ))

        return followup_questions

    def get_abstention_questions(self) -> List[DiscriminatorQuestion]:
        """Get questions to ask when system needs to abstain due to uncertainty"""

        return [
            DiscriminatorQuestion(
                question_id="additional_tests_needed",
                question_text="To better evaluate your chest pain, we may need additional tests. Have you had an ECG, chest X-ray, or blood tests done recently?",
                question_type=QuestionType.DIAGNOSTIC_TESTS,
                target_diagnoses=["Multiple"],
                expected_responses={"Multiple": "Test results needed for diagnosis"},
                information_gain_score=0.6,
                clinical_importance=0.9
            )
        ]