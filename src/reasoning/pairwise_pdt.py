#!/usr/bin/env python3
"""
Pairwise Discriminator Table (PDT) for CP-3 Clarification
Manages contrastive discriminators for top confusion pairs
"""

import json
import logging
from typing import Dict, List, Any, Tuple, Optional
from dataclasses import dataclass, asdict
from pathlib import Path

from src.evidence.meta.study_models import PairDiscriminator

logger = logging.getLogger(__name__)

@dataclass
class ContrastiveDiscriminator:
    """Single contrastive discriminator for a pair"""
    variable: str
    direction: str  # "present", "absent"
    cLLR: float     # Contrastive log likelihood ratio
    bucket: str
    pmids: List[str]
    qa_status: str
    strength: str   # "strong", "moderate", "weak"
    description: str = ""

class PairwiseDiscriminatorTable:
    """
    Manages pairwise discriminators for confusion reduction
    """

    def __init__(self, config_path: Optional[str] = None):
        self.discriminators: Dict[Tuple[str, str], List[ContrastiveDiscriminator]] = {}
        self.questions: Dict[Tuple[str, str], List[str]] = {}

        if config_path and Path(config_path).exists():
            self.load_from_config(config_path)
        else:
            self._initialize_default_pdt()

    def _initialize_default_pdt(self):
        """Initialize default PDT for top chest pain confusion pairs"""

        # Top confusion pairs from analysis
        confusion_pairs = [
            ("acs_mi", "gerd"),
            ("acs_mi", "pericarditis"),
            ("acs_mi", "anxiety"),
            ("acs_mi", "costochondritis"),
            ("pe", "pneumonia"),
            ("pe", "anxiety")
        ]

        for pair in confusion_pairs:
            self._initialize_pair_discriminators(pair)

    def _initialize_pair_discriminators(self, pair: Tuple[str, str]):
        """Initialize discriminators for a specific pair"""

        dx1, dx2 = pair

        # ACS vs GERD discriminators
        if set(pair) == {"acs_mi", "gerd"}:
            discriminators = [
                ContrastiveDiscriminator(
                    variable="antacid_relief",
                    direction="present",
                    cLLR=1.2,  # Strong evidence for GERD, against ACS
                    bucket="acid_relief",
                    pmids=["needs_evidence"],
                    qa_status="pending",
                    strength="strong",
                    description="Relief with antacids favors GERD over ACS"
                ),
                ContrastiveDiscriminator(
                    variable="worse_supine_postprandial",
                    direction="present",
                    cLLR=0.8,  # Moderate evidence for GERD
                    bucket="esophageal_positional",
                    pmids=["needs_evidence"],
                    qa_status="pending",
                    strength="moderate",
                    description="Worse supine/after meals favors GERD"
                ),
                ContrastiveDiscriminator(
                    variable="acid_regurgitation",
                    direction="present",
                    cLLR=0.8,
                    bucket="acid_relief",
                    pmids=["needs_evidence"],
                    qa_status="pending",
                    strength="moderate",
                    description="Acid taste/regurgitation favors GERD"
                )
            ]

            questions = [
                "Does the chest discomfort improve with antacids (Tums, Mylanta, etc.)?",
                "Is the pain worse when lying flat, especially after meals?",
                "Do you experience acid taste or regurgitation with the chest pain?"
            ]

        # ACS vs Pericarditis discriminators
        elif set(pair) == {"acs_mi", "pericarditis"}:
            discriminators = [
                ContrastiveDiscriminator(
                    variable="better_leaning_forward",
                    direction="present",
                    cLLR=1.2,  # Strong evidence for pericarditis
                    bucket="pericardial_positional",
                    pmids=["needs_evidence"],
                    qa_status="pending",
                    strength="strong",
                    description="Relief leaning forward favors pericarditis over ACS"
                ),
                ContrastiveDiscriminator(
                    variable="friction_rub",
                    direction="present",
                    cLLR=1.2,  # Strong evidence for pericarditis
                    bucket="pericardial_features",
                    pmids=["needs_evidence"],
                    qa_status="pending",
                    strength="strong",
                    description="Pericardial friction rub is pathognomonic for pericarditis"
                ),
                ContrastiveDiscriminator(
                    variable="sharp_pleuritic_pain",
                    direction="present",
                    cLLR=0.5,  # Weak-moderate evidence
                    bucket="pleuritic_features",
                    pmids=["needs_evidence"],
                    qa_status="pending",
                    strength="weak",
                    description="Sharp, pleuritic pain suggests pericarditis"
                )
            ]

            questions = [
                "Does the chest pain get better when you lean forward or sit up?",
                "Is the pain sharp and stabbing, worse with deep breaths?",
                "Have you had a recent viral illness or fever?"
            ]

        # ACS vs Anxiety discriminators
        elif set(pair) == {"acs_mi", "anxiety"}:
            discriminators = [
                ContrastiveDiscriminator(
                    variable="palpitations",
                    direction="present",
                    cLLR=0.8,  # Moderate evidence for anxiety
                    bucket="autonomic",
                    pmids=["needs_evidence"],
                    qa_status="pending",
                    strength="moderate",
                    description="Palpitations favor anxiety over ACS"
                ),
                ContrastiveDiscriminator(
                    variable="panic_hyperventilation",
                    direction="present",
                    cLLR=1.0,  # Strong evidence for anxiety
                    bucket="autonomic",
                    pmids=["needs_evidence"],
                    qa_status="pending",
                    strength="strong",
                    description="Panic with hyperventilation favors anxiety"
                ),
                ContrastiveDiscriminator(
                    variable="young_female",
                    direction="present",
                    cLLR=0.5,  # Weak evidence
                    bucket="demographics",
                    pmids=["needs_evidence"],
                    qa_status="pending",
                    strength="weak",
                    description="Young female demographic favors anxiety"
                )
            ]

            questions = [
                "Are you experiencing a rapid or pounding heartbeat?",
                "Do you feel panicky or like you can't catch your breath?",
                "Is this related to stress or emotional situations?"
            ]

        # Default empty for other pairs
        else:
            discriminators = []
            questions = []

        self.discriminators[pair] = discriminators
        self.questions[pair] = questions

    def get_discriminators(self, dx_pair: Tuple[str, str]) -> List[ContrastiveDiscriminator]:
        """Get discriminators for a diagnosis pair"""

        # Try both orderings
        if dx_pair in self.discriminators:
            return self.discriminators[dx_pair]
        elif (dx_pair[1], dx_pair[0]) in self.discriminators:
            return self.discriminators[(dx_pair[1], dx_pair[0])]
        else:
            return []

    def get_questions(self, dx_pair: Tuple[str, str]) -> List[str]:
        """Get CP-3 questions for a diagnosis pair"""

        # Try both orderings
        if dx_pair in self.questions:
            return self.questions[dx_pair]
        elif (dx_pair[1], dx_pair[0]) in self.questions:
            return self.questions[(dx_pair[1], dx_pair[0])]
        else:
            return []

    def calculate_contrastive_log_odds(self, dx_pair: Tuple[str, str],
                                     variable_states: Dict[str, bool]) -> float:
        """
        Calculate contrastive log odds for a diagnosis pair

        Args:
            dx_pair: Tuple of (dx_a, dx_b)
            variable_states: Which variables are present

        Returns:
            Log odds favoring dx_a over dx_b (positive = favor dx_a)
        """

        discriminators = self.get_discriminators(dx_pair)
        total_cllr = 0.0

        for disc in discriminators:
            variable_present = variable_states.get(disc.variable, False)

            # Check if discriminator applies
            applies = (
                (disc.direction == "present" and variable_present) or
                (disc.direction == "absent" and not variable_present)
            )

            if applies:
                # Apply cLLR based on which diagnosis it favors
                total_cllr += disc.cLLR

        return total_cllr

    def get_active_discriminators(self, dx_pair: Tuple[str, str],
                                variable_states: Dict[str, bool]) -> List[Dict[str, Any]]:
        """Get discriminators that are active for current variable states"""

        discriminators = self.get_discriminators(dx_pair)
        active = []

        for disc in discriminators:
            variable_present = variable_states.get(disc.variable, False)

            applies = (
                (disc.direction == "present" and variable_present) or
                (disc.direction == "absent" and not variable_present)
            )

            if applies:
                active.append({
                    'variable': disc.variable,
                    'direction': disc.direction,
                    'cLLR': disc.cLLR,
                    'strength': disc.strength,
                    'description': disc.description,
                    'qa_status': disc.qa_status
                })

        return active

    def select_clarification_questions(self, top_dx_pairs: List[Tuple[str, str]],
                                     max_questions: int = 3) -> List[Dict[str, Any]]:
        """
        Select best clarification questions for top confusion pairs

        Args:
            top_dx_pairs: List of diagnosis pairs to clarify
            max_questions: Maximum number of questions to return

        Returns:
            List of question dictionaries
        """

        all_questions = []

        for pair in top_dx_pairs:
            questions = self.get_questions(pair)
            discriminators = self.get_discriminators(pair)

            for i, question in enumerate(questions):
                # Calculate expected information gain
                expected_ig = sum(abs(d.cLLR) for d in discriminators) / len(discriminators) if discriminators else 0.5

                all_questions.append({
                    'question_id': f"{pair[0]}_{pair[1]}_q{i+1}",
                    'question_text': question,
                    'target_pair': pair,
                    'expected_information_gain': expected_ig,
                    'discriminators_involved': len(discriminators)
                })

        # Sort by expected information gain
        all_questions.sort(key=lambda x: x['expected_information_gain'], reverse=True)

        return all_questions[:max_questions]

    def load_from_config(self, config_path: str):
        """Load PDT from JSON configuration"""

        try:
            with open(config_path, 'r') as f:
                config = json.load(f)

            # Load discriminators
            for pair_str, disc_list in config.get('discriminators', {}).items():
                pair = tuple(pair_str.split('_vs_'))
                discriminators = []

                for disc_config in disc_list:
                    discriminators.append(ContrastiveDiscriminator(**disc_config))

                self.discriminators[pair] = discriminators

            # Load questions
            for pair_str, questions in config.get('questions', {}).items():
                pair = tuple(pair_str.split('_vs_'))
                self.questions[pair] = questions

            logger.info(f"Loaded PDT from {config_path}")

        except Exception as e:
            logger.error(f"Failed to load PDT: {e}")
            self._initialize_default_pdt()

    def save_to_config(self, config_path: str):
        """Save PDT to JSON configuration"""

        config = {
            'discriminators': {},
            'questions': {},
            'version': '1.0',
            'description': 'Pairwise Discriminator Table for Adult Chest Pain'
        }

        # Save discriminators
        for pair, disc_list in self.discriminators.items():
            pair_str = f"{pair[0]}_vs_{pair[1]}"
            config['discriminators'][pair_str] = [asdict(disc) for disc in disc_list]

        # Save questions
        for pair, questions in self.questions.items():
            pair_str = f"{pair[0]}_vs_{pair[1]}"
            config['questions'][pair_str] = questions

        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)

        logger.info(f"Saved PDT to {config_path}")

    def get_coverage_report(self) -> Dict[str, Any]:
        """Generate coverage report for PDT"""

        report = {
            'total_pairs': len(self.discriminators),
            'pairs_with_discriminators': 0,
            'pairs_with_questions': 0,
            'total_discriminators': 0,
            'by_strength': {'strong': 0, 'moderate': 0, 'weak': 0},
            'qa_status': {'accepted': 0, 'pending': 0, 'rejected': 0},
            'pair_details': {}
        }

        for pair, discriminators in self.discriminators.items():
            pair_str = f"{pair[0]}_vs_{pair[1]}"

            if discriminators:
                report['pairs_with_discriminators'] += 1
                report['total_discriminators'] += len(discriminators)

                for disc in discriminators:
                    report['by_strength'][disc.strength] += 1
                    report['qa_status'][disc.qa_status] += 1

            questions = self.questions.get(pair, [])
            if questions:
                report['pairs_with_questions'] += 1

            report['pair_details'][pair_str] = {
                'discriminators': len(discriminators),
                'questions': len(questions),
                'avg_cllr': sum(abs(d.cLLR) for d in discriminators) / len(discriminators) if discriminators else 0
            }

        return report