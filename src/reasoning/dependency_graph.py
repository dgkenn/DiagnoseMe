#!/usr/bin/env python3
"""
Dependency Graph for Evidence Combination
Handles conditional links, bucket caps, and pairwise corrections
"""

import yaml
import numpy as np
import logging
from typing import Dict, List, Any, Set, Tuple, Optional
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

@dataclass
class CorrelationBucket:
    """Bucket for correlated evidence features"""
    name: str
    variables: Set[str]
    max_multipliers: int
    description: str = ""

@dataclass
class ConditionalLink:
    """Conditional dependency between variables"""
    parent: str
    child: str
    condition: str  # "present", "absent", "either"
    effect: str     # "enhances", "suppresses", "modifies"
    magnitude: float = 1.0

@dataclass
class PairwiseCorrection:
    """Pairwise correction for specific diagnosis pairs"""
    dx_pair: Tuple[str, str]
    variable: str
    correction_factor: float
    condition: str = "present"

class DependencyGraph:
    """
    Manages evidence dependencies and combination rules
    """

    def __init__(self, config_path: Optional[str] = None):
        self.buckets: Dict[str, CorrelationBucket] = {}
        self.conditional_links: List[ConditionalLink] = []
        self.pairwise_corrections: List[PairwiseCorrection] = []
        self.variable_to_bucket: Dict[str, str] = {}

        if config_path and Path(config_path).exists():
            self.load_from_config(config_path)
        else:
            self._initialize_default_graph()

    def _initialize_default_graph(self):
        """Initialize default dependency graph for chest pain"""

        # Define correlation buckets
        default_buckets = {
            "ischemic_pain": CorrelationBucket(
                name="ischemic_pain",
                variables={"crushing_pain", "pressure_pain", "squeezing_pain"},
                max_multipliers=2,
                description="Related descriptions of ischemic chest pain"
            ),
            "radiation_pattern": CorrelationBucket(
                name="radiation_pattern",
                variables={"radiation_arm", "radiation_jaw", "radiation_back"},
                max_multipliers=2,
                description="Pain radiation patterns"
            ),
            "autonomic_symptoms": CorrelationBucket(
                name="autonomic_symptoms",
                variables={"diaphoresis", "nausea", "vomiting", "lightheadedness"},
                max_multipliers=2,
                description="Autonomic symptoms accompanying chest pain"
            ),
            "pleuritic_features": CorrelationBucket(
                name="pleuritic_features",
                variables={"sharp_pain", "worse_inspiration", "positional_pain"},
                max_multipliers=2,
                description="Pleuritic chest pain characteristics"
            ),
            "acid_relief": CorrelationBucket(
                name="acid_relief",
                variables={"antacid_relief", "acid_taste", "regurgitation"},
                max_multipliers=2,
                description="GERD-related symptoms and relief patterns"
            ),
            "pericardial_features": CorrelationBucket(
                name="pericardial_features",
                variables={"better_leaning_forward", "friction_rub", "positional_relief"},
                max_multipliers=2,
                description="Pericarditis-specific features"
            ),
            "anxiety_features": CorrelationBucket(
                name="anxiety_features",
                variables={"palpitations", "panic", "hyperventilation", "stress_related"},
                max_multipliers=2,
                description="Anxiety and panic-related symptoms"
            ),
            "chest_wall_features": CorrelationBucket(
                name="chest_wall_features",
                variables={"reproducible_tenderness", "localized_pain", "movement_worse"},
                max_multipliers=2,
                description="Musculoskeletal chest wall features"
            )
        }

        self.buckets = default_buckets

        # Build variable-to-bucket mapping
        for bucket_name, bucket in self.buckets.items():
            for variable in bucket.variables:
                self.variable_to_bucket[variable] = bucket_name

        # Default conditional links
        self.conditional_links = [
            ConditionalLink(
                parent="st_elevation",
                child="crushing_pain",
                condition="present",
                effect="enhances",
                magnitude=1.5
            ),
            ConditionalLink(
                parent="young_age",
                child="anxiety_features",
                condition="present",
                effect="enhances",
                magnitude=1.3
            ),
            ConditionalLink(
                parent="meal_related",
                child="acid_relief",
                condition="present",
                effect="enhances",
                magnitude=1.4
            )
        ]

        # Default pairwise corrections
        self.pairwise_corrections = [
            PairwiseCorrection(
                dx_pair=("acs_mi", "gerd"),
                variable="antacid_relief",
                correction_factor=0.3,  # Strong evidence against ACS
                condition="present"
            ),
            PairwiseCorrection(
                dx_pair=("acs_mi", "pericarditis"),
                variable="better_leaning_forward",
                correction_factor=0.2,
                condition="present"
            ),
            PairwiseCorrection(
                dx_pair=("acs_mi", "anxiety"),
                variable="palpitations",
                correction_factor=0.4,
                condition="present"
            )
        ]

    def load_from_config(self, config_path: str):
        """Load dependency graph from YAML config"""

        try:
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)

            # Load buckets
            for bucket_name, bucket_config in config.get('correlation_buckets', {}).items():
                self.buckets[bucket_name] = CorrelationBucket(
                    name=bucket_name,
                    variables=set(bucket_config['variables']),
                    max_multipliers=bucket_config['max_multipliers'],
                    description=bucket_config.get('description', '')
                )

            # Build variable mapping
            for bucket_name, bucket in self.buckets.items():
                for variable in bucket.variables:
                    self.variable_to_bucket[variable] = bucket_name

            # Load conditional links
            for link_config in config.get('conditional_links', []):
                self.conditional_links.append(ConditionalLink(**link_config))

            # Load pairwise corrections
            for correction_config in config.get('pairwise_corrections', []):
                self.pairwise_corrections.append(PairwiseCorrection(
                    dx_pair=tuple(correction_config['dx_pair']),
                    variable=correction_config['variable'],
                    correction_factor=correction_config['correction_factor'],
                    condition=correction_config.get('condition', 'present')
                ))

            logger.info(f"Loaded dependency graph from {config_path}")

        except Exception as e:
            logger.error(f"Failed to load dependency graph: {e}")
            self._initialize_default_graph()

    def apply_bucket_caps(self, variable_log_odds: Dict[str, float]) -> Dict[str, float]:
        """
        Apply bucket caps to prevent over-counting correlated evidence

        Args:
            variable_log_odds: Dictionary mapping variable names to log odds contributions

        Returns:
            Capped log odds contributions
        """

        capped_contributions = variable_log_odds.copy()

        # Group by buckets
        bucket_contributions = {}
        for variable, log_odds in variable_log_odds.items():
            bucket_name = self.variable_to_bucket.get(variable)
            if bucket_name:
                if bucket_name not in bucket_contributions:
                    bucket_contributions[bucket_name] = []
                bucket_contributions[bucket_name].append((variable, log_odds))

        # Apply caps within each bucket
        for bucket_name, contributions in bucket_contributions.items():
            bucket = self.buckets[bucket_name]
            max_multipliers = bucket.max_multipliers

            if len(contributions) > max_multipliers:
                # Sort by magnitude (descending)
                contributions_sorted = sorted(contributions, key=lambda x: abs(x[1]), reverse=True)

                # Keep top max_multipliers, scale down the rest
                scaling_factor = 0.5  # Reduce impact of additional evidence

                for i, (variable, log_odds) in enumerate(contributions_sorted):
                    if i >= max_multipliers:
                        capped_contributions[variable] = log_odds * scaling_factor

        return capped_contributions

    def apply_conditional_links(self, variable_states: Dict[str, bool],
                              variable_log_odds: Dict[str, float]) -> Dict[str, float]:
        """
        Apply conditional dependencies between variables

        Args:
            variable_states: Which variables are present/absent
            variable_log_odds: Log odds contributions

        Returns:
            Modified log odds after applying conditional effects
        """

        modified_log_odds = variable_log_odds.copy()

        for link in self.conditional_links:
            parent_present = variable_states.get(link.parent, False)
            child_present = variable_states.get(link.child, False)

            # Check if condition is met
            condition_met = False
            if link.condition == "present" and parent_present:
                condition_met = True
            elif link.condition == "absent" and not parent_present:
                condition_met = True
            elif link.condition == "either":
                condition_met = True

            if condition_met and child_present and link.child in modified_log_odds:
                if link.effect == "enhances":
                    modified_log_odds[link.child] *= link.magnitude
                elif link.effect == "suppresses":
                    modified_log_odds[link.child] /= link.magnitude

        return modified_log_odds

    def apply_pairwise_corrections(self, variable_states: Dict[str, bool],
                                 dx_pair: Tuple[str, str]) -> float:
        """
        Apply pairwise corrections for specific diagnosis pairs

        Args:
            variable_states: Which variables are present
            dx_pair: Pair of diagnoses being compared

        Returns:
            Log odds adjustment for the pair
        """

        total_correction = 0.0

        for correction in self.pairwise_corrections:
            if (correction.dx_pair == dx_pair or
                correction.dx_pair == (dx_pair[1], dx_pair[0])):

                variable_present = variable_states.get(correction.variable, False)

                if (correction.condition == "present" and variable_present) or \
                   (correction.condition == "absent" and not variable_present):

                    # Apply correction (negative log odds = evidence against first diagnosis)
                    correction_log_odds = np.log(correction.correction_factor)
                    total_correction += correction_log_odds

        return total_correction

    def combine_evidence(self, lr_evidence: Dict[str, float],
                        variable_states: Dict[str, bool],
                        dx_pair: Optional[Tuple[str, str]] = None) -> Dict[str, float]:
        """
        Combine evidence with dependency graph corrections

        Args:
            lr_evidence: Variable name -> log odds contribution
            variable_states: Variable name -> present/absent
            dx_pair: Optional diagnosis pair for pairwise corrections

        Returns:
            Combined and corrected evidence
        """

        # Step 1: Apply bucket caps
        capped_evidence = self.apply_bucket_caps(lr_evidence)

        # Step 2: Apply conditional links
        conditional_evidence = self.apply_conditional_links(variable_states, capped_evidence)

        # Step 3: Apply pairwise corrections if provided
        final_evidence = conditional_evidence.copy()
        if dx_pair:
            pairwise_adjustment = self.apply_pairwise_corrections(variable_states, dx_pair)
            # Apply to both diagnoses in the pair
            for dx in dx_pair:
                if dx in final_evidence:
                    final_evidence[dx] += pairwise_adjustment

        return final_evidence

    def save_to_config(self, config_path: str):
        """Save current dependency graph to YAML config"""

        config = {
            'correlation_buckets': {},
            'conditional_links': [],
            'pairwise_corrections': []
        }

        # Save buckets
        for bucket_name, bucket in self.buckets.items():
            config['correlation_buckets'][bucket_name] = {
                'variables': list(bucket.variables),
                'max_multipliers': bucket.max_multipliers,
                'description': bucket.description
            }

        # Save conditional links
        for link in self.conditional_links:
            config['conditional_links'].append({
                'parent': link.parent,
                'child': link.child,
                'condition': link.condition,
                'effect': link.effect,
                'magnitude': link.magnitude
            })

        # Save pairwise corrections
        for correction in self.pairwise_corrections:
            config['pairwise_corrections'].append({
                'dx_pair': list(correction.dx_pair),
                'variable': correction.variable,
                'correction_factor': correction.correction_factor,
                'condition': correction.condition
            })

        with open(config_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False, indent=2)

        logger.info(f"Saved dependency graph to {config_path}")

    def get_debug_info(self, variable_states: Dict[str, bool]) -> Dict[str, Any]:
        """Get debug information about dependency graph application"""

        debug_info = {
            'active_buckets': {},
            'triggered_links': [],
            'variable_to_bucket_mapping': self.variable_to_bucket
        }

        # Active buckets
        for bucket_name, bucket in self.buckets.items():
            active_variables = [var for var in bucket.variables if variable_states.get(var, False)]
            if active_variables:
                debug_info['active_buckets'][bucket_name] = {
                    'active_variables': active_variables,
                    'max_multipliers': bucket.max_multipliers,
                    'would_cap': len(active_variables) > bucket.max_multipliers
                }

        # Triggered conditional links
        for link in self.conditional_links:
            parent_present = variable_states.get(link.parent, False)
            child_present = variable_states.get(link.child, False)

            condition_met = (
                (link.condition == "present" and parent_present) or
                (link.condition == "absent" and not parent_present) or
                (link.condition == "either")
            )

            if condition_met and child_present:
                debug_info['triggered_links'].append({
                    'parent': link.parent,
                    'child': link.child,
                    'effect': link.effect,
                    'magnitude': link.magnitude
                })

        return debug_info