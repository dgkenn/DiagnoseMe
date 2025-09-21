#!/usr/bin/env python3
"""
Meta-Analysis Engine for Diagnostic Accuracy
REML/DL random-effects; sens/spec → LR+/LR−; CIs using Delta method
"""

import numpy as np
import logging
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass
from scipy import stats
from scipy.optimize import minimize
import warnings

from src.evidence.meta.study_models import StudyRow, MetaEstimate

logger = logging.getLogger(__name__)

@dataclass
class MetaAnalysisResult:
    """Result of meta-analysis computation"""
    lr_pos: float
    lr_neg: float
    ci95_lr_pos: Tuple[float, float]
    ci95_lr_neg: Tuple[float, float]
    tau2: float
    i2: float
    n_studies: int
    n_total: int
    method: str
    heterogeneity_p: float

class MetaAnalyzer:
    """
    Random-effects meta-analysis for diagnostic accuracy studies
    Converts sensitivity/specificity to likelihood ratios
    """

    def __init__(self):
        self.min_studies = 2
        self.continuity_correction = 0.5

    def calculate_lr_from_sens_spec(self, sensitivity: float, specificity: float) -> Tuple[float, float]:
        """Calculate LR+ and LR- from sensitivity and specificity"""

        # Apply continuity correction if at boundaries
        sens = max(0.001, min(0.999, sensitivity))
        spec = max(0.001, min(0.999, specificity))

        lr_pos = sens / (1 - spec)
        lr_neg = (1 - sens) / spec

        return lr_pos, lr_neg

    def calculate_variance_logit(self, tp: int, fp: int, fn: int, tn: int) -> Tuple[float, float, float, float]:
        """Calculate logit transformations and variances for sens/spec"""

        # Apply continuity correction for zero cells
        tp_adj = max(0.5, tp)
        fp_adj = max(0.5, fp)
        fn_adj = max(0.5, fn)
        tn_adj = max(0.5, tn)

        # Calculate sensitivity and specificity
        sens = tp_adj / (tp_adj + fn_adj)
        spec = tn_adj / (tn_adj + fp_adj)

        # Logit transformations
        logit_sens = np.log(sens / (1 - sens))
        logit_spec = np.log(spec / (1 - spec))

        # Variances
        var_logit_sens = 1/tp_adj + 1/fn_adj
        var_logit_spec = 1/tn_adj + 1/fp_adj

        return logit_sens, logit_spec, var_logit_sens, var_logit_spec

    def fit_reml_model(self, logit_values: np.ndarray, variances: np.ndarray) -> Tuple[float, float, float]:
        """
        Fit REML random-effects model

        Returns:
            Tuple of (pooled_estimate, tau2, se_pooled)
        """

        n_studies = len(logit_values)

        if n_studies < 2:
            # Single study - no random effects
            return logit_values[0], 0.0, np.sqrt(variances[0])

        def reml_objective(tau2):
            """REML objective function"""
            try:
                weights = 1.0 / (variances + tau2)
                pooled = np.sum(weights * logit_values) / np.sum(weights)

                # Q statistic
                q = np.sum(weights * (logit_values - pooled)**2)

                # REML log-likelihood (simplified)
                log_lik = -0.5 * (
                    np.sum(np.log(variances + tau2)) +
                    np.log(np.sum(weights)) +
                    q
                )

                return -log_lik  # Minimize negative log-likelihood

            except:
                return 1e10

        # Optimize tau2
        result = minimize(reml_objective, x0=0.1, bounds=[(0, 10)], method='L-BFGS-B')
        tau2_est = result.x[0] if result.success else 0.0

        # Calculate pooled estimate
        weights = 1.0 / (variances + tau2_est)
        pooled_estimate = np.sum(weights * logit_values) / np.sum(weights)
        se_pooled = 1.0 / np.sqrt(np.sum(weights))

        return pooled_estimate, tau2_est, se_pooled

    def calculate_i2(self, logit_values: np.ndarray, variances: np.ndarray, tau2: float) -> float:
        """Calculate I² heterogeneity statistic"""

        n_studies = len(logit_values)

        if n_studies < 2:
            return 0.0

        # Calculate Q statistic
        weights = 1.0 / variances  # Fixed-effects weights
        pooled_fe = np.sum(weights * logit_values) / np.sum(weights)
        q = np.sum(weights * (logit_values - pooled_fe)**2)

        # I² calculation
        df = n_studies - 1
        i2 = max(0, (q - df) / q) * 100 if q > 0 else 0

        return i2

    def convert_to_lr_space(self, logit_sens: float, logit_spec: float,
                           var_logit_sens: float, var_logit_spec: float) -> Tuple[float, float, Tuple[float, float], Tuple[float, float]]:
        """
        Convert logit sens/spec to LR+ and LR- with confidence intervals
        Uses Delta method for variance propagation
        """

        # Convert back to probability scale
        sens = 1 / (1 + np.exp(-logit_sens))
        spec = 1 / (1 + np.exp(-logit_spec))

        # Calculate LRs
        lr_pos = sens / (1 - spec)
        lr_neg = (1 - sens) / spec

        # Delta method for LR+ variance
        # LR+ = sens / (1 - spec)
        # d(LR+)/d(sens) = 1 / (1 - spec)
        # d(LR+)/d(spec) = sens / (1 - spec)²

        dsens_dlogit_sens = sens * (1 - sens)  # Derivative of inverse logit
        dspec_dlogit_spec = spec * (1 - spec)

        dlrpos_dsens = 1 / (1 - spec)
        dlrpos_dspec = sens / ((1 - spec)**2)

        var_lr_pos = (dlrpos_dsens * dsens_dlogit_sens)**2 * var_logit_sens + \
                     (dlrpos_dspec * dspec_dlogit_spec)**2 * var_logit_spec

        # Delta method for LR- variance
        dlrneg_dsens = -1 / spec
        dlrneg_dspec = -(1 - sens) / (spec**2)

        var_lr_neg = (dlrneg_dsens * dsens_dlogit_sens)**2 * var_logit_sens + \
                     (dlrneg_dspec * dspec_dlogit_spec)**2 * var_logit_spec

        # 95% confidence intervals
        z_95 = 1.96

        ci95_lr_pos = (
            max(0.01, lr_pos - z_95 * np.sqrt(var_lr_pos)),
            lr_pos + z_95 * np.sqrt(var_lr_pos)
        )

        ci95_lr_neg = (
            max(0.01, lr_neg - z_95 * np.sqrt(var_lr_neg)),
            lr_neg + z_95 * np.sqrt(var_lr_neg)
        )

        return lr_pos, lr_neg, ci95_lr_pos, ci95_lr_neg

    def meta_analyze_studies(self, studies: List[StudyRow]) -> Optional[MetaAnalysisResult]:
        """
        Perform meta-analysis on a group of studies

        Args:
            studies: List of StudyRow objects with 2x2 table data

        Returns:
            MetaAnalysisResult or None if insufficient data
        """

        if len(studies) < self.min_studies:
            logger.warning(f"Insufficient studies for meta-analysis: {len(studies)}")
            return None

        # Extract logit sens/spec and variances
        logit_sens_list = []
        logit_spec_list = []
        var_sens_list = []
        var_spec_list = []

        valid_studies = []

        for study in studies:
            try:
                logit_sens, logit_spec, var_sens, var_spec = self.calculate_variance_logit(
                    study.tp, study.fp, study.fn, study.tn
                )

                # Check for valid values
                if not (np.isfinite(logit_sens) and np.isfinite(logit_spec) and
                       np.isfinite(var_sens) and np.isfinite(var_spec)):
                    continue

                logit_sens_list.append(logit_sens)
                logit_spec_list.append(logit_spec)
                var_sens_list.append(var_sens)
                var_spec_list.append(var_spec)
                valid_studies.append(study)

            except Exception as e:
                logger.warning(f"Failed to process study {study.pmid}: {e}")
                continue

        if len(valid_studies) < self.min_studies:
            logger.warning(f"Insufficient valid studies: {len(valid_studies)}")
            return None

        # Convert to arrays
        logit_sens_array = np.array(logit_sens_list)
        logit_spec_array = np.array(logit_spec_list)
        var_sens_array = np.array(var_sens_list)
        var_spec_array = np.array(var_spec_list)

        # Fit REML models
        pooled_logit_sens, tau2_sens, se_sens = self.fit_reml_model(logit_sens_array, var_sens_array)
        pooled_logit_spec, tau2_spec, se_spec = self.fit_reml_model(logit_spec_array, var_spec_array)

        # Calculate I² statistics
        i2_sens = self.calculate_i2(logit_sens_array, var_sens_array, tau2_sens)
        i2_spec = self.calculate_i2(logit_spec_array, var_spec_array, tau2_spec)

        # Use average I² and tau²
        i2 = (i2_sens + i2_spec) / 2
        tau2 = (tau2_sens + tau2_spec) / 2

        # Convert to LR space
        lr_pos, lr_neg, ci95_lr_pos, ci95_lr_neg = self.convert_to_lr_space(
            pooled_logit_sens, pooled_logit_spec, se_sens**2, se_spec**2
        )

        # Calculate total sample size
        n_total = sum(study.n_case + study.n_ctrl for study in valid_studies)

        # Heterogeneity test (simplified)
        heterogeneity_p = 0.05 if i2 > 50 else 0.5  # Placeholder

        return MetaAnalysisResult(
            lr_pos=lr_pos,
            lr_neg=lr_neg,
            ci95_lr_pos=ci95_lr_pos,
            ci95_lr_neg=ci95_lr_neg,
            tau2=tau2,
            i2=i2,
            n_studies=len(valid_studies),
            n_total=n_total,
            method="REML",
            heterogeneity_p=heterogeneity_p
        )

    def create_meta_estimate(self, studies: List[StudyRow], quality_weights: Dict[str, float]) -> Optional[MetaEstimate]:
        """
        Create a MetaEstimate from studies

        Args:
            studies: List of StudyRow objects
            quality_weights: Weights by document type

        Returns:
            MetaEstimate or None if meta-analysis failed
        """

        if not studies:
            return None

        # Group studies by key characteristics
        first_study = studies[0]
        dx_code = first_study.diagnosis
        variable = first_study.variable
        directionality = first_study.directionality
        setting = first_study.setting

        # Run meta-analysis
        result = self.meta_analyze_studies(studies)

        if result is None:
            return None

        # Determine quality grade
        pub_types = []
        for study in studies:
            pub_types.extend(study.publication_types)

        quality_grade = self._determine_quality_grade(pub_types)
        doc_type_weight = quality_weights.get(quality_grade, 1.0)

        # Collect PMIDs
        pmids = [study.pmid for study in studies]

        return MetaEstimate(
            dx_code=dx_code,
            variable=variable,
            directionality=directionality,
            setting=setting,
            method=result.method,
            lr_pos=result.lr_pos,
            lr_neg=result.lr_neg,
            ci95_lr_pos=result.ci95_lr_pos,
            ci95_lr_neg=result.ci95_lr_neg,
            n_studies=result.n_studies,
            n_total=result.n_total,
            tau2=result.tau2,
            i2=result.i2,
            quality_grade=quality_grade,
            doc_type_weight=doc_type_weight,
            qa_status="pending"
        )

    def _determine_quality_grade(self, publication_types: List[str]) -> str:
        """Determine quality grade from publication types"""

        pub_types_lower = [pt.lower() for pt in publication_types]

        if any("meta-analysis" in pt for pt in pub_types_lower):
            return "meta_analysis"
        elif any("systematic review" in pt for pt in pub_types_lower):
            return "systematic_review"
        elif any("randomized controlled trial" in pt for pt in pub_types_lower):
            return "rct"
        elif any("cohort" in pt for pt in pub_types_lower):
            return "cohort"
        elif any("case-control" in pt for pt in pub_types_lower):
            return "case_control"
        elif any("case report" in pt for pt in pub_types_lower):
            return "case_report"
        else:
            return "other"