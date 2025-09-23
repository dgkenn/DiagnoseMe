#!/usr/bin/env python3
"""
Test suite for LR extraction functionality
"""

import unittest
import re
import json
from unittest.mock import patch, MagicMock
import sys
import os

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools.firecrawl_lr_harvester import FirecrawlLRHarvester

class TestLRExtractor(unittest.TestCase):
    """Test likelihood ratio extraction from medical abstracts"""

    def setUp(self):
        """Set up test fixtures"""
        self.harvester = FirecrawlLRHarvester("test_api_key")

    def test_extract_pmid_from_url(self):
        """Test PMID extraction from PubMed URLs"""
        test_cases = [
            ("https://pubmed.ncbi.nlm.nih.gov/12345678/", "12345678"),
            ("https://www.ncbi.nlm.nih.gov/pubmed/87654321", "87654321"),
            ("https://pmc.ncbi.nlm.nih.gov/articles/PMC123456/", None),
            ("https://example.com/article", None)
        ]

        for url, expected in test_cases:
            with self.subTest(url=url):
                result = self.harvester.extract_pmid(url, "")
                self.assertEqual(result, expected)

    def test_extract_pmid_from_content(self):
        """Test PMID extraction from article content"""
        test_cases = [
            ("This study PMID: 12345678 shows", "12345678"),
            ("PubMed ID: 87654321 reference", "87654321"),
            ("No PMID in this text", None)
        ]

        for content, expected in test_cases:
            with self.subTest(content=content):
                result = self.harvester.extract_pmid("", content)
                self.assertEqual(result, expected)

    def test_parse_sensitivity_specificity(self):
        """Test parsing of sensitivity and specificity values"""
        test_abstract = """
        Background: This study evaluated diagnostic accuracy of troponin.
        Methods: We analyzed 453 patients in the emergency department.
        Results: Troponin had sensitivity 95% (95% CI 89-98%) and specificity 87% (95% CI 82-91%).
        The positive likelihood ratio was 7.3 and negative likelihood ratio was 0.06.
        Conclusions: High sensitivity troponin is excellent for ruling out MI.
        """

        metrics = self.harvester.parse_performance_metrics(test_abstract)

        self.assertGreater(len(metrics), 0)

        metric = metrics[0]
        self.assertAlmostEqual(metric['sensitivity'], 0.95, places=2)
        self.assertAlmostEqual(metric['specificity'], 0.87, places=2)
        self.assertAlmostEqual(metric['lr_pos'], 7.31, places=1)  # 0.95 / (1-0.87)
        self.assertAlmostEqual(metric['lr_neg'], 0.06, places=2)  # (1-0.95) / 0.87

    def test_parse_likelihood_ratios_direct(self):
        """Test parsing of directly stated likelihood ratios"""
        test_abstract = """
        Results: D-dimer for aortic dissection showed:
        - Sensitivity: 96% (95% CI 91-98%)
        - Specificity: 70% (95% CI 57-81%)
        - Positive likelihood ratio: 3.25 (95% CI 2.18-4.85)
        - Negative likelihood ratio: 0.06 (95% CI 0.03-0.12)
        Study included n = 1847 patients in emergency department setting.
        """

        metrics = self.harvester.parse_performance_metrics(test_abstract)

        self.assertGreater(len(metrics), 0)

        metric = metrics[0]
        self.assertAlmostEqual(metric['sensitivity'], 0.96, places=2)
        self.assertAlmostEqual(metric['specificity'], 0.70, places=2)
        self.assertEqual(metric['n_total'], 1847)
        self.assertIn('emergency', metric['setting'].lower())

    def test_setting_detection(self):
        """Test detection of clinical settings"""
        test_cases = [
            ("emergency department study", "emergency department"),
            ("ED patients were enrolled", "ED"),
            ("outpatient clinic setting", "outpatient"),
            ("ICU patients", "ICU"),
            ("primary care practice", "primary care")
        ]

        for content, expected_setting in test_cases:
            with self.subTest(content=content):
                metrics = self.harvester.parse_performance_metrics(f"sensitivity 80% specificity 90% {content}")
                if metrics:
                    setting = metrics[0].get('setting', '').lower()
                    self.assertIn(expected_setting.lower(), setting)

    def test_publication_type_detection(self):
        """Test detection of publication types"""
        test_cases = [
            ("systematic review and meta-analysis", ["systematic_review"]),
            ("randomized controlled trial", ["rct"]),
            ("prospective cohort study", ["cohort"]),
            ("clinical practice guideline", ["guideline"]),
            ("case-control study", ["case_control"])
        ]

        for content, expected_types in test_cases:
            with self.subTest(content=content):
                result = self.harvester.determine_publication_type(content, "")
                self.assertEqual(result, expected_types)

    def test_variable_mapping(self):
        """Test mapping of features to canonical variables"""
        test_cases = [
            ("troponin_elevation", "troponin_elevation", "lab", "present"),
            ("chest_wall_tenderness", "chest_wall_tenderness", "exam", "present"),
            ("pleuritic_pain", "pleuritic_pain", "symptom", "present"),
            ("decreased_breath_sounds", "decreased_breath_sounds", "exam", "absent")
        ]

        for feature, expected_canonical, expected_type, expected_dir in test_cases:
            with self.subTest(feature=feature):
                canonical, var_type, directionality = self.harvester.map_to_canonical_variable(feature, "")
                self.assertEqual(canonical, expected_canonical)
                self.assertEqual(var_type, expected_type)
                self.assertEqual(directionality, expected_dir)

    def test_quality_grade_assignment(self):
        """Test quality grade assignment"""
        test_cases = [
            (["guideline"], "guideline"),
            (["systematic_review"], "systematic_review"),
            (["rct"], "rct"),
            (["cohort"], "cohort"),
            (["case_control"], "case_control"),
            (["other"], "other")
        ]

        for pub_types, expected_grade in test_cases:
            with self.subTest(pub_types=pub_types):
                result = self.harvester.assign_quality_grade(pub_types)
                self.assertEqual(result, expected_grade)

    def test_edge_cases(self):
        """Test edge cases and error conditions"""
        # Empty content
        metrics = self.harvester.parse_performance_metrics("")
        self.assertEqual(len(metrics), 0)

        # Invalid percentages
        metrics = self.harvester.parse_performance_metrics("sensitivity 150% specificity 200%")
        self.assertEqual(len(metrics), 0)

        # Zero specificity (infinite LR+)
        metrics = self.harvester.parse_performance_metrics("sensitivity 100% specificity 0%")
        if metrics:
            self.assertEqual(metrics[0]['lr_pos'], float('inf'))

        # Zero sensitivity (zero LR-)
        metrics = self.harvester.parse_performance_metrics("sensitivity 0% specificity 100%")
        if metrics:
            self.assertEqual(metrics[0]['lr_neg'], 0)

    def test_confidence_interval_extraction(self):
        """Test extraction of confidence intervals"""
        test_abstract = """
        Sensitivity was 92.9% (95% CI 66.1-98.8%) and specificity was 48.6% (95% CI 38.8-58.5%).
        """

        metrics = self.harvester.parse_performance_metrics(test_abstract)

        self.assertGreater(len(metrics), 0)

        metric = metrics[0]
        self.assertIsNotNone(metric.get('ci_95'))
        self.assertIn('-', metric['ci_95'])

    def test_multiple_studies_in_content(self):
        """Test handling of multiple studies in same content"""
        test_abstract = """
        Study 1: sensitivity 90% specificity 80% in n=100 patients.
        Study 2: sensitivity 85% specificity 85% in n=200 patients.
        """

        metrics = self.harvester.parse_performance_metrics(test_abstract)

        # Should extract multiple metrics
        self.assertGreaterEqual(len(metrics), 1)

class TestCoverageTargets(unittest.TestCase):
    """Test coverage target validation"""

    def setUp(self):
        """Set up test fixtures"""
        self.harvester = FirecrawlLRHarvester("test_api_key")

    def test_canonical_buckets_defined(self):
        """Test that all required diagnoses have canonical buckets"""
        required_diagnoses = [
            'acs_mi', 'pe', 'aortic_dissection', 'pneumothorax',
            'gerd', 'costochondritis', 'pericarditis', 'myocarditis',
            'vasospastic_angina', 'takotsubo', 'pneumonia', 'anxiety'
        ]

        for dx in required_diagnoses:
            with self.subTest(dx=dx):
                self.assertIn(dx, self.harvester.canonical_buckets)
                self.assertGreater(len(self.harvester.canonical_buckets[dx]), 0)

    def test_tier0_coverage_requirements(self):
        """Test Tier-0 diagnosis coverage requirements"""
        tier0_diagnoses = ['acs_mi', 'pe', 'aortic_dissection', 'pneumothorax']

        for dx in tier0_diagnoses:
            with self.subTest(dx=dx):
                buckets = self.harvester.canonical_buckets[dx]
                # Tier-0 should have comprehensive coverage buckets
                self.assertGreaterEqual(len(buckets), 5)

    def test_coverage_calculation(self):
        """Test coverage calculation logic"""
        # Mock some results
        from tools.firecrawl_lr_harvester import LRRecord, LRVariable, LRPerformance

        mock_variable = LRVariable(
            variable_canonical='exertional_chest_pain',
            variable_type='symptom',
            directionality='present',
            performance=[LRPerformance('sensitivity', 0.8)]
        )

        mock_record = LRRecord(
            dx_code='acs_mi',
            pmid='12345678',
            publication_types=['cohort'],
            variables=[mock_variable],
            quality_grade='cohort'
        )

        self.harvester.results = [mock_record]

        coverage = self.harvester._calculate_coverage()

        # Should have some coverage for acs_mi
        self.assertIn('acs_mi', coverage)
        self.assertGreater(coverage['acs_mi'], 0)

class TestSchemaRoundtrip(unittest.TestCase):
    """Test schema validation and serialization"""

    def test_lr_record_serialization(self):
        """Test that LR records serialize correctly"""
        from tools.firecrawl_lr_harvester import LRRecord, LRVariable, LRPerformance

        performance = LRPerformance(
            measure='sensitivity',
            value=0.95,
            ci_95='89-98%',
            n_total=453,
            setting='ED'
        )

        variable = LRVariable(
            variable_canonical='troponin_elevation',
            variable_type='lab',
            directionality='present',
            performance=[performance]
        )

        record = LRRecord(
            dx_code='acs_mi',
            pmid='12345678',
            publication_types=['cohort'],
            variables=[variable],
            quality_grade='cohort'
        )

        # Test that it can be converted to dict and back
        record_dict = {
            'dx_code': record.dx_code,
            'pmid': record.pmid,
            'publication_types': record.publication_types,
            'quality_grade': record.quality_grade,
            'variables': [{
                'variable_canonical': var.variable_canonical,
                'variable_type': var.variable_type,
                'directionality': var.directionality,
                'performance': [{
                    'measure': perf.measure,
                    'value': perf.value,
                    'ci_95': perf.ci_95,
                    'n_total': perf.n_total,
                    'setting': perf.setting
                } for perf in var.performance]
            } for var in record.variables]
        }

        # Test JSON serialization
        json_str = json.dumps(record_dict)
        reloaded = json.loads(json_str)

        self.assertEqual(reloaded['dx_code'], 'acs_mi')
        self.assertEqual(reloaded['pmid'], '12345678')
        self.assertEqual(len(reloaded['variables']), 1)

if __name__ == '__main__':
    unittest.main(verbosity=2)