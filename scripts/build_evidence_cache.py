#!/usr/bin/env python3
"""
Build Evidence Cache for DiagnoseME
Scrapes PubMed, runs meta-analysis, creates LR cache
"""

import sys
import os
import argparse
import logging
import json
from pathlib import Path
from typing import List, Dict, Any
import pandas as pd

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.evidence.ingest.pubmed_scraper import PubMedScraper, build_chest_pain_queries
from src.evidence.meta.meta_analyzer import MetaAnalyzer
from src.evidence.meta.study_models import StudyRow, MetaEstimate, LRRecord
from src.evidence.normalize.variable_map import VariableMapper
from src.evidence.normalize.disease_map import DiseaseMapper
from src.evidence.meta.quality_weights import QualityWeights

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def setup_output_directories():
    """Create output directories"""
    dirs = [
        "artifacts",
        "artifacts/evidence",
        "artifacts/reports",
        "artifacts/portability"
    ]

    for dir_path in dirs:
        Path(dir_path).mkdir(parents=True, exist_ok=True)

def scrape_evidence(api_key: str = None, min_year: int = 1990) -> List[StudyRow]:
    """Scrape evidence from PubMed"""

    logger.info("Starting PubMed evidence scraping...")

    scraper = PubMedScraper(api_key=api_key)
    queries = build_chest_pain_queries()

    all_studies = []

    for query in queries:
        query.min_year = min_year
        query.max_results = 50  # Limit for demo

        logger.info(f"Scraping evidence for {query.diagnosis}")

        try:
            studies = scraper.scrape_diagnosis_evidence(query)
            all_studies.extend(studies)

            logger.info(f"Found {len(studies)} studies for {query.diagnosis}")

        except Exception as e:
            logger.error(f"Failed to scrape {query.diagnosis}: {e}")

    logger.info(f"Total studies scraped: {len(all_studies)}")
    return all_studies

def run_meta_analysis(studies: List[StudyRow]) -> List[MetaEstimate]:
    """Run meta-analysis on studies"""

    logger.info("Running meta-analysis...")

    analyzer = MetaAnalyzer()
    quality_weights = QualityWeights()

    # Group studies by diagnosis-variable pairs
    study_groups = {}

    for study in studies:
        key = (study.diagnosis, study.variable, study.directionality, study.setting)

        if key not in study_groups:
            study_groups[key] = []

        study_groups[key].append(study)

    # Run meta-analysis on each group
    meta_estimates = []

    for key, study_group in study_groups.items():
        if len(study_group) < 2:
            continue

        logger.info(f"Meta-analyzing {key[0]} - {key[1]}: {len(study_group)} studies")

        try:
            weights = quality_weights.get_weights()
            estimate = analyzer.create_meta_estimate(study_group, weights)

            if estimate:
                meta_estimates.append(estimate)

        except Exception as e:
            logger.error(f"Meta-analysis failed for {key}: {e}")

    logger.info(f"Generated {len(meta_estimates)} meta-estimates")
    return meta_estimates

def create_lr_cache(meta_estimates: List[MetaEstimate]) -> Dict[str, Any]:
    """Create LR cache from meta-estimates"""

    logger.info("Creating LR cache...")

    lr_records = []

    for estimate in meta_estimates:
        # Convert to LRRecord format
        lr_record = LRRecord(
            dx_code=estimate.dx_code,
            variable_canonical=estimate.variable,
            variable_type="history",  # Default type
            directionality=estimate.directionality,
            performance=[{
                "lr_pos": estimate.lr_pos,
                "lr_neg": estimate.lr_neg,
                "ci95_lr_pos": list(estimate.ci95_lr_pos),
                "ci95_lr_neg": list(estimate.ci95_lr_neg),
                "n_studies": estimate.n_studies,
                "n_total": estimate.n_total,
                "tau2": estimate.tau2,
                "i2": estimate.i2
            }],
            setting=estimate.setting,
            subgroup=estimate.subgroup,
            pmids=[],  # Would be extracted from studies
            quality_grade=estimate.quality_grade,
            cache_version="v1.0",
            source="meta",
            qa_status=estimate.qa_status,
            correlation_bucket="default"
        )

        lr_records.append(lr_record)

    # Create cache structure
    cache = {
        "version": "1.0",
        "created_date": pd.Timestamp.now().isoformat(),
        "complaint": "chest_pain",
        "age_group": "adult",
        "total_records": len(lr_records),
        "records": [record.dict() for record in lr_records]
    }

    return cache

def generate_coverage_report(lr_cache: Dict[str, Any]) -> Dict[str, Any]:
    """Generate coverage report"""

    logger.info("Generating coverage report...")

    # Target diagnoses for chest pain
    target_diagnoses = [
        "acs_mi", "pe", "aortic_dissection", "costochondritis",
        "gerd", "pericarditis", "anxiety", "pneumothorax"
    ]

    coverage = {}

    for dx in target_diagnoses:
        dx_records = [r for r in lr_cache["records"] if r["dx_code"] == dx]

        # Calculate coverage metrics
        variables_covered = len(set(r["variable_canonical"] for r in dx_records))

        # Estimate total variables needed (rough estimate)
        total_needed = {
            "acs_mi": 25, "pe": 20, "aortic_dissection": 15,
            "costochondritis": 10, "gerd": 12, "pericarditis": 10,
            "anxiety": 8, "pneumothorax": 8
        }.get(dx, 15)

        coverage_pct = min(1.0, variables_covered / total_needed)

        coverage[dx] = {
            "variables_covered": variables_covered,
            "estimated_total_needed": total_needed,
            "coverage_pct": coverage_pct,
            "records": len(dx_records)
        }

    # Overall summary
    report = {
        "total_diagnoses": len(target_diagnoses),
        "total_records": lr_cache["total_records"],
        "by_diagnosis": coverage,
        "overall_coverage": sum(c["coverage_pct"] for c in coverage.values()) / len(coverage),
        "high_coverage_diagnoses": [dx for dx, c in coverage.items() if c["coverage_pct"] >= 0.8],
        "low_coverage_diagnoses": [dx for dx, c in coverage.items() if c["coverage_pct"] < 0.6]
    }

    return report

def save_artifacts(lr_cache: Dict[str, Any], coverage_report: Dict[str, Any]):
    """Save artifacts to disk"""

    logger.info("Saving artifacts...")

    # Save LR cache as JSON
    with open("artifacts/evidence/lr_cache.json", 'w') as f:
        json.dump(lr_cache, f, indent=2)

    # Save LR cache as Parquet
    df = pd.DataFrame(lr_cache["records"])
    df.to_parquet("artifacts/evidence/lr_cache.parquet", index=False)

    # Save coverage report
    with open("artifacts/reports/coverage_report.json", 'w') as f:
        json.dump(coverage_report, f, indent=2)

    logger.info("Artifacts saved successfully")

def main():
    """Main execution"""

    parser = argparse.ArgumentParser(description="Build DiagnoseME Evidence Cache")
    parser.add_argument("--sources", nargs="+", default=["pubmed"],
                       help="Evidence sources to use")
    parser.add_argument("--min_year", type=int, default=1990,
                       help="Minimum publication year")
    parser.add_argument("--val_split", default="seed123",
                       help="Validation split seed")
    parser.add_argument("--adults_only", type=bool, default=True,
                       help="Adults only flag")
    parser.add_argument("--complaint", default="chest_pain",
                       help="Complaint type")
    parser.add_argument("--api_key", help="PubMed API key")
    parser.add_argument("--dry_run", action="store_true",
                       help="Dry run mode")

    args = parser.parse_args()

    # Validate arguments
    if not args.adults_only:
        logger.error("Only adults_only=True is supported")
        return 1

    if args.complaint != "chest_pain":
        logger.error("Only chest_pain complaint is currently supported")
        return 1

    # Setup
    setup_output_directories()

    if args.dry_run:
        logger.info("DRY RUN MODE - generating minimal artifacts")

        # Generate minimal artifacts for dry run
        minimal_cache = {
            "version": "1.0",
            "created_date": pd.Timestamp.now().isoformat(),
            "complaint": args.complaint,
            "dry_run": True,
            "total_records": 0,
            "records": []
        }

        minimal_coverage = {
            "dry_run": True,
            "total_diagnoses": 8,
            "total_records": 0,
            "overall_coverage": 0.0
        }

        save_artifacts(minimal_cache, minimal_coverage)
        return 0

    try:
        # Step 1: Scrape evidence
        if "pubmed" in args.sources:
            studies = scrape_evidence(api_key=args.api_key, min_year=args.min_year)
        else:
            studies = []

        # Step 2: Run meta-analysis
        if studies:
            meta_estimates = run_meta_analysis(studies)
        else:
            meta_estimates = []

        # Step 3: Create LR cache
        lr_cache = create_lr_cache(meta_estimates)

        # Step 4: Generate coverage report
        coverage_report = generate_coverage_report(lr_cache)

        # Step 5: Save artifacts
        save_artifacts(lr_cache, coverage_report)

        # Summary
        logger.info(f"Evidence cache build complete:")
        logger.info(f"  Total studies: {len(studies)}")
        logger.info(f"  Meta-estimates: {len(meta_estimates)}")
        logger.info(f"  LR records: {lr_cache['total_records']}")
        logger.info(f"  Overall coverage: {coverage_report['overall_coverage']:.2%}")

        return 0

    except Exception as e:
        logger.error(f"Evidence cache build failed: {e}")
        return 1

if __name__ == "__main__":
    sys.exit(main())