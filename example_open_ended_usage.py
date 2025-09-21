#!/usr/bin/env python3
"""
Example usage of the Open-ended Evidence Scraper

This script demonstrates how to use the scraper for unlimited variable extraction
across all 14 chest pain diagnoses.
"""

import os
from open_ended_evidence_scraper import OpenEndedEvidenceScraper

def example_comprehensive_acs_scraping():
    """Example: Comprehensive ACS evidence scraping with unlimited variables"""
    print("Example 1: Comprehensive ACS evidence scraping...")

    scraper = OpenEndedEvidenceScraper(
        api_key=os.getenv('NCBI_API_KEY'),
        email="your.email@institution.edu"
    )

    # Scrape ACS evidence with comprehensive variable extraction
    articles = scraper.scrape_diagnosis('acs', max_articles=100)

    print(f"Found {len(articles)} articles for ACS")

    # Analyze variable diversity
    all_variables = []
    for article in articles:
        all_variables.extend(article.variables)

    variable_types = {}
    unique_variables = set()
    performance_metrics = 0

    for var in all_variables:
        # Count by type
        var_type = var.variable_type
        if var_type not in variable_types:
            variable_types[var_type] = 0
        variable_types[var_type] += 1

        # Unique variable names
        unique_variables.add(var.variable_name.lower())

        # Count performance metrics
        performance_metrics += len(var.performance)

    print(f"\nVariable Analysis:")
    print(f"  Total variables extracted: {len(all_variables)}")
    print(f"  Unique variable names: {len(unique_variables)}")
    print(f"  Performance metrics found: {performance_metrics}")

    print(f"\nVariable types distribution:")
    for var_type, count in sorted(variable_types.items(), key=lambda x: x[1], reverse=True):
        print(f"    {var_type}: {count}")

    # Show examples of each variable type
    print(f"\nSample variables by type:")
    shown_types = set()
    for var in all_variables:
        if var.variable_type not in shown_types and len(shown_types) < 5:
            clean_name = var.variable_name.replace('≥', '>=').replace('≤', '<=')
            print(f"  {var.variable_type}: {clean_name}")
            if var.thresholds:
                print(f"    Thresholds: {var.thresholds[:2]}")  # Show first 2
            if var.performance:
                for perf in var.performance[:2]:  # Show first 2 metrics
                    print(f"    {perf.measure}: {perf.value}")
            shown_types.add(var.variable_type)

    return articles

def example_cross_diagnosis_analysis():
    """Example: Analyze variable patterns across multiple diagnoses"""
    print("\nExample 2: Cross-diagnosis variable analysis...")

    scraper = OpenEndedEvidenceScraper(
        api_key=os.getenv('NCBI_API_KEY'),
        email="your.email@institution.edu"
    )

    # Scrape multiple diagnoses for comparison
    diagnoses_to_compare = ['acs', 'pe', 'pneumonia']
    all_data = {}

    for dx in diagnoses_to_compare:
        print(f"  Scraping {dx}...")
        articles = scraper.scrape_diagnosis(dx, max_articles=50)
        all_data[dx] = articles

    # Analyze variable overlap
    print(f"\nVariable Analysis Across Diagnoses:")

    for dx, articles in all_data.items():
        variables = []
        for article in articles:
            variables.extend(article.variables)

        variable_names = set(var.variable_name.lower() for var in variables)
        lab_variables = [var for var in variables if var.variable_type == 'lab']
        risk_scores = [var for var in variables if var.variable_type == 'risk_score']

        print(f"\n{dx.upper()}:")
        print(f"  Articles: {len(articles)}")
        print(f"  Total variables: {len(variables)}")
        print(f"  Unique variables: {len(variable_names)}")
        print(f"  Lab variables: {len(lab_variables)}")
        print(f"  Risk scores: {len(risk_scores)}")

        # Show common lab variables for this diagnosis
        lab_names = [var.variable_name for var in lab_variables[:3]]
        if lab_names:
            print(f"  Common labs: {lab_names}")

        # Show risk scores
        score_names = [var.variable_name for var in risk_scores[:2]]
        if score_names:
            print(f"  Risk scores: {score_names}")

def example_performance_metrics_analysis():
    """Example: Focus on performance metrics extraction"""
    print("\nExample 3: Performance metrics analysis...")

    scraper = OpenEndedEvidenceScraper()

    # Scrape a diagnosis known for good performance data
    articles = scraper.scrape_diagnosis('pe', max_articles=75)

    # Collect all performance metrics
    all_metrics = []
    for article in articles:
        for var in article.variables:
            for perf in var.performance:
                all_metrics.append({
                    'variable': var.variable_name,
                    'variable_type': var.variable_type,
                    'measure': perf.measure,
                    'value': perf.value,
                    'ci_95': perf.ci_95,
                    'setting': perf.setting,
                    'time_window': perf.time_window,
                    'article_quality': article.quality_grade
                })

    print(f"Found {len(all_metrics)} performance metrics across {len(articles)} articles")

    # Analyze by measure type
    by_measure = {}
    for metric in all_metrics:
        measure = metric['measure']
        if measure not in by_measure:
            by_measure[measure] = []
        by_measure[measure].append(metric['value'])

    print(f"\nPerformance measures found:")
    for measure, values in sorted(by_measure.items()):
        valid_values = [v for v in values if v is not None]
        if valid_values:
            avg_val = sum(valid_values) / len(valid_values)
            print(f"  {measure}: {len(valid_values)} reports, avg = {avg_val:.3f}")

    # Show metrics by variable type
    by_var_type = {}
    for metric in all_metrics:
        var_type = metric['variable_type']
        if var_type not in by_var_type:
            by_var_type[var_type] = 0
        by_var_type[var_type] += 1

    print(f"\nMetrics by variable type:")
    for var_type, count in sorted(by_var_type.items(), key=lambda x: x[1], reverse=True):
        print(f"  {var_type}: {count} metrics")

def example_threshold_analysis():
    """Example: Analyze thresholds and cutoffs"""
    print("\nExample 4: Threshold and cutoff analysis...")

    scraper = OpenEndedEvidenceScraper()

    # Focus on a diagnosis with many threshold-based variables
    articles = scraper.scrape_diagnosis('acs', max_articles=60)

    # Collect all thresholds
    threshold_data = {}
    for article in articles:
        for var in article.variables:
            if var.thresholds:
                var_name = var.variable_canonical or var.variable_name.lower()
                if var_name not in threshold_data:
                    threshold_data[var_name] = []
                threshold_data[var_name].extend(var.thresholds)

    print(f"Found thresholds for {len(threshold_data)} variables")

    # Show most common thresholded variables
    print(f"\nVariables with most threshold reports:")
    sorted_vars = sorted(threshold_data.items(), key=lambda x: len(x[1]), reverse=True)

    for var_name, thresholds in sorted_vars[:5]:
        unique_thresholds = list(set(thresholds))
        print(f"  {var_name}: {len(thresholds)} reports")
        print(f"    Unique thresholds: {unique_thresholds[:3]}...")  # Show first 3

def main():
    """Run examples"""
    print("Open-ended Evidence Scraper - Usage Examples")
    print("=" * 60)

    try:
        # Example 1: Comprehensive single diagnosis
        example_comprehensive_acs_scraping()

        # Example 2: Cross-diagnosis comparison (smaller scale for demo)
        # example_cross_diagnosis_analysis()

        # Example 3: Performance metrics focus
        example_performance_metrics_analysis()

        # Example 4: Threshold analysis
        example_threshold_analysis()

        print("\n" + "=" * 60)
        print("Examples completed successfully!")

        print("\nKey Benefits of Open-ended Approach:")
        print("✓ Unlimited variable types (history, exam, lab, imaging, scores, etc.)")
        print("✓ Comprehensive performance metrics (sens/spec/PPV/NPV/LR/AUC/etc.)")
        print("✓ Automatic threshold and cutoff extraction")
        print("✓ Full-text mining for PMC Open Access articles")
        print("✓ Europe PMC integration for additional content")
        print("✓ Cross-diagnosis variable analysis capabilities")

        print("\nRecommended Usage:")
        print("1. Single diagnosis: python open_ended_evidence_scraper.py --diagnosis acs")
        print("2. All diagnoses: python open_ended_evidence_scraper.py")
        print("3. With analysis: python open_ended_evidence_scraper.py --analyze")
        print("4. Custom output: python open_ended_evidence_scraper.py --output my_evidence.json")

    except KeyboardInterrupt:
        print("\nExamples interrupted by user")
    except Exception as e:
        print(f"\nError in examples: {e}")

if __name__ == "__main__":
    main()