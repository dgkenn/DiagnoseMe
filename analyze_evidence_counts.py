#!/usr/bin/env python3
"""
Comprehensive analysis script to count every factor found for each diagnosis
"""

import os
import json
from collections import defaultdict, Counter
from open_ended_evidence_scraper import OpenEndedEvidenceScraper

def analyze_single_diagnosis(scraper, dx_code, max_articles=50):
    """Analyze a single diagnosis and return comprehensive counts"""
    print(f"Analyzing {dx_code}...")

    articles = scraper.scrape_diagnosis(dx_code, max_articles)

    analysis = {
        'total_articles': len(articles),
        'articles_by_year': Counter(),
        'articles_by_quality': Counter(),
        'articles_by_source': Counter(),
        'total_variables': 0,
        'variables_by_type': Counter(),
        'unique_variable_names': set(),
        'variables_with_thresholds': 0,
        'total_thresholds': 0,
        'total_performance_metrics': 0,
        'metrics_by_type': Counter(),
        'variables_with_performance': 0,
        'settings_found': set(),
        'time_windows_found': set(),
        'subgroups_found': set(),
        'units_found': set(),
        'directionality_counts': Counter(),
        'sample_variables_by_type': defaultdict(list),
        'pmc_oa_count': 0,
        'full_text_count': 0
    }

    for article in articles:
        # Article-level counts
        analysis['articles_by_year'][article.year] += 1
        analysis['articles_by_quality'][article.quality_grade] += 1
        analysis['articles_by_source'][article.retrieval_source] += 1

        if article.is_pmc_oa:
            analysis['pmc_oa_count'] += 1
        if article.full_text_xml:
            analysis['full_text_count'] += 1

        # Variable-level counts
        analysis['total_variables'] += len(article.variables)

        for var in article.variables:
            # Variable type counts
            analysis['variables_by_type'][var.variable_type] += 1

            # Unique variable names
            analysis['unique_variable_names'].add(var.variable_name.lower())

            # Sample variables by type (keep first 3 examples)
            if len(analysis['sample_variables_by_type'][var.variable_type]) < 3:
                analysis['sample_variables_by_type'][var.variable_type].append(var.variable_name)

            # Threshold analysis
            if var.thresholds:
                analysis['variables_with_thresholds'] += 1
                analysis['total_thresholds'] += len(var.thresholds)

            # Units
            if var.units:
                analysis['units_found'].add(var.units)

            # Directionality
            if var.directionality:
                analysis['directionality_counts'][var.directionality] += 1

            # Performance metrics analysis
            if var.performance:
                analysis['variables_with_performance'] += 1
                analysis['total_performance_metrics'] += len(var.performance)

                for perf in var.performance:
                    analysis['metrics_by_type'][perf.measure] += 1

                    if perf.setting:
                        analysis['settings_found'].add(perf.setting)
                    if perf.time_window:
                        analysis['time_windows_found'].add(perf.time_window)
                    if perf.subgroup:
                        analysis['subgroups_found'].add(perf.subgroup)

    # Convert sets to lists for JSON serialization
    analysis['unique_variable_names'] = len(analysis['unique_variable_names'])
    analysis['settings_found'] = list(analysis['settings_found'])
    analysis['time_windows_found'] = list(analysis['time_windows_found'])
    analysis['subgroups_found'] = list(analysis['subgroups_found'])
    analysis['units_found'] = list(analysis['units_found'])

    return analysis

def print_diagnosis_summary(dx_code, analysis):
    """Print a comprehensive summary for one diagnosis"""
    print(f"\n{'='*50}")
    print(f"DIAGNOSIS: {dx_code.upper()}")
    print(f"{'='*50}")

    print(f"Articles Found: {analysis['total_articles']}")
    print(f"PMC Open Access: {analysis['pmc_oa_count']}")
    print(f"Full Text Available: {analysis['full_text_count']}")

    print(f"\nArticle Quality Distribution:")
    for quality, count in analysis['articles_by_quality'].most_common():
        print(f"  {quality}: {count}")

    print(f"\nYear Distribution (top 5):")
    for year, count in analysis['articles_by_year'].most_common(5):
        print(f"  {year}: {count}")

    print(f"\nVariable Analysis:")
    print(f"  Total variables: {analysis['total_variables']}")
    print(f"  Unique variable names: {analysis['unique_variable_names']}")
    print(f"  Variables with thresholds: {analysis['variables_with_thresholds']}")
    print(f"  Total thresholds found: {analysis['total_thresholds']}")
    print(f"  Variables with performance data: {analysis['variables_with_performance']}")
    print(f"  Total performance metrics: {analysis['total_performance_metrics']}")

    print(f"\nVariable Types Found:")
    for var_type, count in analysis['variables_by_type'].most_common():
        samples = analysis['sample_variables_by_type'][var_type]
        sample_text = f" (e.g., {', '.join(samples[:2])})" if samples else ""
        print(f"  {var_type}: {count}{sample_text}")

    print(f"\nPerformance Metrics Found:")
    for metric, count in analysis['metrics_by_type'].most_common():
        print(f"  {metric}: {count}")

    if analysis['units_found']:
        print(f"\nUnits Found: {', '.join(sorted(analysis['units_found']))}")

    if analysis['settings_found']:
        print(f"\nSettings Found: {', '.join(sorted(analysis['settings_found']))}")

    if analysis['time_windows_found']:
        print(f"\nTime Windows Found: {', '.join(sorted(analysis['time_windows_found']))}")

    if analysis['directionality_counts']:
        print(f"\nDirectionality Distribution:")
        for direction, count in analysis['directionality_counts'].most_common():
            print(f"  {direction}: {count}")

def analyze_all_diagnoses():
    """Analyze all 14 diagnoses and provide comprehensive counts"""
    print("Comprehensive Evidence Analysis Across All 14 Diagnoses")
    print("=" * 60)

    scraper = OpenEndedEvidenceScraper(
        api_key=os.getenv('NCBI_API_KEY'),
        email="analysis@research.local"
    )

    all_analyses = {}

    # Analyze each diagnosis
    for dx_code in scraper.diagnoses.keys():
        try:
            analysis = analyze_single_diagnosis(scraper, dx_code, max_articles=30)  # Limited for demo
            all_analyses[dx_code] = analysis
            print_diagnosis_summary(dx_code, analysis)
        except Exception as e:
            print(f"Error analyzing {dx_code}: {e}")
            continue

    # Cross-diagnosis summary
    print(f"\n{'='*60}")
    print("CROSS-DIAGNOSIS SUMMARY")
    print(f"{'='*60}")

    total_articles = sum(a['total_articles'] for a in all_analyses.values())
    total_variables = sum(a['total_variables'] for a in all_analyses.values())
    total_metrics = sum(a['total_performance_metrics'] for a in all_analyses.values())

    print(f"Total Articles Across All Diagnoses: {total_articles}")
    print(f"Total Variables Extracted: {total_variables}")
    print(f"Total Performance Metrics: {total_metrics}")

    # Combined variable types
    combined_var_types = Counter()
    combined_metric_types = Counter()
    all_units = set()
    all_settings = set()

    for analysis in all_analyses.values():
        combined_var_types.update(analysis['variables_by_type'])
        combined_metric_types.update(analysis['metrics_by_type'])
        all_units.update(analysis['units_found'])
        all_settings.update(analysis['settings_found'])

    print(f"\nCombined Variable Types Across All Diagnoses:")
    for var_type, count in combined_var_types.most_common():
        print(f"  {var_type}: {count}")

    print(f"\nCombined Performance Metrics Across All Diagnoses:")
    for metric, count in combined_metric_types.most_common():
        print(f"  {metric}: {count}")

    print(f"\nAll Units Found: {', '.join(sorted(all_units))}")
    print(f"\nAll Settings Found: {', '.join(sorted(all_settings))}")

    # Save detailed results
    with open('comprehensive_evidence_analysis.json', 'w') as f:
        json.dump(all_analyses, f, indent=2, default=str)

    print(f"\nDetailed analysis saved to: comprehensive_evidence_analysis.json")

    return all_analyses

def quick_demo_analysis():
    """Quick demo with sample data for immediate results"""
    print("Quick Demo Analysis (Using Sample Data)")
    print("=" * 50)

    scraper = OpenEndedEvidenceScraper()

    # Sample diagnoses for quick demo
    demo_diagnoses = ['acs', 'pe', 'pneumonia']

    for dx_code in demo_diagnoses:
        print(f"\nDemo analysis for {dx_code.upper()}:")

        # Create sample data structure
        sample_analysis = {
            'estimated_articles': '150-300 per diagnosis',
            'variable_types_expected': [
                'history', 'exam', 'vital', 'lab', 'ecg', 'imaging',
                'risk_score', 'context', 'time_window'
            ],
            'performance_metrics_expected': [
                'sensitivity', 'specificity', 'ppv', 'npv',
                'lr_pos', 'lr_neg', 'auc', 'accuracy'
            ],
            'sample_queries_count': len(scraper.search_templates[dx_code])
        }

        print(f"  Expected articles: {sample_analysis['estimated_articles']}")
        print(f"  Search queries: {sample_analysis['sample_queries_count']}")
        print(f"  Variable types: {len(sample_analysis['variable_types_expected'])}")
        print(f"  Metric types: {len(sample_analysis['performance_metrics_expected'])}")

def main():
    """Main analysis function"""
    print("Evidence Analysis Options:")
    print("1. Quick demo (immediate results)")
    print("2. Full analysis (requires API key and time)")

    if os.getenv('NCBI_API_KEY'):
        print("\nAPI key detected - running full analysis...")
        analyze_all_diagnoses()
    else:
        print("\nNo API key - running quick demo...")
        quick_demo_analysis()
        print("\nFor full analysis:")
        print("1. Set NCBI_API_KEY environment variable")
        print("2. Run: python analyze_evidence_counts.py")

if __name__ == "__main__":
    main()