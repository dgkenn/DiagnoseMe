#!/usr/bin/env python3
"""
Get actual counts from real scraper data
"""

import os
import json
from collections import Counter, defaultdict
from open_ended_evidence_scraper import OpenEndedEvidenceScraper

def get_actual_counts_for_diagnosis(dx_code, max_articles=50):
    """Get actual counts for a specific diagnosis"""
    print(f"\n{'='*50}")
    print(f"ACTUAL COUNTS FOR: {dx_code.upper()}")
    print(f"{'='*50}")

    scraper = OpenEndedEvidenceScraper(
        api_key=os.getenv('NCBI_API_KEY'),
        email="actual.counts@research.local"
    )

    try:
        # Scrape actual articles
        articles = scraper.scrape_diagnosis(dx_code, max_articles)

        if not articles:
            print(f"No articles found for {dx_code}")
            return {}

        # Initialize counters
        counts = {
            'total_articles': len(articles),
            'articles_by_quality': Counter(),
            'articles_by_year': Counter(),
            'total_variables': 0,
            'variables_by_type': Counter(),
            'unique_variable_names': set(),
            'variables_with_thresholds': 0,
            'total_thresholds': 0,
            'threshold_examples': [],
            'total_performance_metrics': 0,
            'performance_by_measure': Counter(),
            'variables_with_performance': 0,
            'units_found': set(),
            'settings_found': set(),
            'time_windows_found': set(),
            'subgroups_found': set(),
            'directionality_counts': Counter(),
            'sample_variables_by_type': defaultdict(list),
            'pmc_oa_count': 0,
            'full_text_count': 0
        }

        # Process each article
        for article in articles:
            # Article-level counts
            counts['articles_by_quality'][article.quality_grade] += 1
            counts['articles_by_year'][article.year] += 1

            if article.is_pmc_oa:
                counts['pmc_oa_count'] += 1
            if article.full_text_xml:
                counts['full_text_count'] += 1

            # Variable-level counts
            counts['total_variables'] += len(article.variables)

            for var in article.variables:
                # Variable type counts
                counts['variables_by_type'][var.variable_type] += 1

                # Unique variable names
                clean_name = var.variable_name.replace('≥', '>=').replace('≤', '<=')
                counts['unique_variable_names'].add(clean_name.lower())

                # Sample variables by type (keep first 3)
                if len(counts['sample_variables_by_type'][var.variable_type]) < 3:
                    counts['sample_variables_by_type'][var.variable_type].append(clean_name)

                # Threshold analysis
                if var.thresholds:
                    counts['variables_with_thresholds'] += 1
                    counts['total_thresholds'] += len(var.thresholds)
                    # Add some threshold examples
                    for threshold in var.thresholds[:2]:  # First 2 thresholds
                        if len(counts['threshold_examples']) < 10:
                            clean_threshold = threshold.replace('≥', '>=').replace('≤', '<=')
                            counts['threshold_examples'].append(clean_threshold)

                # Units
                if var.units:
                    counts['units_found'].add(var.units)

                # Directionality
                if var.directionality:
                    counts['directionality_counts'][var.directionality] += 1

                # Performance metrics analysis
                if var.performance:
                    counts['variables_with_performance'] += 1
                    counts['total_performance_metrics'] += len(var.performance)

                    for perf in var.performance:
                        counts['performance_by_measure'][perf.measure] += 1

                        if perf.setting:
                            counts['settings_found'].add(perf.setting)
                        if perf.time_window:
                            counts['time_windows_found'].add(perf.time_window)
                        if perf.subgroup:
                            counts['subgroups_found'].add(perf.subgroup)

        # Convert sets to counts and lists for display
        counts['unique_variable_count'] = len(counts['unique_variable_names'])
        counts['unique_variable_names'] = list(counts['unique_variable_names'])[:10]  # Show first 10
        counts['units_found'] = list(counts['units_found'])
        counts['settings_found'] = list(counts['settings_found'])
        counts['time_windows_found'] = list(counts['time_windows_found'])
        counts['subgroups_found'] = list(counts['subgroups_found'])

        # Print results
        print(f"ARTICLES FOUND: {counts['total_articles']}")
        print(f"PMC Open Access: {counts['pmc_oa_count']}")
        print(f"Full Text Available: {counts['full_text_count']}")

        print(f"\nARTICLE QUALITY BREAKDOWN:")
        for quality, count in counts['articles_by_quality'].most_common():
            print(f"  {quality}: {count}")

        print(f"\nYEAR DISTRIBUTION:")
        for year, count in sorted(counts['articles_by_year'].items(), reverse=True):
            print(f"  {year}: {count}")

        print(f"\nVARIABLE ANALYSIS:")
        print(f"  Total variables extracted: {counts['total_variables']}")
        print(f"  Unique variable names: {counts['unique_variable_count']}")
        print(f"  Variables with thresholds: {counts['variables_with_thresholds']}")
        print(f"  Total thresholds found: {counts['total_thresholds']}")
        print(f"  Variables with performance data: {counts['variables_with_performance']}")
        print(f"  Total performance metrics: {counts['total_performance_metrics']}")

        print(f"\nVARIABLE TYPES (ACTUAL COUNTS):")
        for var_type, count in counts['variables_by_type'].most_common():
            samples = counts['sample_variables_by_type'][var_type]
            sample_text = f" (e.g., {', '.join(samples[:2])})" if samples else ""
            print(f"  {var_type}: {count}{sample_text}")

        print(f"\nPERFORMANCE METRICS (ACTUAL COUNTS):")
        for metric, count in counts['performance_by_measure'].most_common():
            print(f"  {metric}: {count}")

        if counts['units_found']:
            print(f"\nUNITS FOUND: {', '.join(counts['units_found'])}")

        if counts['settings_found']:
            print(f"\nSETTINGS FOUND: {', '.join(counts['settings_found'])}")

        if counts['time_windows_found']:
            print(f"\nTIME WINDOWS FOUND: {', '.join(counts['time_windows_found'])}")

        if counts['threshold_examples']:
            print(f"\nTHRESHOLD EXAMPLES: {', '.join(counts['threshold_examples'][:5])}")

        if counts['directionality_counts']:
            print(f"\nDIRECTIONALITY DISTRIBUTION:")
            for direction, count in counts['directionality_counts'].most_common():
                print(f"  {direction}: {count}")

        return counts

    except Exception as e:
        print(f"Error processing {dx_code}: {e}")
        return {}

def main():
    """Get actual counts for multiple diagnoses"""
    print("ACTUAL EVIDENCE SCRAPER COUNTS")
    print("=" * 60)

    # Test with a few diagnoses to get real data
    test_diagnoses = ['acs', 'pe', 'pneumonia', 'anxiety']
    all_counts = {}

    for dx_code in test_diagnoses:
        try:
            counts = get_actual_counts_for_diagnosis(dx_code, max_articles=30)
            if counts:
                all_counts[dx_code] = counts
        except Exception as e:
            print(f"Failed to process {dx_code}: {e}")

    # Summary across all diagnoses
    if all_counts:
        print(f"\n{'='*60}")
        print("CROSS-DIAGNOSIS ACTUAL TOTALS")
        print(f"{'='*60}")

        total_articles = sum(counts['total_articles'] for counts in all_counts.values())
        total_variables = sum(counts['total_variables'] for counts in all_counts.values())
        total_metrics = sum(counts['total_performance_metrics'] for counts in all_counts.values())

        print(f"Total Articles: {total_articles}")
        print(f"Total Variables: {total_variables}")
        print(f"Total Performance Metrics: {total_metrics}")

        # Combined variable types
        combined_var_types = Counter()
        combined_metrics = Counter()

        for counts in all_counts.values():
            combined_var_types.update(counts['variables_by_type'])
            combined_metrics.update(counts['performance_by_measure'])

        print(f"\nCOMBINED VARIABLE TYPES:")
        for var_type, count in combined_var_types.most_common():
            print(f"  {var_type}: {count}")

        print(f"\nCOMBINED PERFORMANCE METRICS:")
        for metric, count in combined_metrics.most_common():
            print(f"  {metric}: {count}")

        # Save results
        with open('actual_evidence_counts.json', 'w') as f:
            # Convert Counter objects to dicts for JSON serialization
            json_data = {}
            for dx, counts in all_counts.items():
                json_counts = dict(counts)
                # Convert Counter objects to regular dicts
                for key, value in json_counts.items():
                    if isinstance(value, Counter):
                        json_counts[key] = dict(value)
                json_data[dx] = json_counts

            json.dump(json_data, f, indent=2)

        print(f"\nActual counts saved to: actual_evidence_counts.json")

if __name__ == "__main__":
    main()