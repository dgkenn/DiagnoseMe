#!/usr/bin/env python3
"""
Example usage of the Chest Pain Evidence Scraper

This script demonstrates how to use the scraper for different scenarios:
1. Scrape a single diagnosis
2. Scrape all diagnoses
3. Process and analyze results
"""

import os
from chest_pain_evidence_scraper import ChestPainEvidenceScraper

def example_single_diagnosis():
    """Example: Scrape evidence for acute coronary syndrome only"""
    print("Example 1: Scraping ACS evidence...")

    # Initialize scraper with optional API key for higher rate limits
    scraper = ChestPainEvidenceScraper(
        api_key=os.getenv('NCBI_API_KEY'),  # Set this environment variable if you have one
        email="your.email@institution.edu"  # Replace with your email
    )

    # Scrape ACS evidence (limit to 50 articles for demonstration)
    articles = scraper.scrape_diagnosis('acs', max_articles=50)

    print(f"Found {len(articles)} articles for ACS")

    # Save results
    output_file = scraper.save_results("acs_evidence.json")
    print(f"Results saved to: {output_file}")

    # Show sample results
    if articles:
        print("\nSample high-quality articles:")
        for article in articles[:3]:
            if article.quality_grade in ['guideline', 'systematic_review', 'meta_analysis']:
                print(f"  - {article.title[:80]}...")
                print(f"    PMID: {article.pmid}, Year: {article.year}, Quality: {article.quality_grade}")
                print(f"    Features: {article.feature_candidates}")
                if article.diagnostic_performance:
                    print(f"    Metrics: {len(article.diagnostic_performance)} diagnostic measures")

    return articles

def example_all_diagnoses():
    """Example: Scrape evidence for all 14 diagnoses"""
    print("\nExample 2: Scraping all 14 diagnoses...")

    scraper = ChestPainEvidenceScraper(
        api_key=os.getenv('NCBI_API_KEY'),
        email="your.email@institution.edu"
    )

    # Scrape all diagnoses (limit to 20 articles per diagnosis for demo)
    articles = scraper.scrape_all_diagnoses(max_articles_per_dx=20)

    print(f"Found {len(articles)} total articles across all diagnoses")

    # Save comprehensive results
    output_file = scraper.save_results("all_chest_pain_evidence.json")
    print(f"Results saved to: {output_file}")

    # Generate summary report
    summary = scraper.generate_summary_report()
    print(f"\nSummary Report:")
    print(f"  Total articles: {summary['total_articles']}")
    print(f"  PMC Open Access: {summary['pmc_oa_articles']}")
    print(f"  Diagnostic metrics: {summary['diagnostic_performance_metrics']}")

    print(f"\nBy diagnosis:")
    for dx, count in summary['by_diagnosis'].items():
        print(f"    {dx}: {count} articles")

    print(f"\nBy quality grade:")
    for grade, count in summary['by_quality_grade'].items():
        print(f"    {grade}: {count} articles")

    return articles, summary

def example_analysis():
    """Example: Analyze diagnostic performance metrics"""
    print("\nExample 3: Analyzing diagnostic performance...")

    # This would typically load from saved JSON results
    scraper = ChestPainEvidenceScraper()

    # For demo, scrape a small set
    articles = scraper.scrape_diagnosis('pe', max_articles=30)

    # Analyze diagnostic performance metrics
    all_metrics = []
    for article in articles:
        for dp in article.diagnostic_performance:
            all_metrics.append({
                'pmid': article.pmid,
                'dx': article.dx_code,
                'feature': dp.feature_name,
                'measure': dp.measure,
                'value': dp.value,
                'quality': article.quality_grade
            })

    print(f"Found {len(all_metrics)} diagnostic performance metrics")

    # Group by measure type
    by_measure = {}
    for metric in all_metrics:
        measure = metric['measure']
        if measure not in by_measure:
            by_measure[measure] = []
        by_measure[measure].append(metric['value'])

    print("\nDiagnostic performance summary:")
    for measure, values in by_measure.items():
        if values:
            avg_value = sum(v for v in values if v is not None) / len([v for v in values if v is not None])
            print(f"  {measure}: {len(values)} reports, average {avg_value:.3f}")

def example_specific_features():
    """Example: Focus on specific diagnostic features"""
    print("\nExample 4: Focusing on specific features...")

    scraper = ChestPainEvidenceScraper()

    # Scrape costochondritis (often has fewer high-quality studies)
    articles = scraper.scrape_diagnosis('costochondritis', max_articles=40)

    print(f"Found {len(articles)} articles for costochondritis")

    # Analyze feature coverage
    feature_counts = {}
    for article in articles:
        for feature in article.feature_candidates:
            if feature not in feature_counts:
                feature_counts[feature] = 0
            feature_counts[feature] += 1

    print("\nFeature coverage:")
    for feature, count in sorted(feature_counts.items(), key=lambda x: x[1], reverse=True):
        print(f"  {feature}: {count} articles")

    # Find articles with the most comprehensive feature coverage
    if articles:
        best_article = max(articles, key=lambda a: len(a.feature_candidates))
        print(f"\nMost comprehensive article:")
        print(f"  PMID: {best_article.pmid}")
        print(f"  Title: {best_article.title}")
        print(f"  Features: {best_article.feature_candidates}")
        print(f"  Quality: {best_article.quality_grade}")

def main():
    """Run all examples"""
    print("Chest Pain Evidence Scraper - Usage Examples")
    print("=" * 50)

    try:
        # Example 1: Single diagnosis
        example_single_diagnosis()

        # Example 2: All diagnoses (commented out for demo - would take longer)
        # example_all_diagnoses()

        # Example 3: Performance analysis
        example_analysis()

        # Example 4: Feature-specific analysis
        example_specific_features()

        print("\n" + "=" * 50)
        print("Examples completed successfully!")
        print("\nTo use with your own API key:")
        print("1. Get an NCBI API key from: https://www.ncbi.nlm.nih.gov/account/settings/")
        print("2. Set environment variable: set NCBI_API_KEY=your_key_here")
        print("3. Replace email with your institutional email")
        print("4. Run: python chest_pain_evidence_scraper.py --api-key YOUR_KEY")

    except KeyboardInterrupt:
        print("\nExamples interrupted by user")
    except Exception as e:
        print(f"\nError in examples: {e}")

if __name__ == "__main__":
    main()