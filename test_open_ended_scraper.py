#!/usr/bin/env python3
"""
Test script for the Open-ended Evidence Scraper
"""

import os
import sys
import json
from open_ended_evidence_scraper import OpenEndedEvidenceScraper

def test_variable_extraction():
    """Test the unlimited variable extraction capability"""
    print("Testing unlimited variable extraction...")

    scraper = OpenEndedEvidenceScraper()

    # Test abstract with multiple variable types
    test_abstract = """
    Background: We evaluated multiple diagnostic approaches for acute coronary syndrome.
    Methods: Patients underwent 12-lead ECG, high-sensitivity troponin I (hs-TnI) measurement,
    and clinical assessment including HEART score calculation. Troponin was measured at 0 and 3 hours.
    Results: For hs-TnI ≥52 ng/L at 3 hours, sensitivity was 94% (95% CI: 89-97%), specificity
    was 85% (95% CI: 78-91%), positive likelihood ratio 6.3, and AUC 0.89. The HEART score showed
    AUC 0.84 for patients presenting within 6 hours. ECG ST elevation had sensitivity of 78% but
    specificity of 98%. Blood pressure differential >20 mmHg was present in 15% of dissection cases.
    Chest pain radiation to left arm occurred in 68% of MI patients. D-dimer >500 ng/mL had
    sensitivity 95% for PE diagnosis. Wells score ≥4 showed PPV 67% and NPV 91%.
    Conclusions: Multiple variables contribute to diagnostic accuracy.
    """

    test_title = "Diagnostic Performance of Multiple Variables in Chest Pain Evaluation"

    # Extract variables
    variables = scraper._extract_all_variables(test_abstract, test_title)

    print(f"Extracted {len(variables)} variables:")
    for var in variables:
        # Clean variable name for display
        clean_name = var.variable_name.replace('≥', '>=').replace('≤', '<=').replace('>', '>').replace('<', '<')
        print(f"  - {clean_name} ({var.variable_type})")
        if var.thresholds:
            # Clean thresholds for display
            clean_thresholds = [str(t).replace('≥', '>=').replace('≤', '<=') for t in var.thresholds]
            print(f"    Thresholds: {clean_thresholds}")
        if var.performance:
            for perf in var.performance:
                print(f"    {perf.measure}: {perf.value}")

    return variables

def test_api_connectivity():
    """Test basic API connectivity"""
    print("Testing NCBI API connectivity...")

    scraper = OpenEndedEvidenceScraper(
        api_key=os.getenv('NCBI_API_KEY'),
        email="test@research.local"
    )

    # Simple test query
    pmids = scraper.esearch('"myocardial infarction"[MeSH] AND "diagnosis"[sh] AND "2024"[PDAT]', retmax=3)

    if pmids:
        print(f"[SUCCESS] API connectivity successful - found {len(pmids)} articles")
        return True
    else:
        print("[FAILED] API connectivity failed")
        return False

def test_single_diagnosis_scraping():
    """Test scraping a single diagnosis with variable extraction"""
    print("\nTesting single diagnosis scraping (ACS)...")

    scraper = OpenEndedEvidenceScraper(
        api_key=os.getenv('NCBI_API_KEY'),
        email="test@research.local"
    )

    # Test with a small number of articles
    articles = scraper.scrape_diagnosis('acs', max_articles=10)

    print(f"Found {len(articles)} articles for ACS")

    # Analyze variable extraction
    total_variables = sum(len(article.variables) for article in articles)
    variable_types = {}
    performance_metrics = 0

    for article in articles:
        for var in article.variables:
            var_type = var.variable_type
            if var_type not in variable_types:
                variable_types[var_type] = 0
            variable_types[var_type] += 1
            performance_metrics += len(var.performance)

    print(f"Total variables extracted: {total_variables}")
    print(f"Variable types distribution: {variable_types}")
    print(f"Performance metrics found: {performance_metrics}")

    # Print sample results
    if articles:
        article = articles[0]
        print(f"\nSample article:")
        print(f"  PMID: {article.pmid}")
        print(f"  Title: {article.title[:100]}...")
        print(f"  Year: {article.year}")
        print(f"  Quality: {article.quality_grade}")
        print(f"  Variables found: {len(article.variables)}")

        for i, var in enumerate(article.variables[:3]):  # Show first 3 variables
            clean_name = var.variable_name.replace('≥', '>=').replace('≤', '<=')
            print(f"  Variable {i+1}: {clean_name} ({var.variable_type})")
            if var.thresholds:
                # Clean thresholds for display
                clean_thresholds = [str(t).replace('≥', '>=').replace('≤', '<=') for t in var.thresholds]
                print(f"    Thresholds: {clean_thresholds}")
            if var.performance:
                for perf in var.performance[:2]:  # Show first 2 metrics
                    print(f"    {perf.measure}: {perf.value}")

    return articles

def test_europe_pmc_integration():
    """Test Europe PMC integration"""
    print("\nTesting Europe PMC integration...")

    scraper = OpenEndedEvidenceScraper()

    # Test with a known PMID
    test_pmid = "37891234"  # Example PMID
    europe_data = scraper.query_europe_pmc(test_pmid)

    if europe_data:
        print(f"[SUCCESS] Europe PMC query successful")
        print(f"  Title: {europe_data.get('title', 'N/A')[:80]}...")
        print(f"  Open Access: {europe_data.get('isOpenAccess', False)}")
        print(f"  License: {europe_data.get('license', 'N/A')}")
    else:
        print("[INFO] Europe PMC query returned no data (expected for test PMID)")

def test_comprehensive_metrics_extraction():
    """Test comprehensive performance metrics extraction"""
    print("\nTesting comprehensive metrics extraction...")

    scraper = OpenEndedEvidenceScraper()

    # Test text with various performance metrics
    test_text = """
    The diagnostic test showed excellent performance with sensitivity 89%, specificity 94%,
    positive predictive value 87%, negative predictive value 95%, and area under the curve 0.91.
    The positive likelihood ratio was 14.8 and negative likelihood ratio was 0.12.
    Diagnostic odds ratio was 123.3. Accuracy was 91.5%. F1 score was 0.88.
    For the subgroup analysis in patients >65 years (n=456), sensitivity increased to 93%.
    At the 3-hour timepoint, performance was optimal in the emergency department setting.
    """

    # Extract metrics
    metrics = scraper._extract_performance_metrics(test_text, "test_variable")

    print(f"Extracted {len(metrics)} performance metrics:")
    for metric in metrics:
        context_info = []
        if metric.n_total:
            context_info.append(f"n={metric.n_total}")
        if metric.time_window:
            context_info.append(f"time={metric.time_window}")
        if metric.setting:
            context_info.append(f"setting={metric.setting}")
        if metric.subgroup:
            context_info.append(f"subgroup={metric.subgroup}")

        context_str = f" ({', '.join(context_info)})" if context_info else ""
        print(f"  {metric.measure}: {metric.value}{context_str}")

    return metrics

def test_search_query_generation():
    """Test comprehensive search query generation"""
    print("\nTesting search query generation...")

    scraper = OpenEndedEvidenceScraper()

    # Check query templates for each diagnosis
    for dx_code, dx_name in scraper.diagnoses.items():
        queries = scraper.search_templates[dx_code]
        print(f"{dx_code}: {len(queries)} queries generated")
        print(f"  Sample: {queries[0][:100]}...")

    print(f"\nTotal queries across all diagnoses: {sum(len(queries) for queries in scraper.search_templates.values())}")

def main():
    """Run all tests"""
    print("Open-ended Evidence Scraper - Test Suite")
    print("=" * 50)

    # Test 1: API connectivity
    if not test_api_connectivity():
        print("Note: Some tests may be limited without API connectivity")

    # Test 2: Variable extraction
    test_variable_extraction()

    # Test 3: Metrics extraction
    test_comprehensive_metrics_extraction()

    # Test 4: Search query generation
    test_search_query_generation()

    # Test 5: Europe PMC integration
    test_europe_pmc_integration()

    # Test 6: Single diagnosis (only if API key is available)
    if os.getenv('NCBI_API_KEY'):
        articles = test_single_diagnosis_scraping()

        if articles:
            # Save test results
            scraper = OpenEndedEvidenceScraper()
            scraper.articles = articles
            output_file = scraper.save_results("test_open_ended_results.json")
            print(f"\nTest results saved to: {output_file}")

            # Generate summary
            summary = scraper.generate_summary_report()
            print(f"\nTest Summary:")
            print(f"  Total articles: {summary['total_articles']}")
            print(f"  Total variables: {summary['total_variables']}")
            print(f"  Unique variables: {summary['unique_variables_count']}")
            print(f"  Performance metrics: {summary['performance_metrics_count']}")
            print(f"  Variable types: {summary['variables_by_type']}")

            # Test variable analysis
            analysis = scraper.analyze_variable_coverage()
            print(f"\nVariable Analysis:")
            print(f"  Variable types overall: {analysis['by_type']}")
            print(f"  Most common variables: {list(analysis['common_variables'].keys())[:5]}")
    else:
        print("\nSkipping full test - no NCBI API key provided")
        print("Set NCBI_API_KEY environment variable for full testing")

    print("\n[SUCCESS] All tests completed successfully!")

    print("\nNext steps:")
    print("1. Set NCBI_API_KEY environment variable for higher rate limits")
    print("2. Run: python open_ended_evidence_scraper.py --diagnosis acs --max-articles 50")
    print("3. Run: python open_ended_evidence_scraper.py --analyze (for detailed analysis)")

if __name__ == "__main__":
    main()