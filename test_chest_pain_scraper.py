#!/usr/bin/env python3
"""
Test script for the Chest Pain Evidence Scraper
"""

import os
import sys
import json
from chest_pain_evidence_scraper import ChestPainEvidenceScraper

def test_single_diagnosis():
    """Test scraping a single diagnosis with limited results"""
    print("Testing single diagnosis scraping (ACS)...")

    # Initialize scraper
    scraper = ChestPainEvidenceScraper(
        api_key=os.getenv('NCBI_API_KEY'),
        email="test@research.local"
    )

    # Test with a small number of articles
    articles = scraper.scrape_diagnosis('acs', max_articles=10)

    print(f"Found {len(articles)} articles for ACS")

    # Print sample results
    if articles:
        article = articles[0]
        print(f"\nSample article:")
        print(f"  PMID: {article.pmid}")
        print(f"  Title: {article.title[:100]}...")
        print(f"  Year: {article.year}")
        print(f"  Quality: {article.quality_grade}")
        print(f"  Features: {article.feature_candidates}")
        print(f"  Diagnostic metrics: {len(article.diagnostic_performance)}")

        if article.diagnostic_performance:
            for dp in article.diagnostic_performance[:2]:
                print(f"    {dp.measure}: {dp.value} ({dp.feature_name})")

    return articles

def test_search_query():
    """Test individual search query"""
    print("\nTesting individual search query...")

    scraper = ChestPainEvidenceScraper(
        api_key=os.getenv('NCBI_API_KEY'),
        email="test@research.local"
    )

    # Test a simple search
    query = '("myocardial infarction"[MeSH Terms] OR "acute coronary syndrome"[Title/Abstract]) AND (diagnosis[sh] OR diagnostic*[tiab]) AND "2020/01/01"[PDAT] : "2024/12/31"[PDAT]'

    pmids = scraper.esearch(query, retmax=5)
    print(f"Search returned {len(pmids) if pmids else 0} PMIDs")

    if pmids:
        print(f"Sample PMIDs: {pmids[:3]}")

        # Test fetching metadata
        xml_root = scraper.efetch_pubmed(pmids[:3])
        if xml_root:
            articles = xml_root.findall('.//PubmedArticle')
            print(f"Successfully fetched {len(articles)} articles")

    return pmids

def test_feature_extraction():
    """Test feature extraction logic"""
    print("\nTesting feature extraction...")

    scraper = ChestPainEvidenceScraper()

    # Test abstract with known features
    test_abstract = """
    Background: Acute coronary syndrome presents with chest pain, often with radiation to the left arm.
    Methods: We studied patients with ST-elevation on ECG and elevated troponin levels.
    Results: Troponin sensitivity was 85% (95% CI: 78-92%) and specificity was 92% (95% CI: 87-97%).
    The positive likelihood ratio was 10.6 for troponin elevation. ECG sensitivity: 78%.
    Conclusions: Diaphoresis and nausea were common presenting symptoms.
    """

    features = scraper._extract_feature_candidates(test_abstract, "Test Title", 'acs')
    print(f"Extracted features: {features}")

    # Test diagnostic performance extraction
    performance = scraper._extract_diagnostic_performance(test_abstract, "Test Title", features)
    print(f"Extracted performance metrics: {len(performance)}")

    for dp in performance:
        print(f"  {dp.measure}: {dp.value} (CI: {dp.ci_95})")

def test_api_connectivity():
    """Test basic API connectivity"""
    print("Testing NCBI API connectivity...")

    scraper = ChestPainEvidenceScraper(
        api_key=os.getenv('NCBI_API_KEY'),
        email="test@research.local"
    )

    # Simple test query
    pmids = scraper.esearch('"chest pain"[Title] AND "2024"[PDAT]', retmax=3)

    if pmids:
        print(f"[SUCCESS] API connectivity successful - found {len(pmids)} articles")
        return True
    else:
        print("[FAILED] API connectivity failed")
        return False

def main():
    """Run all tests"""
    print("Chest Pain Evidence Scraper - Test Suite")
    print("=" * 50)

    # Test 1: API connectivity
    if not test_api_connectivity():
        print("Aborting tests due to API connectivity issues")
        return

    # Test 2: Feature extraction
    test_feature_extraction()

    # Test 3: Search query
    test_search_query()

    # Test 4: Single diagnosis (only if API key is available)
    if os.getenv('NCBI_API_KEY'):
        articles = test_single_diagnosis()

        if articles:
            # Save test results
            scraper = ChestPainEvidenceScraper()
            scraper.articles = articles
            output_file = scraper.save_results("test_results.json")
            print(f"\nTest results saved to: {output_file}")

            # Generate summary
            summary = scraper.generate_summary_report()
            print(f"\nTest Summary:")
            print(f"  Total articles: {summary['total_articles']}")
            print(f"  Quality grades: {summary['by_quality_grade']}")
    else:
        print("\nSkipping full test - no NCBI API key provided")
        print("Set NCBI_API_KEY environment variable for full testing")

    print("\n[SUCCESS] All tests completed successfully!")

if __name__ == "__main__":
    main()