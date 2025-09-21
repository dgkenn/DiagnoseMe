#!/usr/bin/env python3
"""
Debug the chest pain evidence scraper
"""

import os
from chest_pain_evidence_scraper_fixed import ChestPainEvidenceScraperFixed

def debug_scraper():
    """Debug why no articles are being extracted"""

    # Set API key
    api_key = "75080d5c230ad16abe97b1b3a27051e02908"
    email = "dgkenn@bu.edu"

    scraper = ChestPainEvidenceScraperFixed(api_key=api_key, email=email)

    # Test with ACS diagnosis (should have more performance metrics)
    dx_code = 'acs'
    queries = scraper.search_templates[dx_code]

    print(f"Testing {dx_code} with {len(queries)} queries")

    for i, query in enumerate(queries[:2]):  # Test first 2 queries
        print(f"\nQuery {i+1}: {query}")

        # Search
        search_result = scraper.esearch(query, retmax=5, retstart=0)
        if not search_result:
            print("No search results")
            continue

        pmids, total_count = search_result
        print(f"Found {len(pmids)} PMIDs out of {total_count} total")

        if not pmids:
            continue

        # Test a few PMIDs
        test_pmids = pmids[:3]
        print(f"Testing with PMIDs: {test_pmids}")

        # Fetch data
        xml_root = scraper.efetch_pubmed(test_pmids)
        if xml_root is None:
            print("Failed to fetch XML")
            continue

        # Process articles
        articles_tested = 0
        for article_xml in xml_root.findall('.//PubmedArticle'):
            articles_tested += 1
            print(f"\nProcessing article {articles_tested}...")

            # Extract metadata
            article = scraper._extract_article_metadata(article_xml, dx_code, query)
            if not article:
                print("Failed to extract article metadata")
                continue

            print(f"Article extracted: {article.title[:100]}...")
            print(f"Abstract length: {len(article.abstract_text)}")
            if len(article.abstract_text) > 0:
                print(f"Abstract snippet: {article.abstract_text[:200]}...")
            print(f"Feature candidates: {len(article.feature_candidates)}")
            if article.feature_candidates:
                print(f"  Features found: {article.feature_candidates}")
            else:
                # Debug why no features found
                text = f"{article.title} {article.abstract_text}".lower()
                print(f"  Debug: Looking for ACS features in text...")
                acs_features = ['troponin', 'chest pain', 'myocardial', 'coronary']
                for feat in acs_features:
                    if feat in text:
                        print(f"    Found '{feat}' in text")
                        break
                else:
                    print("    No basic ACS terms found")

            # Extract performance
            article.diagnostic_performance = scraper._extract_diagnostic_performance(
                f"{article.title} {article.abstract_text}", article.feature_candidates
            )
            print(f"Diagnostic performance metrics: {len(article.diagnostic_performance)}")
            if article.diagnostic_performance:
                for perf in article.diagnostic_performance:
                    print(f"  Found {perf.measure}: {perf.value}")

            # Check quality
            meets_quality = scraper._meets_quality_criteria(article)
            print(f"Meets quality criteria: {meets_quality}")
            print(f"Quality grade: {article.quality_grade}")
            print(f"Is retracted: {article.is_retracted}")

            if not meets_quality:
                print("REJECTED due to quality criteria")
                print(f"  - Has features: {len(article.feature_candidates) > 0}")
                print(f"  - Has performance: {len(article.diagnostic_performance) > 0}")
                print(f"  - High quality type: {article.quality_grade in ['guideline', 'systematic_review', 'meta_analysis']}")
            else:
                print("ACCEPTED")
                return  # Found one that works

            if articles_tested >= 3:
                break

if __name__ == "__main__":
    debug_scraper()