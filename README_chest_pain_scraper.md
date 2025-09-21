# Chest Pain Evidence Scraper (PubMed/PMC-OA) — 14 Dx Only

A comprehensive literature scraper targeting 14 specific chest pain diagnoses using NCBI E-utilities API with proper rate limiting, de-duplication, and diagnostic performance extraction.

## Features

- **Targeted Scraping**: Focuses exclusively on 14 defined chest pain diagnoses
- **NCBI E-utilities Integration**: Uses official NCBI APIs (ESearch, EFetch, ELink)
- **Rate Limiting**: Respects NCBI rate limits (3 rps without key, 10 rps with key)
- **Quality Filtering**: Prioritizes guidelines, systematic reviews, and meta-analyses
- **Diagnostic Performance Extraction**: Automatically extracts sensitivity, specificity, PPV, NPV, likelihood ratios
- **PMC Open Access Support**: Fetches full-text XML for open access articles
- **De-duplication**: Removes duplicates by DOI and PMID
- **Comprehensive Output**: Structured JSON output with detailed metadata

## Supported Diagnoses

| Code | Diagnosis | Key Features |
|------|-----------|--------------|
| `acs` | Acute Coronary Syndrome / MI | Exertional pressure, radiation, diaphoresis, ECG changes, troponin |
| `gerd` | GERD/Esophagitis | Antacid response, heartburn, post-meal pain, positional |
| `pe` | Pulmonary Embolism | Sudden dyspnea, leg swelling, pleuritic pain, hemoptysis |
| `costochondritis` | Costochondritis/MSK | Reproducible with palpation, chest wall tenderness |
| `aortic_dissection` | Aortic Dissection | Tearing pain, back pain, vascular signs |
| `vasospastic_angina` | Vasospastic Angina | Rest pain, nocturnal, ST elevation, nitroglycerin response |
| `stimulant_ischemia` | Cocaine/Amphetamine Ischemia | Post-stimulant chest pain, severe HTN/tachycardia |
| `pericarditis` | Pericarditis/Myopericarditis | Better sitting forward, friction rub, post-viral |
| `myocarditis` | Myocarditis | Viral prodrome, troponin elevation, non-ischemic ECG |
| `takotsubo` | Takotsubo Cardiomyopathy | Stress trigger, apical ballooning, normal coronaries |
| `outflow_obstruction` | Aortic Stenosis / HOCM | Exertional syncope, systolic murmur, classic triad |
| `pneumothorax` | Pneumothorax | Sudden pleuritic pain, decreased breath sounds |
| `pneumonia` | Pneumonia | Fever, productive cough, focal infiltrate |
| `anxiety` | Anxiety/Panic | Racing heart, sweating, feeling of doom, stress-triggered |

## Installation

1. **Prerequisites**:
   ```bash
   pip install requests lxml
   ```

2. **Download Files**:
   - `chest_pain_evidence_scraper.py` - Main scraper
   - `test_chest_pain_scraper.py` - Test suite
   - `example_usage.py` - Usage examples

3. **Optional: Get NCBI API Key**:
   - Visit: https://www.ncbi.nlm.nih.gov/account/settings/
   - Create account and generate API key
   - Set environment variable: `set NCBI_API_KEY=your_key_here`

## Quick Start

### Command Line Usage

```bash
# Scrape all diagnoses (default: 200 articles per diagnosis)
python chest_pain_evidence_scraper.py

# Scrape specific diagnosis
python chest_pain_evidence_scraper.py --diagnosis acs --max-articles 100

# Use API key for higher rate limits
python chest_pain_evidence_scraper.py --api-key YOUR_KEY --email your@email.com

# Custom output file
python chest_pain_evidence_scraper.py --output my_results.json
```

### Python API Usage

```python
from chest_pain_evidence_scraper import ChestPainEvidenceScraper

# Initialize scraper
scraper = ChestPainEvidenceScraper(
    api_key="your_ncbi_api_key",  # Optional but recommended
    email="your.email@institution.edu"
)

# Scrape single diagnosis
articles = scraper.scrape_diagnosis('acs', max_articles=100)

# Scrape all diagnoses
all_articles = scraper.scrape_all_diagnoses(max_articles_per_dx=50)

# Save results
output_file = scraper.save_results("results.json")

# Generate summary
summary = scraper.generate_summary_report()
print(f"Found {summary['total_articles']} articles")
```

## Output Format

Each article is returned as a JSON object with the following structure:

```json
{
  "dx_code": "acs",
  "feature_candidates": ["elevated troponin", "ECG ischemia"],
  "pmid": "12345678",
  "pmcid": "PMC1234567",
  "doi": "10.1000/example",
  "title": "Diagnostic Performance of Troponin in ACS",
  "journal": "Journal of Emergency Medicine",
  "year": 2023,
  "publication_types": ["Journal Article", "Meta-Analysis"],
  "mesh_terms": ["Myocardial Infarction", "Troponin"],
  "is_retracted": false,
  "is_pmc_oa": true,
  "oa_license": "CC BY",
  "abstract_text": "Background: ...",
  "full_text_xml": "<article>...</article>",
  "diagnostic_performance": [
    {
      "feature_name": "elevated troponin",
      "measure": "sensitivity",
      "value": 0.89,
      "ci_95": "0.85-0.93",
      "n_total": 1250,
      "n_events": 445,
      "setting": "ED chest pain",
      "time_window": "≥3 hours",
      "subgroup": null
    }
  ],
  "quality_grade": "meta_analysis",
  "query_string": "(...search query...)",
  "retrieval_source": "pubmed",
  "retrieved_at": "2024-01-15T10:30:00",
  "checksum": "a1b2c3d4e5f6"
}
```

## Quality Control

The scraper implements several quality control measures:

1. **Publication Type Filtering**: Prioritizes guidelines > systematic reviews > meta-analyses > RCTs > cohort studies
2. **Retraction Detection**: Automatically excludes retracted articles
3. **Feature Relevance**: Only includes articles addressing specified diagnostic features
4. **De-duplication**: Removes duplicates by DOI (primary) and PMID (secondary)
5. **Rate Limiting**: Respects NCBI guidelines to avoid being blocked

## Search Strategy

For each diagnosis, the scraper uses multiple query variants:

1. **Comprehensive Queries**: Combine MeSH terms, diagnosis keywords, and feature-specific terms
2. **High-Quality Filters**: Separate queries for guidelines and systematic reviews
3. **Date Ranges**: Typically 1990-2025 (adjustable per diagnosis)
4. **Diagnostic Focus**: Emphasizes sensitivity, specificity, likelihood ratios

Example query for ACS:
```
("myocardial infarction"[MeSH Terms] OR "acute coronary syndrome"[Title/Abstract])
AND (diagnosis[sh] OR diagnostic*[tiab] OR sensitivity[tiab])
AND (troponin[tiab] OR electrocardiogram[tiab])
AND "1990/01/01"[PDAT] : "2025/12/31"[PDAT]
```

## Testing

Run the test suite to verify functionality:

```bash
python test_chest_pain_scraper.py
```

The test suite includes:
- API connectivity verification
- Feature extraction testing
- Search query validation
- Sample data processing

## Examples

See `example_usage.py` for comprehensive usage examples:

```bash
python example_usage.py
```

Examples include:
- Single diagnosis scraping
- Comprehensive multi-diagnosis scraping
- Diagnostic performance analysis
- Feature-specific analysis

## Performance Considerations

- **Rate Limits**: 3 requests/second without API key, 10 with key
- **Batch Processing**: Processes articles in batches of 50
- **Memory Usage**: Stores all results in memory during processing
- **Time Estimates**:
  - Single diagnosis (100 articles): ~5-10 minutes
  - All diagnoses (200 each): ~2-4 hours

## Limitations

1. **Diagnostic Performance Extraction**: Uses regex patterns; may miss complex formatting
2. **Feature Detection**: Keyword-based; may not capture all semantic variations
3. **Language**: Only processes English-language abstracts
4. **Full Text**: Limited to PMC Open Access articles
5. **Historical Coverage**: Focuses on 1990-present

## API Requirements

- **NCBI E-utilities**: Free, no authentication required for basic use
- **API Key**: Recommended for higher rate limits and reliability
- **Email**: Required for NCBI contact identification
- **Rate Limiting**: Automatically implemented

## Error Handling

The scraper includes robust error handling:
- Network timeouts and retries
- Rate limit detection and backoff
- XML parsing error recovery
- Partial result preservation

## Data Privacy

- **No Personal Data**: Processes only published literature metadata
- **No Storage**: Results stored only locally as specified
- **NCBI Compliance**: Follows all NCBI usage guidelines
- **Research Use**: Intended for legitimate research purposes

## Citation

When using this scraper in research, please cite:

```
Chest Pain Evidence Scraper. (2024). A comprehensive tool for systematic
literature review of chest pain diagnostic evidence from PubMed and PMC.
Available at: [repository URL]
```

## Support

For issues and questions:
1. Check the test suite output for connectivity issues
2. Verify NCBI API key configuration
3. Review search query logs for specific diagnosis issues
4. Ensure sufficient rate limiting compliance

## License

This tool is provided for research and educational purposes. Users are responsible for complying with NCBI terms of service and appropriate use of extracted literature data.