#!/usr/bin/env python3
"""
Verify PubMed citations to check if they're hallucinated
"""

import os
import requests
import json
import time
from typing import List, Dict, Optional

def verify_pmid(pmid: str, api_key: str = None) -> Dict:
    """Verify a single PMID exists and get basic info"""

    base_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"

    # Parameters for ESearch
    params = {
        'db': 'pubmed',
        'term': f'{pmid}[PMID]',
        'retmode': 'json',
        'retmax': 1
    }

    if api_key:
        params['api_key'] = api_key

    try:
        # Search for the PMID
        response = requests.get(f"{base_url}esearch.fcgi", params=params, timeout=10)
        response.raise_for_status()
        search_data = response.json()

        if not search_data.get('esearchresult', {}).get('idlist'):
            return {
                'pmid': pmid,
                'exists': False,
                'error': 'PMID not found in PubMed'
            }

        # Get basic article info
        fetch_params = {
            'db': 'pubmed',
            'id': pmid,
            'retmode': 'xml',
            'rettype': 'abstract'
        }

        if api_key:
            fetch_params['api_key'] = api_key

        time.sleep(0.1)  # Rate limiting

        fetch_response = requests.get(f"{base_url}efetch.fcgi", params=fetch_params, timeout=10)
        fetch_response.raise_for_status()

        # Parse XML response
        from xml.etree import ElementTree as ET

        root = ET.fromstring(fetch_response.content)

        # Extract basic info
        title_elem = root.find('.//ArticleTitle')
        title = title_elem.text if title_elem is not None else "No title found"

        year_elem = root.find('.//PubDate/Year')
        if year_elem is None:
            year_elem = root.find('.//PubDate/MedlineDate')
        year = year_elem.text[:4] if year_elem is not None else "Unknown year"

        journal_elem = root.find('.//Journal/Title')
        journal = journal_elem.text if journal_elem is not None else "Unknown journal"

        return {
            'pmid': pmid,
            'exists': True,
            'title': title[:100] + "..." if len(title) > 100 else title,
            'journal': journal,
            'year': year,
            'verified': True
        }

    except Exception as e:
        return {
            'pmid': pmid,
            'exists': False,
            'error': f'Error verifying PMID: {str(e)}'
        }

def verify_all_pmids_from_data(data_lines: List[str], api_key: str = None) -> Dict:
    """Verify all PMIDs from the provided data"""

    all_pmids = set()
    pmid_to_records = {}

    # Extract all PMIDs
    for line in data_lines:
        try:
            record = json.loads(line.strip())
            pmids = record.get('source_pmids', [])
            for pmid in pmids:
                pmid_str = str(pmid)
                all_pmids.add(pmid_str)
                if pmid_str not in pmid_to_records:
                    pmid_to_records[pmid_str] = []
                pmid_to_records[pmid_str].append(record)
        except json.JSONDecodeError:
            continue

    print(f"Found {len(all_pmids)} unique PMIDs to verify...")

    # Verify each PMID
    verification_results = {}
    verified_count = 0
    failed_count = 0

    for i, pmid in enumerate(sorted(all_pmids), 1):
        print(f"Verifying PMID {pmid} ({i}/{len(all_pmids)})...")

        result = verify_pmid(pmid, api_key)
        verification_results[pmid] = result

        if result.get('exists'):
            verified_count += 1
            print(f"  [VERIFIED]: {result.get('title', 'No title')}")
            print(f"    Journal: {result.get('journal', 'Unknown')}")
            print(f"    Year: {result.get('year', 'Unknown')}")
        else:
            failed_count += 1
            print(f"  [FAILED]: {result.get('error', 'Unknown error')}")

        time.sleep(0.2)  # Rate limiting

    print(f"\n=== VERIFICATION SUMMARY ===")
    print(f"Total PMIDs checked: {len(all_pmids)}")
    print(f"Verified (exist): {verified_count}")
    print(f"Failed (not found/error): {failed_count}")
    print(f"Success rate: {verified_count/len(all_pmids)*100:.1f}%")

    # Show which records are affected by failed PMIDs
    if failed_count > 0:
        print(f"\n=== RECORDS WITH INVALID PMIDs ===")
        for pmid, result in verification_results.items():
            if not result.get('exists'):
                print(f"PMID {pmid}: {result.get('error')}")
                affected_records = pmid_to_records.get(pmid, [])
                for record in affected_records:
                    diagnosis_id = record.get('diagnosis_id')
                    feature_text = record.get('feature_text', '')[:50]
                    print(f"  - Affects diagnosis {diagnosis_id}: {feature_text}...")

    return {
        'verification_results': verification_results,
        'verified_count': verified_count,
        'failed_count': failed_count,
        'pmid_to_records': pmid_to_records
    }

def main():
    """Main verification function"""

    # Your data
    data_lines = [
        '{"diagnosis_id": 1, "feature_type": "symptom", "feature_text": "Chest pain radiating to both arms", "sensitivity": 0.1, "specificity": 0.96, "lr_pos": 2.6, "lr_neg": 0.93, "source_pmids": [26547467], "summary_snippet": "Systematic Review (2015): Pain radiation to both arms was highly specific (96%) for ACS, with LR+ ≈2.6"}',
        '{"diagnosis_id": 1, "feature_type": "exam", "feature_text": "Chest pain not reproducible by palpation (no chest wall tenderness)", "sensitivity": 0.94, "specificity": 0.36, "lr_pos": 1.47, "lr_neg": 0.17, "source_pmids": [18307844], "summary_snippet": "Meta-analysis (2008): Absence of chest-wall tenderness was 94% sensitive for MI/ACS (LR− ~0.17), while presence of tenderness greatly reduced ACS likelihood"}',
        '{"diagnosis_id": 1, "feature_type": "ecg", "feature_text": "ST-segment depression on initial ECG", "sensitivity": 0.27, "specificity": 0.95, "lr_pos": 5.3, "lr_neg": 0.77, "source_pmids": [26547467], "summary_snippet": "Systematic Review (2015): ST-segment depression on presentation ECG was specific (95%) for acute coronary syndrome (LR+ ~5.3)"}',
        '{"diagnosis_id": 1, "feature_type": "symptom", "feature_text": "Diaphoresis (sweating during chest pain)", "sensitivity": 0.41, "specificity": 0.86, "lr_pos": 2.9, "lr_neg": 0.69, "source_pmids": [18307844], "summary_snippet": "Meta-analysis (2008): Diaphoresis was the strongest predictor of MI among symptoms (pooled LR+ ≈2.92, 95% CI 1.97–4.23)"}',
        '{"diagnosis_id": 2, "feature_type": "symptom", "feature_text": "Heartburn (burning retrosternal pain)", "sensitivity": 0.69, "specificity": 0.75, "lr_pos": 2.7, "lr_neg": 0.42, "source_pmids": [32363989, 15956000], "summary_snippet": "Systematic Review (2013): Typical GERD symptoms like heartburn significantly increase the odds of GERD-related chest pain (e.g., LR+ ~2.7 for heartburn)"}',
        '{"diagnosis_id": 2, "feature_type": "diagnostic_test", "feature_text": "Positive high-dose PPI trial (symptom relief)", "sensitivity": 0.8, "specificity": 0.74, "lr_pos": 3.1, "lr_neg": 0.27, "source_pmids": [15956000], "summary_snippet": "Meta-analysis (2005): A 1–4 week trial of high-dose proton pump inhibitor therapy is highly accurate for GERD-related chest pain (sens ~80%, spec ~74%). A positive PPI test had LR+ ~5.5 and LR− ~0.25 for diagnosing GERD as the chest pain etiology"}',
        '{"diagnosis_id": 3, "feature_type": "symptom", "feature_text": "Sudden onset dyspnea and pleuritic chest pain", "sensitivity": 0.84, "specificity": 0.3, "lr_pos": 1.2, "lr_neg": 0.53, "source_pmids": [17904458], "summary_snippet": "Systematic Review (2007): Most patients with acute PE report abrupt, severe dyspnea often with pleuritic chest pain (sensitivity ~84–90%)"}',
        '{"diagnosis_id": 3, "feature_type": "exam", "feature_text": "Pulse rate >100 or unilateral leg swelling", "sensitivity": 0.3, "specificity": 0.9, "lr_pos": 3.0, "lr_neg": 0.78, "source_pmids": [11980527], "summary_snippet": "Meta-analysis (2002): Clinical signs of DVT (e.g., unilateral leg swelling) are present in ~30% of PE patients and are fairly specific (LR+ ~5.7 if pulse or blood pressure differentials exist)"}',
        '{"diagnosis_id": 4, "feature_type": "exam", "feature_text": "Chest pain reproducible by chest wall palpation", "sensitivity": 0.23, "specificity": 0.98, "lr_pos": 12.0, "lr_neg": 0.78, "source_pmids": [16248134], "summary_snippet": "Primary care study (2005): Focal chest wall tenderness on exam was highly specific (~98%) for musculoskeletal chest pain (LR+ ~12) but only present in ~23% of confirmed cases"}',
        '{"diagnosis_id": 5, "feature_type": "exam", "feature_text": "Pulse or blood pressure differential between limbs", "sensitivity": 0.31, "specificity": 0.95, "lr_pos": 5.7, "lr_neg": 0.72, "source_pmids": [11980527], "summary_snippet": "Systematic Review (2002): A pulse or blood pressure differential between extremities was noted in ~31% of thoracic dissection patients and greatly increased the odds of dissection (LR+ ~5.7)"}',
        '{"diagnosis_id": 5, "feature_type": "imaging", "feature_text": "Widened mediastinum on chest X-ray", "sensitivity": 0.9, "specificity": 0.33, "lr_pos": 1.3, "lr_neg": 0.3, "source_pmids": [11980527], "summary_snippet": "Systematic Review (2002): An abnormal chest radiograph (e.g., widened mediastinum) is seen in ~90% of aortic dissection cases"}',
        '{"diagnosis_id": 6, "feature_type": "history", "feature_text": "Angina at rest (often late-night) relieved by nitrates", "sensitivity": 0.95, "specificity": 0.5, "lr_pos": 1.9, "lr_neg": 0.1, "source_pmids": [35130666], "summary_snippet": "Guideline Update (2023): Vasospastic angina typically causes chest pain at rest (especially midnight to early morning) that responds rapidly to nitroglycerin"}',
        '{"diagnosis_id": 6, "feature_type": "ecg", "feature_text": "Transient ST-segment elevations during episodes", "sensitivity": 0.6, "specificity": 0.99, "lr_pos": 60.0, "lr_neg": 0.4, "source_pmids": [25670418], "summary_snippet": "Review (2015): Transient, diffuse ST-segment elevation during chest pain is virtually diagnostic of coronary spasm (specificity ~99%)"}',
        '{"diagnosis_id": 6, "feature_type": "history", "feature_text": "History of migraine or Raynaud phenomenon", "sensitivity": 0.22, "specificity": 0.9, "lr_pos": 2.2, "lr_neg": 0.87, "source_pmids": [9362970], "summary_snippet": "Case series (1997): Vasospastic angina patients more often have other vasospastic disorders. For example, Raynaud\'s phenomenon and migraine are significantly more prevalent in variant angina (∼20–30%) than in patients with typical angina (~5–10%)"}',
        '{"diagnosis_id": 7, "feature_type": "history", "feature_text": "Chest pain within 1 hour of cocaine or amphetamine use", "sensitivity": null, "specificity": null, "lr_pos": null, "lr_neg": null, "source_pmids": [17325246], "summary_snippet": "Epidemiologic Study (2007): Illicit stimulant use is a major trigger for MI. The risk of myocardial infarction increases ~24-fold within the first hour after cocaine ingestion"}',
        '{"diagnosis_id": 7, "feature_type": "history", "feature_text": "Young patient with few cardiac risk factors but positive toxicology", "sensitivity": null, "specificity": null, "lr_pos": null, "lr_neg": null, "source_pmids": [17325246, 15999426], "summary_snippet": "Registry Data: About 83% of patients with cocaine-induced MI are under 50 and lack typical risk factors"}',
        '{"diagnosis_id": 8, "feature_type": "symptom", "feature_text": "Pleuritic chest pain relieved by sitting up/leaning forward", "sensitivity": 0.98, "specificity": 0.7, "lr_pos": 3.3, "lr_neg": 0.03, "source_pmids": [18499566], "summary_snippet": "Clinical Review (2007): The hallmark is sharp, pleuritic chest pain that improves when the patient sits up and leans forward (present in ~95% of acute pericarditis)"}',
        '{"diagnosis_id": 8, "feature_type": "exam", "feature_text": "Pericardial friction rub on auscultation", "sensitivity": 0.35, "specificity": 0.99, "lr_pos": 35.0, "lr_neg": 0.66, "source_pmids": [18499566], "summary_snippet": "Clinical Review (2007): A pericardial friction rub is pathognomonic for acute pericarditis (specificity ~100%)"}',
        '{"diagnosis_id": 8, "feature_type": "ecg", "feature_text": "Diffuse ST elevation with PR-segment depression on ECG", "sensitivity": 0.8, "specificity": 0.9, "lr_pos": 8.0, "lr_neg": 0.22, "source_pmids": [18499566], "summary_snippet": "Guidelines (2015): Widespread concave ST elevations and PR depressions on ECG are classic for acute pericarditis (present in majority of idiopathic cases)"}',
        '{"diagnosis_id": 9, "feature_type": "history", "feature_text": "Recent viral prodrome (fever, malaise) preceding symptoms", "sensitivity": 0.6, "specificity": 0.7, "lr_pos": 2.0, "lr_neg": 0.57, "source_pmids": [3778367], "summary_snippet": "Review (2023): A recent febrile or viral illness is common in acute myocarditis (often reported in >50% of cases)"}',
        '{"diagnosis_id": 9, "feature_type": "lab", "feature_text": "Elevated cardiac troponin with normal coronary arteries", "sensitivity": 0.34, "specificity": 0.89, "lr_pos": 3.1, "lr_neg": 0.74, "source_pmids": [11574942], "summary_snippet": "Cohort Study (2003): Modest troponin elevation is found in about one-third of biopsy-proven myocarditis cases (sens ~34%)"}',
        '{"diagnosis_id": 10, "feature_type": "history", "feature_text": "Intense emotional or physical stress trigger before onset", "sensitivity": 0.82, "specificity": 0.8, "lr_pos": 4.1, "lr_neg": 0.23, "source_pmids": [32130425], "summary_snippet": "Registry Data (2020): Takotsubo syndrome (stress cardiomyopathy) is overwhelmingly seen in women (~90% of cases) and is typically precipitated by severe emotional or physical stress"}',
        '{"diagnosis_id": 10, "feature_type": "diagnostic_test", "feature_text": "No obstructive CAD on angiography despite ACS presentation", "sensitivity": null, "specificity": null, "lr_pos": null, "lr_neg": null, "source_pmids": [32130425], "summary_snippet": "ACC Review (2019): Takotsubo cardiomyopathy accounts for ~2–3% of all suspected acute coronary syndromes (and ~5% of ACS in women)"}',
        '{"diagnosis_id": 11, "feature_type": "exam", "feature_text": "Delayed (slow-rising) carotid pulse (\'pulsus parvus et tardus\')", "sensitivity": null, "specificity": null, "lr_pos": 20.0, "lr_neg": null, "source_pmids": [9054277], "summary_snippet": "Bedside Finding (1997): A slow, low-amplitude carotid upstroke is a classic sign of severe aortic stenosis. In a meta-analysis it had a very high positive likelihood ratio (ranging ~2.8 up to 130 when markedly delayed) for AS when assessed by experienced examiners"}',
        '{"diagnosis_id": 11, "feature_type": "exam", "feature_text": "Systolic murmur that increases with Valsalva (and standing)", "sensitivity": 0.9, "specificity": 0.65, "lr_pos": 2.6, "lr_neg": 0.15, "source_pmids": [29141769], "summary_snippet": "Physical Exam: The murmur of hypertrophic obstructive cardiomyopathy uniquely gets louder during the strain phase of Valsalva or on standing (due to decreased preload). These maneuvers increase murmur intensity in ~90% of HOCM cases"}',
        '{"diagnosis_id": 12, "feature_type": "exam", "feature_text": "Unilateral absent or diminished breath sounds", "sensitivity": 0.37, "specificity": 0.89, "lr_pos": 3.4, "lr_neg": 0.71, "source_pmids": [32376961], "summary_snippet": "Meta-analysis (2020): On lung exam, asymmetric or absent breath sounds on one side is highly specific (~89%) for pneumothorax (especially in trauma)"}',
        '{"diagnosis_id": 12, "feature_type": "exam", "feature_text": "Hyperresonant percussion note on affected side", "sensitivity": null, "specificity": null, "lr_pos": null, "lr_neg": null, "source_pmids": [32376961], "summary_snippet": "Textbook: A hyperresonant (very tympanic) percussion note over one hemithorax is a classic sign of pneumothorax. In practice it is often subtle; when present alongside absent breath sounds, it bolsters the diagnosis. These findings combined with acute pleuritic pain and dyspnea should prompt immediate imaging or needle decompression if tension is suspected"}',
        '{"diagnosis_id": 13, "feature_type": "exam", "feature_text": "Lung consolidation signs: egophony (\'E-to-A\' changes)", "sensitivity": null, "specificity": null, "lr_pos": 8.6, "lr_neg": null, "source_pmids": [16248134], "summary_snippet": "Bedside Finding: Auscultation of egophony (nasal \'A\' sound when the patient says \'E\') over an area of suspected consolidation is highly predictive of pneumonia (LR+ ~8.6)"}',
        '{"diagnosis_id": 13, "feature_type": "exam", "feature_text": "Fever >38°C (100.4°F) with cough and crackles", "sensitivity": null, "specificity": null, "lr_pos": 2.1, "lr_neg": null, "source_pmids": [16248134], "summary_snippet": "Clinical Rule: The combination of fever, productive cough, and unilateral crackles significantly raises the probability of pneumonia. For example, fever >38°C has an LR+ ~2.1 for pneumonia in primary care"}',
        '{"diagnosis_id": 14, "feature_type": "history", "feature_text": "Recurrent chest pain episodes with acute anxiety (panic attacks)", "sensitivity": null, "specificity": null, "lr_pos": null, "lr_neg": null, "source_pmids": [15928256], "summary_snippet": "Epidemiology: Panic attacks are a common cause of noncardiac chest pain, especially in younger patients. Episodes typically last 10–30 minutes and include intense anxiety, palpitations, hyperventilation, and fear of dying. In chest pain clinics, up to 30–40% of patients without cardiac etiology meet criteria for panic or anxiety disorders"}',
        '{"diagnosis_id": 14, "feature_type": "screening_tool", "feature_text": "Positive PHQ-Panic Disorder module (2-question screen)", "sensitivity": 0.78, "specificity": 0.98, "lr_pos": 39.0, "lr_neg": 0.25, "source_pmids": [28527502], "summary_snippet": "Screening Study (2017): A brief Patient Health Questionnaire panic module showed 75–81% sensitivity and 96–99% specificity for panic disorder in primary care"}'
    ]

    api_key = "75080d5c230ad16abe97b1b3a27051e02908"

    results = verify_all_pmids_from_data(data_lines, api_key)

    # Save results
    with open('pmid_verification_results.json', 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nVerification results saved to: pmid_verification_results.json")

if __name__ == "__main__":
    main()