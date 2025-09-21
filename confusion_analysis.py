#!/usr/bin/env python3
"""
Confusion Analysis for DiagnoseME Accuracy Improvement
Identifies top confusion pairs and missing discriminators
"""

import json
import requests
from collections import defaultdict, Counter
from typing import Dict, List, Any
import os

def run_confusion_analysis(test_cases: List[Dict]) -> Dict[str, Any]:
    """Run comprehensive confusion analysis"""

    # Diagnosis mapping
    diagnosis_mapping = {
        'Acute Coronary Syndrome / MI': 'acs_mi',
        'Aortic Dissection': 'aortic_dissection',
        'Pulmonary Embolism': 'pe',
        'Pneumothorax': 'pneumothorax',
        'Pericarditis/Myopericarditis': 'pericarditis',
        'Costochondritis/MSK chest wall pain': 'costochondritis',
        'GERD/Esophagitis': 'gerd',
        'Anxiety/Panic': 'anxiety',
        'Pneumonia': 'pneumonia'
    }

    confusion_pairs = []
    correct_predictions = 0
    total_predictions = 0

    # Track all predictions vs expectations
    confusion_matrix = defaultdict(lambda: defaultdict(int))
    case_details = []

    for i, case in enumerate(test_cases):
        try:
            response = requests.post(
                'http://127.0.0.1:8010/ddx',
                json={'presentation': case['text']},
                timeout=30
            )

            if response.status_code == 200:
                result = response.json()
                ddx = result.get('final_output', {}).get('ddx', [])

                if ddx:
                    # Get expected and predicted
                    expected = case['expected_diagnosis']
                    expected_code = diagnosis_mapping.get(expected, expected.lower().replace(' ', '_'))
                    predicted_code = ddx[0]['diagnosis']
                    predicted_prob = ddx[0]['prob']

                    # Update confusion matrix
                    confusion_matrix[expected_code][predicted_code] += 1
                    total_predictions += 1

                    if expected_code == predicted_code:
                        correct_predictions += 1
                    else:
                        # This is a confusion - track it
                        confusion_pairs.append({
                            'case_id': case.get('case_id', f'TC{i:03d}'),
                            'expected': expected_code,
                            'predicted': predicted_code,
                            'predicted_prob': predicted_prob,
                            'text_sample': case['text'][:100] + '...',
                            'confusion_type': f'{expected_code}->{predicted_code}'
                        })

                    case_details.append({
                        'case_id': case.get('case_id', f'TC{i:03d}'),
                        'expected': expected_code,
                        'predicted': predicted_code,
                        'correct': expected_code == predicted_code,
                        'prob': predicted_prob,
                        'top3': [d['diagnosis'] for d in ddx[:3]]
                    })

            if (i + 1) % 10 == 0:
                print(f'Processed {i + 1}/{len(test_cases)} cases...')

        except Exception as e:
            print(f'Error processing case {i}: {e}')
            continue

    # Analyze confusion pairs by frequency
    confusion_counts = Counter([cp['confusion_type'] for cp in confusion_pairs])
    top_confusions = confusion_counts.most_common(10)

    # Calculate accuracy
    accuracy = correct_predictions / total_predictions if total_predictions > 0 else 0.0

    print(f'\n=== CONFUSION ANALYSIS RESULTS ===')
    print(f'Total predictions: {total_predictions}')
    print(f'Correct predictions: {correct_predictions}')
    print(f'Top-1 Accuracy: {accuracy:.3f}')
    print(f'\nTop confusion pairs:')

    for confusion_type, count in top_confusions[:5]:
        print(f'  {confusion_type}: {count} cases ({count/total_predictions:.1%})')

    # Identify top 3 confusion pairs for targeted fixes
    top_3_pairs = []
    for confusion_type, count in top_confusions[:3]:
        expected, predicted = confusion_type.split('->')

        # Get examples of this confusion
        examples = [cp for cp in confusion_pairs if cp['confusion_type'] == confusion_type]

        # Extract common features from text samples
        common_features = extract_common_features(examples)

        top_3_pairs.append({
            'pair': f'{expected}<->{predicted}',
            'frequency': count,
            'frequency_pct': count / total_predictions,
            'examples': examples[:3],  # First 3 examples
            'common_features': common_features,
            'typical_patterns': analyze_typical_patterns(examples)
        })

    return {
        'summary': {
            'total_cases': total_predictions,
            'correct_cases': correct_predictions,
            'top1_accuracy': accuracy,
            'total_confusions': len(confusion_pairs)
        },
        'confusion_matrix': dict(confusion_matrix),
        'top_confusion_pairs': top_3_pairs,
        'all_confusions': dict(confusion_counts),
        'case_details': case_details
    }

def extract_common_features(examples: List[Dict]) -> List[str]:
    """Extract common features from confusion examples"""
    common_words = []

    # Simple keyword extraction from text samples
    all_text = ' '.join([ex['text_sample'].lower() for ex in examples])

    # Look for key clinical terms
    clinical_terms = [
        'chest pain', 'crushing', 'burning', 'sharp', 'tearing',
        'radiation', 'radiating', 'arm', 'back', 'jaw',
        'exertional', 'rest', 'positional', 'palpation',
        'diaphoresis', 'sweating', 'nausea', 'vomiting',
        'shortness', 'breath', 'dyspnea', 'hemoptysis',
        'leg swelling', 'flight', 'recent surgery',
        'antacids', 'worse supine', 'better sitting',
        'fever', 'cough', 'sputum'
    ]

    for term in clinical_terms:
        if term in all_text:
            common_words.append(term)

    return common_words[:5]  # Top 5 common features

def analyze_typical_patterns(examples: List[Dict]) -> Dict[str, Any]:
    """Analyze typical patterns in confusion cases"""

    # Count different diagnosis types in examples
    expected_counts = Counter([ex['expected'] for ex in examples])
    predicted_counts = Counter([ex['predicted'] for ex in examples])

    return {
        'expected_distribution': dict(expected_counts),
        'predicted_distribution': dict(predicted_counts),
        'avg_confidence': sum([ex['predicted_prob'] for ex in examples]) / len(examples) if examples else 0.0
    }

def identify_discriminator_gaps(top_pairs: List[Dict]) -> Dict[str, Any]:
    """Identify missing discriminators for top confusion pairs"""

    # Known discriminators by diagnosis pair
    known_discriminators = {
        'acs_mi<->gerd': {
            'acs_mi_favoring': ['exertional_pain', 'radiation_arm', 'diaphoresis', 'st_elevation', 'troponin_elevated'],
            'gerd_favoring': ['burning_retrosternal', 'antacid_relief', 'worse_supine', 'postprandial_worse']
        },
        'acs_mi<->costochondritis': {
            'acs_mi_favoring': ['exertional_pain', 'radiation_arm', 'diaphoresis', 'troponin_elevated'],
            'costochondritis_favoring': ['reproducible_palpation', 'pain_with_movement', 'costochondral_tenderness']
        },
        'pe<->acs_mi': {
            'pe_favoring': ['pleuritic_chest_pain', 'hemoptysis', 'unilateral_leg_swelling', 'd_dimer_elevated'],
            'acs_mi_favoring': ['crushing_pain', 'exertional_pain', 'radiation_arm', 'st_elevation']
        },
        'aortic_dissection<->acs_mi': {
            'aortic_dissection_favoring': ['tearing_back_pain', 'inter_arm_bp_difference', 'migrating_pain'],
            'acs_mi_favoring': ['exertional_pain', 'crushing_pain', 'radiation_arm']
        }
    }

    gaps_analysis = {}

    for pair_data in top_pairs:
        pair = pair_data['pair']

        if pair in known_discriminators:
            # Analyze what discriminators are present vs missing
            # This would require analyzing the actual LR cache content
            # For now, create template structure
            gaps_analysis[pair] = {
                'frequency': pair_data['frequency'],
                'present_discriminators': [],  # Would be populated from LR cache analysis
                'missing_discriminators': known_discriminators[pair],
                'common_features_seen': pair_data['common_features'],
                'recommended_additions': []
            }

    return gaps_analysis

def main():
    """Main analysis function"""

    # Load test cases
    with open('100_test_cases.json', 'r') as f:
        test_cases = json.load(f)

    print(f'Running confusion analysis on {len(test_cases)} test cases...')

    # Run analysis
    analysis = run_confusion_analysis(test_cases)

    # Create reports directory
    os.makedirs('reports/analysis', exist_ok=True)

    # Save confusion analysis
    with open('reports/analysis/confusion_pairs.json', 'w') as f:
        json.dump(analysis, f, indent=2)

    # Identify discriminator gaps
    gaps = identify_discriminator_gaps(analysis['top_confusion_pairs'])

    with open('reports/analysis/discriminator_gaps.json', 'w') as f:
        json.dump(gaps, f, indent=2)

    print(f'\nConfusion analysis saved to reports/analysis/confusion_pairs.json')
    print(f'Discriminator gaps saved to reports/analysis/discriminator_gaps.json')

    print(f'\nTop 3 confusion pairs for targeted fixes:')
    for i, pair in enumerate(analysis['top_confusion_pairs'], 1):
        print(f'{i}. {pair["pair"]}: {pair["frequency"]} cases ({pair["frequency_pct"]:.1%})')
        print(f'   Common features: {pair["common_features"]}')

    return analysis

if __name__ == "__main__":
    analysis = main()