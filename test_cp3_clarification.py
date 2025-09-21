#!/usr/bin/env python3
"""
CP-3 Clarification Loop Test Suite
Tests entropy-based uncertainty detection and discriminator question system
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.clarification.clarification_loop import ClarificationLoop
from src.clarification.entropy_detector import UncertaintyLevel

def test_scenario_1_high_confidence():
    """Test scenario: High confidence case - should not trigger clarification"""
    print("=== Test Scenario 1: High Confidence (No Clarification) ===")

    # Mock DDX with clear winner (ACS with 85% confidence)
    high_confidence_ddx = [
        {"dx": "Acute Coronary Syndrome / MI", "prob": 0.85},
        {"dx": "GERD/Esophagitis", "prob": 0.08},
        {"dx": "Costochondritis/MSK chest wall pain", "prob": 0.07}
    ]

    clarification_loop = ClarificationLoop()

    # Test uncertainty detection
    should_clarify, uncertainty_analysis = clarification_loop.should_trigger_clarification(high_confidence_ddx)

    print(f"Should trigger clarification: {should_clarify}")
    print(f"Uncertainty level: {uncertainty_analysis.uncertainty_level.value}")
    print(f"Top-1 probability: {uncertainty_analysis.top1_prob:.3f}")
    print(f"Top1-Top2 margin: {uncertainty_analysis.top1_top2_margin:.3f}")
    print(f"Entropy: {uncertainty_analysis.entropy:.3f}")
    print(f"Reasoning: {', '.join(uncertainty_analysis.reasoning)}")

    # Should not trigger clarification
    assert not should_clarify, "High confidence case should not trigger clarification"
    assert uncertainty_analysis.uncertainty_level == UncertaintyLevel.LOW

    print("SUCCESS: High confidence test passed\n")


def test_scenario_2_low_confidence():
    """Test scenario: Low confidence top diagnosis - should trigger clarification"""
    print("=== Test Scenario 2: Low Top-1 Confidence (Triggers Clarification) ===")

    # Mock DDX with low top confidence (45%)
    low_confidence_ddx = [
        {"dx": "Acute Coronary Syndrome / MI", "prob": 0.45},
        {"dx": "GERD/Esophagitis", "prob": 0.25},
        {"dx": "Pericarditis/Myopericarditis", "prob": 0.20},
        {"dx": "Anxiety/Panic", "prob": 0.10}
    ]

    clarification_loop = ClarificationLoop()

    # Test uncertainty detection
    should_clarify, uncertainty_analysis = clarification_loop.should_trigger_clarification(low_confidence_ddx)

    print(f"Should trigger clarification: {should_clarify}")
    print(f"Uncertainty level: {uncertainty_analysis.uncertainty_level.value}")
    print(f"Top-1 probability: {uncertainty_analysis.top1_prob:.3f}")
    print(f"Top1-Top2 margin: {uncertainty_analysis.top1_top2_margin:.3f}")
    print(f"Entropy: {uncertainty_analysis.entropy:.3f}")
    print(f"Reasoning: {', '.join(uncertainty_analysis.reasoning)}")

    # Should trigger clarification
    assert should_clarify, "Low confidence case should trigger clarification"
    assert "low_top1_confidence" in uncertainty_analysis.trigger_conditions

    print("SUCCESS: Low confidence test passed\n")


def test_scenario_3_small_margin():
    """Test scenario: Small margin between top 2 - should trigger clarification"""
    print("=== Test Scenario 3: Small Top1-Top2 Margin (Triggers Clarification) ===")

    # Mock DDX with small margin between top 2 diagnoses
    small_margin_ddx = [
        {"dx": "Acute Coronary Syndrome / MI", "prob": 0.38},
        {"dx": "GERD/Esophagitis", "prob": 0.35},
        {"dx": "Pericarditis/Myopericarditis", "prob": 0.15},
        {"dx": "Anxiety/Panic", "prob": 0.12}
    ]

    clarification_loop = ClarificationLoop()

    # Test uncertainty detection
    should_clarify, uncertainty_analysis = clarification_loop.should_trigger_clarification(small_margin_ddx)

    print(f"Should trigger clarification: {should_clarify}")
    print(f"Uncertainty level: {uncertainty_analysis.uncertainty_level.value}")
    print(f"Top-1 probability: {uncertainty_analysis.top1_prob:.3f}")
    print(f"Top1-Top2 margin: {uncertainty_analysis.top1_top2_margin:.3f}")
    print(f"Entropy: {uncertainty_analysis.entropy:.3f}")
    print(f"Reasoning: {', '.join(uncertainty_analysis.reasoning)}")

    # Should trigger clarification due to both low confidence AND small margin
    assert should_clarify, "Small margin case should trigger clarification"
    assert "low_margin" in uncertainty_analysis.trigger_conditions

    print("SUCCESS: Small margin test passed\n")


def test_scenario_4_complete_session():
    """Test scenario: Complete clarification session with question generation"""
    print("=== Test Scenario 4: Complete Clarification Session ===")

    # Mock DDX that needs clarification
    uncertain_ddx = [
        {"dx": "Acute Coronary Syndrome / MI", "prob": 0.42},
        {"dx": "GERD/Esophagitis", "prob": 0.28},
        {"dx": "Pericarditis/Myopericarditis", "prob": 0.20},
        {"dx": "Anxiety/Panic", "prob": 0.10}
    ]

    clarification_loop = ClarificationLoop()

    # Run complete clarification session
    session = clarification_loop.run_clarification_session(uncertain_ddx, "test_session_1")

    print(f"Session ID: {session.session_id}")
    print(f"Number of turns: {len(session.turns)}")
    print(f"Final action: {session.final_action.value}")
    print(f"Total information gained: {session.total_information_gained:.3f}")
    print(f"Session reasoning: {'; '.join(session.session_reasoning)}")

    # Verify session properties
    assert session.session_id == "test_session_1"
    assert len(session.turns) > 0, "Should have at least one clarification turn"
    assert session.total_information_gained >= 0, "Information gain should be non-negative"

    # Print turn details
    for i, turn in enumerate(session.turns, 1):
        print(f"\n--- Turn {i} ---")
        print(f"Questions asked: {len(turn.questions_asked)}")
        for j, question in enumerate(turn.questions_asked):
            print(f"  Q{j+1}: {question.question_text}")
            print(f"  Response: {turn.responses_received[j] if j < len(turn.responses_received) else 'No response'}")
        print(f"Information gained: {turn.information_gained:.3f}")
        if turn.uncertainty_after:
            print(f"Uncertainty after: {turn.uncertainty_after.uncertainty_level.value}")

    print("SUCCESS: Complete session test passed\n")


def test_scenario_5_question_generation():
    """Test scenario: Question generation for specific diagnoses"""
    print("=== Test Scenario 5: Discriminator Question Generation ===")

    # Test various DDX scenarios for question generation
    test_cases = [
        {
            "name": "ACS vs GERD",
            "ddx": [
                {"dx": "Acute Coronary Syndrome / MI", "prob": 0.50},
                {"dx": "GERD/Esophagitis", "prob": 0.40},
                {"dx": "Anxiety/Panic", "prob": 0.10}
            ]
        },
        {
            "name": "ACS vs Pericarditis",
            "ddx": [
                {"dx": "Acute Coronary Syndrome / MI", "prob": 0.45},
                {"dx": "Pericarditis/Myopericarditis", "prob": 0.35},
                {"dx": "Pneumonia", "prob": 0.20}
            ]
        },
        {
            "name": "Multiple pulmonary causes",
            "ddx": [
                {"dx": "Pulmonary Embolism", "prob": 0.35},
                {"dx": "Pneumothorax", "prob": 0.30},
                {"dx": "Pneumonia", "prob": 0.25},
                {"dx": "Anxiety/Panic", "prob": 0.10}
            ]
        }
    ]

    clarification_loop = ClarificationLoop()

    for test_case in test_cases:
        print(f"\n--- {test_case['name']} ---")
        questions = clarification_loop.generate_clarification_questions(test_case["ddx"])

        print(f"Generated {len(questions)} questions:")
        for i, question in enumerate(questions, 1):
            print(f"  {i}. {question.question_text}")
            print(f"     Type: {question.question_type.value}")
            print(f"     Targets: {', '.join(question.target_diagnoses)}")
            print(f"     Info gain score: {question.information_gain_score:.2f}")

        assert len(questions) > 0, f"Should generate questions for {test_case['name']}"

    print("SUCCESS: Question generation test passed\n")


def test_scenario_6_stopping_criteria():
    """Test scenario: Stopping criteria evaluation"""
    print("=== Test Scenario 6: Stopping Criteria ===")

    from src.clarification.entropy_detector import EntropyDetector, UncertaintyAnalysis, UncertaintyLevel

    entropy_detector = EntropyDetector()

    # Test different stopping scenarios

    # Scenario A: Significant confidence improvement (+15 points)
    before_analysis = UncertaintyAnalysis(
        uncertainty_level=UncertaintyLevel.HIGH,
        entropy=1.8,
        top1_prob=0.45,
        top1_top2_margin=0.10,
        conformal_set_size=4,
        should_clarify=True,
        reasoning=["Low confidence"],
        trigger_conditions=["low_top1_confidence"]
    )

    after_analysis = UncertaintyAnalysis(
        uncertainty_level=UncertaintyLevel.LOW,
        entropy=1.2,
        top1_prob=0.70,  # +25 points improvement
        top1_top2_margin=0.25,
        conformal_set_size=2,
        should_clarify=False,
        reasoning=["Confidence improved"],
        trigger_conditions=[]
    )

    should_stop, reason = entropy_detector.should_stop_clarification(before_analysis, after_analysis, 1)
    print(f"Confidence improvement test - Should stop: {should_stop}, Reason: {reason}")
    assert should_stop, "Should stop due to significant confidence improvement"

    # Scenario B: Maximum turns reached
    should_stop, reason = entropy_detector.should_stop_clarification(before_analysis, before_analysis, 2)
    print(f"Max turns test - Should stop: {should_stop}, Reason: {reason}")
    assert should_stop, "Should stop at maximum turns"

    # Scenario C: Significant entropy reduction (40%)
    high_entropy_before = UncertaintyAnalysis(
        uncertainty_level=UncertaintyLevel.HIGH,
        entropy=2.5,
        top1_prob=0.30,
        top1_top2_margin=0.05,
        conformal_set_size=5,
        should_clarify=True,
        reasoning=["High entropy"],
        trigger_conditions=["low_top1_confidence", "low_margin"]
    )

    reduced_entropy_after = UncertaintyAnalysis(
        uncertainty_level=UncertaintyLevel.MODERATE,
        entropy=1.4,  # 44% reduction
        top1_prob=0.45,
        top1_top2_margin=0.15,
        conformal_set_size=3,
        should_clarify=True,
        reasoning=["Some improvement"],
        trigger_conditions=["low_top1_confidence"]
    )

    should_stop, reason = entropy_detector.should_stop_clarification(high_entropy_before, reduced_entropy_after, 1)
    print(f"Entropy reduction test - Should stop: {should_stop}, Reason: {reason}")
    assert should_stop, "Should stop due to significant entropy reduction"

    print("SUCCESS: Stopping criteria test passed\n")


def run_all_tests():
    """Run all CP-3 clarification loop tests"""
    print("CP-3 CLARIFICATION LOOP TEST SUITE")
    print("=" * 50)

    test_functions = [
        test_scenario_1_high_confidence,
        test_scenario_2_low_confidence,
        test_scenario_3_small_margin,
        test_scenario_4_complete_session,
        test_scenario_5_question_generation,
        test_scenario_6_stopping_criteria
    ]

    passed = 0
    failed = 0

    for test_func in test_functions:
        try:
            test_func()
            passed += 1
        except Exception as e:
            print(f"FAILED: {test_func.__name__} - {str(e)}")
            failed += 1

    print("=" * 50)
    print(f"TEST RESULTS: {passed} passed, {failed} failed")

    if failed == 0:
        print("SUCCESS: All CP-3 clarification loop tests passed!")
        print("Ready to proceed to CP-4 implementation.")
    else:
        print("WARNING: Some tests failed. Review implementation before proceeding.")

    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)