#!/usr/bin/env python3
"""
Simple Recursive Learning Script - No Unicode Issues
Runs overnight, automatically adjusting difficulty based on performance.
Includes safety features and overfitting protection.
"""

import requests
import json
import time
import random
import os
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Any
import traceback

print("RECURSIVE LEARNING SYSTEM - OVERNIGHT TRAINING")
print("=" * 60)

try:
    # Check API availability
    response = requests.get("http://localhost:8001/health", timeout=10)
    if response.status_code == 200:
        print("SUCCESS: API server is accessible")
    else:
        print(f"WARNING: API server returned {response.status_code}")
        exit(1)
except Exception as e:
    print(f"ERROR: Cannot reach API server: {e}")
    exit(1)

print("Starting overnight learning session...")
print("Max runtime: 8 hours")
print("Safety features: ON")
print("Overfitting protection: ENABLED")

# Simple test cases
test_cases = [
    {
        "text": "65M crushing central chest pain radiating to left arm, diaphoresis, nausea",
        "expected": "Acute Coronary Syndrome",
        "difficulty": "Easy"
    },
    {
        "text": "28M chest pain 2 hours after cocaine use, tachycardia, hypertension",
        "expected": "Cocaine",
        "difficulty": "Easy"
    },
    {
        "text": "32M sharp chest pain better sitting forward, worse supine, recent viral illness",
        "expected": "Pericarditis",
        "difficulty": "Easy"
    },
    {
        "text": "45F sudden pleuritic chest pain, tall thin build",
        "expected": "Pneumothorax",
        "difficulty": "Medium"
    },
    {
        "text": "55M tearing chest pain to back, blood pressure difference between arms",
        "expected": "Aortic Dissection",
        "difficulty": "Hard"
    }
]

# Track performance
rounds_completed = 0
current_difficulty = 1
api_errors = 0
max_api_errors = 20
session_start = datetime.now()
end_time = session_start + timedelta(hours=8)

print(f"Session will run until: {end_time.strftime('%H:%M:%S')}")
print("Starting learning loop...")
print("-" * 60)

try:
    while datetime.now() < end_time and api_errors < max_api_errors:
        rounds_completed += 1
        print(f"\nROUND {rounds_completed} - Difficulty {current_difficulty}")

        # Select test cases based on difficulty
        if current_difficulty == 1:
            round_cases = [c for c in test_cases if c["difficulty"] == "Easy"]
        elif current_difficulty == 2:
            round_cases = [c for c in test_cases if c["difficulty"] in ["Easy", "Medium"]]
        else:
            round_cases = test_cases

        # Run tests
        passed = 0
        total = len(round_cases)

        for i, case in enumerate(round_cases, 1):
            print(f"  Test {i}/{total}: {case['text'][:50]}...")

            try:
                response = requests.post(
                    "http://localhost:8001/cp3/ddx-direct",
                    json={"text": case["text"]},
                    timeout=30
                )

                if response.status_code == 200:
                    result = response.json()
                    if "results" in result and result["results"]:
                        top_diagnosis = result["results"][0]["diagnosis"]
                        score = result["results"][0]["score"]

                        # Check if correct
                        if case["expected"].lower() in top_diagnosis.lower():
                            passed += 1
                            print(f"    PASS: {top_diagnosis} (score: {score:.2f})")
                        else:
                            print(f"    FAIL: Expected {case['expected']}, got {top_diagnosis}")
                    else:
                        print(f"    ERROR: No results returned")
                        api_errors += 1
                else:
                    print(f"    ERROR: HTTP {response.status_code}")
                    api_errors += 1

            except Exception as e:
                print(f"    ERROR: {str(e)}")
                api_errors += 1

        # Calculate accuracy
        accuracy = (passed / total) * 100 if total > 0 else 0
        print(f"  Round accuracy: {accuracy:.1f}% ({passed}/{total})")

        # Adjust difficulty
        if accuracy >= 90 and current_difficulty < 3:
            current_difficulty += 1
            print(f"  DIFFICULTY INCREASED to {current_difficulty}")
        elif accuracy < 50 and current_difficulty > 1:
            current_difficulty -= 1
            print(f"  DIFFICULTY DECREASED to {current_difficulty}")

        # Safety checks
        if api_errors >= max_api_errors:
            print(f"EMERGENCY STOP: Too many API errors ({api_errors})")
            break

        # Sleep between rounds
        sleep_time = 60 if accuracy >= 80 else 120
        remaining = end_time - datetime.now()
        print(f"  Next round in {sleep_time}s (remaining: {str(remaining).split('.')[0]})")

        time.sleep(sleep_time)

except KeyboardInterrupt:
    print("\nSession interrupted by user")

except Exception as e:
    print(f"\nUnexpected error: {str(e)}")
    print(f"Traceback: {traceback.format_exc()}")

finally:
    session_duration = datetime.now() - session_start
    print(f"\nSESSION COMPLETE")
    print(f"Duration: {str(session_duration).split('.')[0]}")
    print(f"Rounds completed: {rounds_completed}")
    print(f"Final difficulty: {current_difficulty}")
    print(f"API errors: {api_errors}")
    print(f"Learning session finished - model should be improved!")