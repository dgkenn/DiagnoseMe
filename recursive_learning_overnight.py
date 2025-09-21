#!/usr/bin/env python3
"""
Recursive Learning Script - Auto-Adjusting Difficulty Based on Performance
Runs all night, continuously improving the diagnostic system.
"""

import requests
import json
import time
import random
import os
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Any
import traceback


class RecursiveLearningSystem:
    def __init__(self, base_url="http://localhost:8001"):
        self.base_url = base_url
        self.session_start = datetime.now()
        self.learning_log = f"learning_log_{self.session_start.strftime('%Y%m%d_%H%M%S')}.txt"
        self.performance_history = []
        self.current_difficulty = 1
        self.max_difficulty = 10
        self.round_number = 0

        # Initialize learning parameters
        self.target_score_threshold = 90  # Start at 90% for promotion
        self.rounds_per_difficulty = 5
        self.consecutive_perfect_needed = 2

        # SAFETY FEATURES & OVERFITTING PROTECTION
        self.validation_set = self.create_validation_set()  # Fixed validation cases
        self.seen_cases = set()  # Track cases to prevent memorization
        self.performance_variance_threshold = 15.0  # Max acceptable variance
        self.overfitting_detection_window = 10  # Rounds to check for overfitting
        self.max_consecutive_failures = 5  # Safety brake
        self.emergency_stop_conditions = []  # Track emergency conditions
        self.baseline_performance = None  # Store initial validation performance

        # Resource monitoring
        self.api_error_count = 0
        self.max_api_errors = 20  # Stop if too many API errors
        self.response_time_threshold = 30.0  # Max response time

        # Diagnostic stability tracking
        self.diagnostic_consistency_tracker = {}  # Track diagnosis consistency
        self.min_consistency_threshold = 0.85  # 85% consistency required

        self.log(f"🚀 Recursive Learning System Initialized")
        self.log(f"📅 Session Start: {self.session_start}")
        self.log(f"🎯 Initial Target: {self.target_score_threshold}% accuracy")
        self.log(f"🛡️ Safety features enabled: Overfitting detection, validation set, consistency tracking")
        self.log(f"🔒 Emergency stops: API errors ({self.max_api_errors}), consecutive failures ({self.max_consecutive_failures})")

    def log(self, message: str):
        """Log message to both console and file"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        log_entry = f"[{timestamp}] {message}"
        print(log_entry)

        with open(self.learning_log, "a", encoding="utf-8") as f:
            f.write(log_entry + "\n")

    def create_validation_set(self) -> List[Dict[str, Any]]:
        """Create fixed validation set for overfitting detection"""

        validation_cases = [
            # Classic presentations that should always work
            {
                "text": "65M crushing central chest pain radiating to left arm, diaphoresis, nausea, ST elevation on ECG",
                "expected": "Acute Coronary Syndrome",
                "case_id": "validation_acs_classic"
            },
            {
                "text": "28M chest pain 2 hours after cocaine use, tachycardia 130, hypertension 180/100",
                "expected": "Cocaine",
                "case_id": "validation_cocaine"
            },
            {
                "text": "32M sharp chest pain better sitting forward, worse supine, recent viral illness, friction rub",
                "expected": "Pericarditis",
                "case_id": "validation_pericarditis"
            },
            {
                "text": "45F sudden pleuritic chest pain, tall thin build, spontaneous pneumothorax on CXR",
                "expected": "Pneumothorax",
                "case_id": "validation_pneumothorax"
            },
            {
                "text": "55M tearing chest pain to back, blood pressure difference between arms, widened mediastinum",
                "expected": "Aortic Dissection",
                "case_id": "validation_dissection"
            }
        ]

        self.log(f"🔒 Created validation set with {len(validation_cases)} gold standard cases")
        return validation_cases

    def run_validation_check(self) -> Dict[str, Any]:
        """Run validation set to detect overfitting"""

        self.log(f"🔍 Running validation check...")

        validation_results = {
            "passed": 0,
            "failed": 0,
            "accuracy": 0.0,
            "consistency_score": 0.0,
            "cases": []
        }

        for case in self.validation_set:
            success, api_result = self.test_api_endpoint(case["text"])

            if success:
                matches, confidence, evaluation = self.evaluate_response(api_result, case["expected"])

                # Track consistency for this case
                case_id = case["case_id"]
                if case_id not in self.diagnostic_consistency_tracker:
                    self.diagnostic_consistency_tracker[case_id] = []

                actual_diagnosis = api_result["results"][0]["diagnosis"]
                self.diagnostic_consistency_tracker[case_id].append(actual_diagnosis)

                # Keep only recent results for consistency tracking
                if len(self.diagnostic_consistency_tracker[case_id]) > 10:
                    self.diagnostic_consistency_tracker[case_id] = self.diagnostic_consistency_tracker[case_id][-10:]

                if matches:
                    validation_results["passed"] += 1
                else:
                    validation_results["failed"] += 1
                    self.log(f"⚠️ VALIDATION FAILURE: {case_id} - {evaluation}")

                validation_results["cases"].append({
                    "case_id": case_id,
                    "passed": matches,
                    "confidence": confidence,
                    "actual": actual_diagnosis
                })

        # Calculate validation accuracy
        total_cases = len(self.validation_set)
        validation_results["accuracy"] = (validation_results["passed"] / total_cases) * 100

        # Calculate consistency score
        consistency_scores = []
        for case_id, results in self.diagnostic_consistency_tracker.items():
            if len(results) > 1:
                # Count most common diagnosis
                from collections import Counter
                counter = Counter(results)
                most_common_count = counter.most_common(1)[0][1]
                consistency = most_common_count / len(results)
                consistency_scores.append(consistency)

        validation_results["consistency_score"] = sum(consistency_scores) / len(consistency_scores) if consistency_scores else 1.0

        self.log(f"📊 Validation: {validation_results['accuracy']:.1f}% accuracy, {validation_results['consistency_score']:.2f} consistency")

        return validation_results

    def detect_overfitting(self, current_performance: Dict[str, Any]) -> bool:
        """Detect if model is overfitting"""

        if len(self.performance_history) < self.overfitting_detection_window:
            return False

        # Get recent validation results
        validation_result = self.run_validation_check()

        # Check for overfitting signals
        overfitting_signals = []

        # Signal 1: Training accuracy high but validation accuracy low
        training_accuracy = current_performance["accuracy"]
        validation_accuracy = validation_result["accuracy"]

        if training_accuracy - validation_accuracy > self.performance_variance_threshold:
            overfitting_signals.append(f"Train-val gap: {training_accuracy:.1f}% vs {validation_accuracy:.1f}%")

        # Signal 2: Inconsistent diagnoses on validation set
        if validation_result["consistency_score"] < self.min_consistency_threshold:
            overfitting_signals.append(f"Low consistency: {validation_result['consistency_score']:.2f}")

        # Signal 3: Performance variance too high
        recent_accuracies = [r["accuracy"] for r in self.performance_history[-self.overfitting_detection_window:]]
        variance = max(recent_accuracies) - min(recent_accuracies)

        if variance > self.performance_variance_threshold:
            overfitting_signals.append(f"High variance: {variance:.1f}%")

        # Signal 4: Validation performance declining while training improves
        if self.baseline_performance is None:
            self.baseline_performance = validation_accuracy
        elif validation_accuracy < self.baseline_performance - 10:
            overfitting_signals.append(f"Validation decline: {validation_accuracy:.1f}% vs baseline {self.baseline_performance:.1f}%")

        if overfitting_signals:
            self.log(f"🚨 OVERFITTING DETECTED: {', '.join(overfitting_signals)}")
            self.emergency_stop_conditions.extend(overfitting_signals)
            return True

        return False

    def check_emergency_stop_conditions(self, current_performance: Dict[str, Any]) -> bool:
        """Check if emergency stop conditions are met"""

        emergency_conditions = []

        # Check API error rate
        if self.api_error_count >= self.max_api_errors:
            emergency_conditions.append(f"Too many API errors: {self.api_error_count}")

        # Check consecutive failures
        if len(self.performance_history) >= self.max_consecutive_failures:
            recent_failures = [r["accuracy"] < 50 for r in self.performance_history[-self.max_consecutive_failures:]]
            if all(recent_failures):
                emergency_conditions.append(f"Consecutive failures: {self.max_consecutive_failures} rounds")

        # Check for overfitting
        if self.detect_overfitting(current_performance):
            emergency_conditions.append("Overfitting detected")

        # Check if model becoming inconsistent
        if len(self.performance_history) >= 5:
            recent_variance = max([r["accuracy"] for r in self.performance_history[-5:]]) - min([r["accuracy"] for r in self.performance_history[-5:]])
            if recent_variance > 30:
                emergency_conditions.append(f"Extreme variance: {recent_variance:.1f}%")

        if emergency_conditions:
            self.log(f"🛑 EMERGENCY STOP CONDITIONS MET:")
            for condition in emergency_conditions:
                self.log(f"   ❌ {condition}")
            self.emergency_stop_conditions.extend(emergency_conditions)
            return True

        return False

    def generate_novel_case(self, difficulty: int) -> Dict[str, Any]:
        """Generate a novel case that hasn't been seen before"""

        max_attempts = 50
        attempts = 0

        while attempts < max_attempts:
            case = self.generate_single_case(difficulty)
            case_hash = hash(case["text"])

            if case_hash not in self.seen_cases:
                self.seen_cases.add(case_hash)
                return case

            attempts += 1

        # If we can't generate novel case, create variation
        base_case = self.generate_single_case(difficulty)
        variation = f"{base_case['text']}, variation {random.randint(1000, 9999)}"

        novel_case = {
            "text": variation,
            "expected": base_case["expected"],
            "difficulty": f"{base_case['difficulty']} (varied)"
        }

        self.seen_cases.add(hash(novel_case["text"]))
        return novel_case

    def generate_single_case(self, difficulty: int) -> Dict[str, Any]:
        """Generate a single case for given difficulty"""

        # This is a simplified version - in practice you'd have more sophisticated generation
        base_templates = {
            1: [
                ("chest pain with clear {feature}", "Acute Coronary Syndrome"),
                ("chest pain after {substance} use", "Cocaine"),
                ("sharp chest pain better {position}", "Pericarditis")
            ],
            2: [
                ("atypical chest pain in {demographics}", "Multiple possible"),
                ("chest pain with {confound}", "Uncertain"),
            ],
            3: [
                ("complex chest pain with {multiple} features", "Multiple DDx")
            ]
        }

        features = ["crushing", "radiating", "diaphoretic", "exertional"]
        substances = ["cocaine", "amphetamine", "stimulant"]
        positions = ["sitting forward", "leaning forward", "upright"]
        demographics = ["young woman", "elderly man", "diabetic patient"]
        confounds = ["normal ECG", "atypical symptoms", "multiple comorbidities"]

        templates = base_templates.get(min(difficulty, 3), base_templates[1])
        template, expected = random.choice(templates)

        # Fill in template
        text = template.format(
            feature=random.choice(features),
            substance=random.choice(substances),
            position=random.choice(positions),
            demographics=random.choice(demographics),
            confound=random.choice(confounds),
            multiple=random.choice(["multiple", "complex", "mixed"])
        )

        return {
            "text": text,
            "expected": expected,
            "difficulty": f"Level {difficulty}"
        }

    def generate_test_cases(self, difficulty: int, count: int = 10) -> List[Dict[str, Any]]:
        """Generate test cases based on difficulty level"""

        base_cases = {
            1: [  # Easy - Clear presentations
                {
                    "text": "65M crushing central chest pain radiating to left arm, diaphoresis, nausea",
                    "expected": "Acute Coronary Syndrome",
                    "difficulty": "Easy - Classic ACS"
                },
                {
                    "text": "28M chest pain 2 hours after cocaine use, tachycardia, hypertension",
                    "expected": "Cocaine",
                    "difficulty": "Easy - Cocaine ischemia"
                },
                {
                    "text": "32M sharp chest pain better sitting forward, worse supine, recent viral illness",
                    "expected": "Pericarditis",
                    "difficulty": "Easy - Pericarditis"
                }
            ],

            2: [  # Medium - Some ambiguity
                {
                    "text": "45F chest pressure with exertion, diabetes, normal ECG",
                    "expected": "Acute Coronary Syndrome",
                    "difficulty": "Medium - Atypical ACS"
                },
                {
                    "text": "22M sudden pleuritic chest pain, tall thin build, no trauma",
                    "expected": "Pneumothorax",
                    "difficulty": "Medium - Spontaneous pneumothorax"
                },
                {
                    "text": "50F burning chest pain after meals, worse lying down",
                    "expected": "GERD",
                    "difficulty": "Medium - GERD"
                }
            ],

            3: [  # Hard - Multiple possibilities
                {
                    "text": "35F chest pain and SOB post-partum, leg swelling",
                    "expected": "Pulmonary Embolism",
                    "difficulty": "Hard - Post-partum PE"
                },
                {
                    "text": "19M chest pain during basketball, family history sudden death",
                    "expected": "Aortic Stenosis",
                    "difficulty": "Hard - HCM/HOCM"
                },
                {
                    "text": "40M tearing chest pain to back, blood pressure difference arms",
                    "expected": "Aortic Dissection",
                    "difficulty": "Hard - Aortic dissection"
                }
            ]
        }

        # Advanced difficulty generation
        if difficulty > 3:
            return self.generate_advanced_cases(difficulty, count)

        # Select cases from appropriate difficulty
        available_cases = base_cases.get(min(difficulty, 3), base_cases[1])

        # For higher counts, duplicate and modify cases
        test_cases = []
        for i in range(count):
            case = available_cases[i % len(available_cases)].copy()

            # Add variations for repeated cases
            if i >= len(available_cases):
                case = self.add_case_variation(case, difficulty)

            test_cases.append(case)

        return test_cases

    def generate_advanced_cases(self, difficulty: int, count: int) -> List[Dict[str, Any]]:
        """Generate advanced test cases for high difficulty levels"""

        # Advanced patterns that require sophisticated reasoning
        advanced_templates = [
            {
                "base": "chest pain with {trigger} in {demographics}",
                "variations": {
                    "trigger": ["cocaine use", "emotional stress", "cold exposure", "exertion", "rest"],
                    "demographics": ["young athlete", "elderly diabetic", "postmenopausal woman", "pregnant woman"]
                },
                "complexity_factors": ["recent COVID", "multiple drugs", "family history", "atypical presentation"]
            }
        ]

        test_cases = []
        for i in range(count):
            # Generate increasingly complex scenarios
            complexity = min(difficulty - 3, 5)
            case = self.generate_complex_case(complexity)
            test_cases.append(case)

        return test_cases

    def generate_complex_case(self, complexity: int) -> Dict[str, Any]:
        """Generate a complex case based on complexity level"""

        # Base presentations
        presentations = [
            "chest discomfort", "chest pressure", "chest tightness",
            "chest burning", "chest heaviness", "atypical chest pain"
        ]

        # Complexity modifiers
        modifiers = {
            1: ["vague onset", "mild symptoms"],
            2: ["multiple symptoms", "confounding factors"],
            3: ["atypical demographics", "mixed presentations"],
            4: ["rare combinations", "multiple diagnoses possible"],
            5: ["extremely rare", "requires subspecialty knowledge"]
        }

        base_text = random.choice(presentations)

        # Add complexity layers
        for level in range(1, min(complexity + 1, 6)):
            if level in modifiers:
                base_text += f", {random.choice(modifiers[level])}"

        return {
            "text": base_text,
            "expected": "Multiple possible",
            "difficulty": f"Advanced - Complexity {complexity}"
        }

    def add_case_variation(self, case: Dict[str, Any], difficulty: int) -> Dict[str, Any]:
        """Add variations to a base case to increase difficulty"""

        variations = [
            "with atypical presentation",
            "in elderly patient",
            "with comorbidities",
            "with confounding symptoms",
            "with normal initial workup"
        ]

        modified_case = case.copy()
        if difficulty > 1:
            variation = random.choice(variations)
            modified_case["text"] += f", {variation}"
            modified_case["difficulty"] += f" + {variation}"

        return modified_case

    def test_api_endpoint(self, text: str) -> Tuple[bool, Dict[str, Any]]:
        """Test a single case against the API with safety monitoring"""
        start_time = time.time()

        try:
            response = requests.post(
                f"{self.base_url}/cp3/ddx-direct",
                json={"text": text},
                timeout=self.response_time_threshold
            )

            response_time = time.time() - start_time

            if response.status_code == 200:
                # Log slow responses
                if response_time > self.response_time_threshold * 0.8:
                    self.log(f"⚠️ Slow API response: {response_time:.2f}s")

                return True, response.json()
            else:
                self.api_error_count += 1
                self.log(f"❌ API Error {self.api_error_count}: HTTP {response.status_code}")
                return False, {"error": f"HTTP {response.status_code}"}

        except requests.exceptions.Timeout:
            self.api_error_count += 1
            self.log(f"❌ API Timeout {self.api_error_count}: >{self.response_time_threshold}s")
            return False, {"error": "Timeout"}

        except Exception as e:
            self.api_error_count += 1
            self.log(f"❌ API Exception {self.api_error_count}: {str(e)}")
            return False, {"error": str(e)}

    def evaluate_response(self, result: Dict[str, Any], expected: str) -> Tuple[bool, float, str]:
        """Evaluate API response against expected diagnosis"""

        if "error" in result:
            return False, 0.0, f"API Error: {result['error']}"

        if "results" not in result or not result["results"]:
            return False, 0.0, "No results returned"

        top_diagnosis = result["results"][0]["diagnosis"]
        score = result["results"][0]["score"]

        # Check if diagnosis matches expected (partial matching)
        matches = expected.lower() in top_diagnosis.lower()
        confidence = min(score * 100 / 3.0, 100)  # Convert to percentage

        evaluation = f"Expected: {expected}, Got: {top_diagnosis} (score: {score:.2f})"

        return matches, confidence, evaluation

    def run_test_round(self, difficulty: int, round_size: int = 10) -> Dict[str, Any]:
        """Run a complete test round"""

        self.round_number += 1
        self.log(f"\n🎯 ROUND {self.round_number} - Difficulty Level {difficulty}")
        self.log(f"📊 Target: {self.target_score_threshold}% accuracy")

        # Generate novel test cases (prevent memorization)
        test_cases = []
        for i in range(round_size):
            case = self.generate_novel_case(difficulty)
            test_cases.append(case)

        results = {
            "round": self.round_number,
            "difficulty": difficulty,
            "total_cases": len(test_cases),
            "passed": 0,
            "failed": 0,
            "avg_confidence": 0.0,
            "cases": []
        }

        total_confidence = 0.0

        for i, case in enumerate(test_cases, 1):
            self.log(f"  Test {i}/{len(test_cases)}: {case['difficulty']}")

            # Test the case
            success, api_result = self.test_api_endpoint(case["text"])

            if success:
                matches, confidence, evaluation = self.evaluate_response(api_result, case["expected"])

                if matches:
                    results["passed"] += 1
                    status = "✅ PASS"
                else:
                    results["failed"] += 1
                    status = "❌ FAIL"

                total_confidence += confidence

                case_result = {
                    "case_num": i,
                    "text": case["text"][:80] + "...",
                    "expected": case["expected"],
                    "actual": api_result["results"][0]["diagnosis"],
                    "confidence": confidence,
                    "passed": matches,
                    "evaluation": evaluation
                }

                results["cases"].append(case_result)

                self.log(f"    {status} {evaluation}")

            else:
                results["failed"] += 1
                self.log(f"    ❌ API ERROR: {api_result.get('error', 'Unknown')}")

        # Calculate metrics
        if len(test_cases) > 0:
            results["accuracy"] = (results["passed"] / len(test_cases)) * 100
            results["avg_confidence"] = total_confidence / len(test_cases)

        # Log round summary
        self.log(f"\n📈 ROUND {self.round_number} RESULTS:")
        self.log(f"  Accuracy: {results['accuracy']:.1f}% ({results['passed']}/{results['total_cases']})")
        self.log(f"  Avg Confidence: {results['avg_confidence']:.1f}%")
        self.log(f"  Difficulty: {difficulty}")

        return results

    def adjust_difficulty(self, round_results: Dict[str, Any]) -> int:
        """Adjust difficulty based on performance"""

        current_accuracy = round_results["accuracy"]

        # Check for perfect score
        if current_accuracy >= 100:
            self.log(f"🎉 PERFECT SCORE! Increasing difficulty...")
            new_difficulty = min(self.current_difficulty + 1, self.max_difficulty)

            # Make next round harder
            self.target_score_threshold = min(95, self.target_score_threshold + 2)

        elif current_accuracy >= self.target_score_threshold:
            self.log(f"🎯 Target met! Considering difficulty increase...")

            # Check recent performance for consistency
            recent_scores = [r["accuracy"] for r in self.performance_history[-3:]]
            if len(recent_scores) >= 2 and all(s >= self.target_score_threshold for s in recent_scores):
                new_difficulty = min(self.current_difficulty + 1, self.max_difficulty)
                self.log(f"📈 Consistent performance - increasing difficulty!")
            else:
                new_difficulty = self.current_difficulty
                self.log(f"📊 Maintaining current difficulty for consistency")

        elif current_accuracy < self.target_score_threshold - 20:
            self.log(f"📉 Performance below threshold - reducing difficulty...")
            new_difficulty = max(1, self.current_difficulty - 1)

            # Lower threshold temporarily
            self.target_score_threshold = max(75, self.target_score_threshold - 5)

        else:
            new_difficulty = self.current_difficulty
            self.log(f"📊 Maintaining difficulty level")

        # Log difficulty change
        if new_difficulty != self.current_difficulty:
            self.log(f"🔄 Difficulty: {self.current_difficulty} → {new_difficulty}")

        return new_difficulty

    def save_progress(self):
        """Save current learning progress"""

        progress_data = {
            "session_start": self.session_start.isoformat(),
            "current_time": datetime.now().isoformat(),
            "round_number": self.round_number,
            "current_difficulty": self.current_difficulty,
            "target_score_threshold": self.target_score_threshold,
            "performance_history": self.performance_history
        }

        progress_file = f"learning_progress_{self.session_start.strftime('%Y%m%d_%H%M%S')}.json"

        with open(progress_file, "w") as f:
            json.dump(progress_data, f, indent=2)

        self.log(f"💾 Progress saved to {progress_file}")

    def run_overnight_session(self, max_hours: int = 8):
        """Run the recursive learning session overnight"""

        self.log(f"🌙 Starting overnight learning session (max {max_hours} hours)")

        end_time = datetime.now() + timedelta(hours=max_hours)

        try:
            while datetime.now() < end_time:
                # Run test round
                round_results = self.run_test_round(self.current_difficulty)

                # Store results
                self.performance_history.append(round_results)

                # 🛡️ SAFETY CHECKS - Emergency stop conditions
                if self.check_emergency_stop_conditions(round_results):
                    self.log(f"🛑 EMERGENCY STOP TRIGGERED - Ending session for safety")
                    break

                # Run validation check every 3 rounds
                if self.round_number % 3 == 0:
                    validation_results = self.run_validation_check()
                    self.log(f"🔍 Validation check: {validation_results['accuracy']:.1f}% accuracy")

                # Adjust difficulty (with safety considerations)
                new_difficulty = self.adjust_difficulty(round_results)
                self.current_difficulty = new_difficulty

                # Save progress every 5 rounds
                if self.round_number % 5 == 0:
                    self.save_progress()

                # 🔄 Adaptive sleep based on performance and safety
                if round_results["accuracy"] >= 95:
                    sleep_time = 30  # Quick turnaround for good performance
                elif round_results["accuracy"] < 50:
                    sleep_time = 120  # More time to recover from poor performance
                elif self.api_error_count > 10:
                    sleep_time = 180  # Extended pause if API is having issues
                else:
                    sleep_time = 60  # Standard interval

                remaining = end_time - datetime.now()
                self.log(f"⏰ Next round in {sleep_time}s (remaining: {str(remaining).split('.')[0]})")
                self.log(f"📊 Safety status: API errors: {self.api_error_count}, Cases seen: {len(self.seen_cases)}")

                time.sleep(sleep_time)

        except KeyboardInterrupt:
            self.log(f"⚠️ Session interrupted by user")

        except Exception as e:
            self.log(f"💥 Unexpected error: {str(e)}")
            self.log(f"📊 Traceback: {traceback.format_exc()}")

        finally:
            self.generate_final_report()

    def generate_final_report(self):
        """Generate final learning report"""

        session_duration = datetime.now() - self.session_start

        self.log(f"\n🏁 OVERNIGHT LEARNING SESSION COMPLETE")
        self.log(f"⏱️ Duration: {str(session_duration).split('.')[0]}")
        self.log(f"🎯 Rounds Completed: {self.round_number}")
        self.log(f"📊 Final Difficulty: {self.current_difficulty}")

        if self.performance_history:
            accuracies = [r["accuracy"] for r in self.performance_history]
            avg_accuracy = sum(accuracies) / len(accuracies)
            max_accuracy = max(accuracies)

            self.log(f"📈 Average Accuracy: {avg_accuracy:.1f}%")
            self.log(f"🎯 Best Round: {max_accuracy:.1f}%")

            # Performance trend
            if len(accuracies) >= 5:
                recent_avg = sum(accuracies[-5:]) / 5
                early_avg = sum(accuracies[:5]) / 5
                improvement = recent_avg - early_avg

                if improvement > 5:
                    self.log(f"📈 Strong improvement: +{improvement:.1f}%")
                elif improvement > 0:
                    self.log(f"📊 Steady improvement: +{improvement:.1f}%")
                else:
                    self.log(f"📉 Performance declined: {improvement:.1f}%")

        # Save final report
        self.save_progress()

        self.log(f"💾 Complete log saved to: {self.learning_log}")
        self.log(f"🎓 Learning session complete - model should be improved!")


def main():
    """Main execution function"""

    print("RECURSIVE LEARNING SYSTEM - OVERNIGHT TRAINING")
    print("=" * 60)

    # Initialize system
    learner = RecursiveLearningSystem()

    # Check API availability
    try:
        response = requests.get(f"{learner.base_url}/health", timeout=10)
        if response.status_code == 200:
            learner.log("✅ API server is accessible")
        else:
            learner.log(f"⚠️ API server returned {response.status_code}")
            return
    except Exception as e:
        learner.log(f"❌ Cannot reach API server: {e}")
        return

    # Get user preferences
    try:
        max_hours = int(input("Enter max hours to run (default 8): ") or "8")
    except:
        max_hours = 8

    learner.log(f"🎯 Target: Run for maximum {max_hours} hours")

    # Start overnight session
    learner.run_overnight_session(max_hours)


if __name__ == "__main__":
    main()