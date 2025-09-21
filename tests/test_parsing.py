import json
from pathlib import Path

import pytest

from src.nlp.parse_input import parse_case


FIXTURES = Path(__file__).resolve().parent / "fixtures" / "seed_cases.json"


def test_parse_extracts_core_features():
    parsed = parse_case(
        "55-year-old male with crushing chest pain radiating to the left arm and diaphoresis. Denies fever."
    )
    assert parsed.demographics.age == 55
    assert parsed.demographics.sex == "male"
    assert "pain_character:crushing" in parsed.recognized_features
    assert "pain_radiation:radiation_arm" in parsed.recognized_features
    assert "symptom:fever" in parsed.negated_features


def test_parse_labs_ecg_imaging():
    parsed = parse_case(
        "Troponin 0.45 elevated, D-dimer negative.",
        ecg_summary="Diffuse ST elevation with PR depression",
        imaging_text="CXR with widened mediastinum",
    )
    assert parsed.tests.labs.troponin == "positive"
    assert parsed.tests.labs.d_dimer == "negative"
    assert parsed.tests.ecg.lower().startswith("diffuse st")
    assert any("imaging_widened_mediastinum" in feat for feat in parsed.recognized_features)


def load_seed_cases():
    with FIXTURES.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def test_parse_handles_seed_cases():
    cases = load_seed_cases()
    for case in cases:
        parsed = parse_case(
            input_text=case["input_text"],
            ecg_summary=case.get("ecg_summary"),
            imaging_text=case.get("imaging_text"),
        )
        assert isinstance(parsed.recognized_features, list)
        assert parsed.demographics.age is None or parsed.demographics.age >= 18
