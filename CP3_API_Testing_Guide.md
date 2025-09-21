# CP-3 API Testing & Stress Guide

## Overview
This guide captures the current workflow for validating the DiagnoseME CP-3 diagnostic API. It walks through quick smoke tests, clarification-loop evaluation, large-scale stress generation, and known limitations observed during April 2024 testing runs. Use it whenever you need to sanity check the service after code changes or redeployments.

## 1. Quick Start Checklist

1. **Start the API**
   ```bash
   cd "C:\Users\Dean\Documents\DiagnoseME"
   powershell -Command ".\.venv\Scripts\Activate.ps1; uvicorn src.api.app:app --host 0.0.0.0 --port 8001 --reload"
   ```
2. **Confirm availability**
   ```powershell
   Invoke-WebRequest -Uri http://localhost:8001/health -UseBasicParsing
   ```
3. **Inspect the docs** - open http://localhost:8001/docs in a browser when you need the latest endpoint schema.

> If the health check fails with `WinError 10061`, the server is not running. Restart uvicorn and retry.

## 2. Baseline Direct-Scoring Tests (`/cp3/ddx-direct`)

Use the direct endpoint for fast regression checks that bypass the clarification loop.

```python
import requests

BASE_URL = "http://localhost:8001"

CASES = [
    ("Classic ACS", "67M with crushing central chest pain for 45 minutes, diaphoresis, nausea. Pain 8/10, radiates to left arm and jaw. HTN, DM, smoking history."),
    ("Cocaine Ischemia", "28M presents with acute onset chest pain 2 hours after using cocaine. Pain is substernal, 8/10 severity. Patient appears anxious and diaphoretic. Vital signs: HR 120, BP 160/95. No prior cardiac history."),
]

for name, text in CASES:
    resp = requests.post(f"{BASE_URL}/cp3/ddx-direct", json={"text": text}, timeout=15)
    resp.raise_for_status()
    result = resp.json()["results"][0]
    print(f"{name}: {result['diagnosis']} (score {result['score']})")
```

Expected top diagnoses:
- Classic ACS ? `Acute Coronary Syndrome / MI`
- Cocaine case ? `Cocaine/Amphetamine Ischemia`

## 3. Clarification Loop Evaluation (`/cp3/ddx`)

The clarification endpoint returns richer uncertainty metadata, clarification questions, and (if present) explanation or audible fields. Run the harness below to probe the loop behaviour on a handful of ambiguous scenarios.

```python
import requests

BASE_URL = "http://localhost:8001"

TEST_CASES = [
    ("ACS baseline", "67M with crushing central chest pain..."),
    ("Ambiguous vasospasm", "42F awakens nightly with squeezing chest pressure..."),
    ("Post-viral myocarditis", "38F recovering from mild COVID ten days ago...")
]

for label, text in TEST_CASES:
    resp = requests.post(f"{BASE_URL}/cp3/ddx", json={"text": text}, timeout=25)
    resp.raise_for_status()
    data = resp.json()
    print(f"\n{label}")
    print("Top dx:", (data.get("ddx") or data.get("results"))[0]["dx"])
    print("Clarification triggered:", data.get("clarification_triggered"))
    print("Clarification turns:", len((data.get("clarification_session") or {}).get("turns", [])))
    print("Uncertainty level:", data.get("uncertainty_analysis", {}).get("uncertainty_level"))
    print("Explanation field:", data.get("explanation"))
    print("Audible field:", data.get("audible_response"))
```

### Sample Response Snapshot

```json
{
  "ddx": [
    {
      "dx": "Acute Coronary Syndrome / MI",
      "prob": 0.44,
      "score": 4.6,
      "why": [
        "High confidence for acs. Strong evidence: classic_radiation, diaphoresis, dynamic_ecg, troponin_positive; Supporting evidence: age_over_60"
      ]
    },
    ...
  ],
  "clarification_triggered": true,
  "clarification_session": {
    "turns": [
      {
        "questions": [
          "How did the pain start? ...",
          "Can you describe the quality of your chest pain? ...",
          "Are you experiencing shortness of breath, cough, or difficulty breathing?"
        ],
        "responses": [
          "Yes, gradual or with exertion",
          "The pain feels like crushing pressure",
          "Yes, dyspnea on exertion or at rest"
        ]
      }
    ],
    "final_action": "abstain"
  },
  "uncertainty_analysis": {
    "entropy": 3.20,
    "top1_prob": 0.44,
    "conformal_set_size": 13,
    "uncertainty_level": "critical"
  }
}
```

As of the latest run, the API does **not** populate explicit `explanation` or `audible_response` keys even when requested. If those fields are expected, verify the server revision or the response serialization.

## 4. Stress Testing at Scale

If you need to hammer the clarification loop with 100+ challenging cases, reuse the generator we built during stress testing. It balances diagnoses across major categories and intentionally injects ambiguity.

```python
import itertools
import requests

BASE_URL = "http://localhost:8001"
CATEGORY_TARGETS = {
    "Acute Coronary Syndrome / MI": 9,
    "Vasospastic (Prinzmetal) Angina": 7,
    "Acute Pericarditis": 6,
    "Myocarditis": 6,
    "Takotsubo Cardiomyopathy": 7,
    "Cocaine/Amphetamine Ischemia": 6,
    "Aortic Dissection": 7,
    "Pulmonary Embolism": 7,
    "Spontaneous Pneumothorax": 6,
    "Community-Acquired Pneumonia": 6,
    "GERD/Esophagitis": 7,
    "Costochondritis / Musculoskeletal": 6,
    "Anxiety / Panic Disorder": 6,
    "Severe Aortic Stenosis": 7,
    "Hypertrophic Obstructive Cardiomyopathy": 7,
}
# components[...] omitted for brevity – see stress_cases.py template in repo.
```

The generated suite (100 cases) consistently triggers the clarification loop for every request (entropy ~3.2–4.1). Save console logs when you run a batch to avoid truncation in the CLI.

## 5. Accuracy Sampling Script

Quantify top-1 accuracy quickly by replaying the stress cases and checking whether the top diagnosis string contains the expected label.

```python
import requests
from collections import Counter

BASE_URL = "http://localhost:8001"

cases = [...]  # same list produced by the generator above
summary = Counter()
per_target = Counter()
per_target_total = Counter()

for case in cases:
    target = case["target"]
    per_target_total[target] += 1
    resp = requests.post(f"{BASE_URL}/cp3/ddx", json={"text": case['text']}, timeout=25)
    resp.raise_for_status()
    ddx = resp.json().get("ddx") or []
    if not ddx:
        summary["empty_ddx"] += 1
        continue
    top = ddx[0]["dx"].lower()
    if target.lower() in top:
        summary["correct"] += 1
        per_target[target] += 1
    else:
        summary["incorrect"] += 1

print("Overall accuracy:", summary["correct"] / sum(per_target_total.values()))
for target, total in per_target_total.items():
    print(f"{target}: {per_target.get(target, 0)}/{total}")
```

### Observed Accuracy (April 2024)
- Overall top-1 accuracy ˜ **20–25%** across the 100-case set.
- Accurate: canonical ACS stories, most pulmonary embolism variants, some dissections.
- Misses: Takotsubo, vasospastic angina, myocarditis, GERD, costochondritis, anxiety, HOCM (top diagnosis typically defaults to ACS).

## 6. Known Behaviour & Gaps

- **Clarification questions repeat.** The loop mostly cycles through the same trio (onset, pain quality, respiratory symptoms) and rarely asks substance-use, positional, or murmur-specific questions.
- **Pericarditis regression.** `/cp3/ddx-direct` still ranks `Pulmonary Embolism` ahead of `Pericarditis` for classic pericarditis narratives.
- **Missing explanation/audible fields.** Despite recent additions, the API response payload currently lacks `explanation` and `audible_response` keys.
- **Health endpoint stability.** Health checks pass reliably; any connection-refused errors on test scripts usually mean the uvicorn server stopped.

## 7. Troubleshooting Cheatsheet

| Symptom | Likely Cause | Fix |
| --- | --- | --- |
| `WinError 10061` | API not running | Restart uvicorn (see Quick Start) |
| `/cp3/ddx` 422 errors | Payload missing `text` | Ensure JSON body contains a `text` string |
| Run aborted mid-batch | CLI truncation | Split batch into ~20-case chunks or redirect output to a file |
| Unexpected top dx | Model bias/regression | Capture request/response and escalate to ML team |

## 8. Next Steps

- Extend clarification question bank with category-specific probes (substance use, positional relief, murmur character, palpation reproducibility).
- Investigate why pericarditis and Takotsubo examples map to pulmonary embolism/ACS.
- Wire up the `explanation` and `audible_response` fields if they are part of the product roadmap.

Keep this guide updated as we tighten the CP-3 pipeline or add new diagnostic capabilities.
