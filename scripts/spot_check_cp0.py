import json
import sys
import time
import requests

API = "http://127.0.0.1:8000"
CASES_PATH = sys.argv[1] if len(sys.argv) > 1 else "tests/fixtures/seed_cases.json"


def ddx_for(text: str) -> dict:
    payload = {"text": text}
    response = requests.post(f"{API}/ddx", json=payload, timeout=30)
    response.raise_for_status()
    return response.json()


def printable_top(ddx_json: dict, k: int = 3) -> list:
    return [item["dx"] for item in ddx_json.get("ddx", [])[:k]]


def main() -> None:
    with open(CASES_PATH, encoding="utf-8") as handle:
        cases = json.load(handle)

    ok = 0
    total = 0
    print("\n=== CP-0 Spot Check (Manual+Auto Hints) ===\n")
    for case in cases:
        total += 1
        start = time.time()
        response = ddx_for(case["input"])
        elapsed = time.time() - start
        top3 = printable_top(response, 3)
        top1 = top3[0] if top3 else None

        expected_top1 = case.get("expected_top1")
        expected_top3 = case.get("expected_top3", [])

        pass_flag = True
        notes = []

        if expected_top1 and top1 != expected_top1:
            pass_flag = False
            notes.append(f"Top-1 mismatch (got '{top1}', expected '{expected_top1}')")

        for dx in expected_top3:
            if dx not in top3:
                pass_flag = False
                notes.append(f"Missing in top-3: '{dx}'")

        red_flag_expected = case.get("red_flag_expected")
        if red_flag_expected:
            if not response.get("red_flags"):
                pass_flag = False
                notes.append("Expected red-flag warning but none returned")

        status = "PASS" if pass_flag else "REVIEW"
        if pass_flag:
            ok += 1

        print(f"[{status}] {case['id']}  |  top3={top3}  |  {elapsed:.2f}s")
        if notes:
            print("   - " + " | ".join(notes))

    print(f"\nSummary: {ok}/{total} basic checks passed.")
    print("Reminder: CP-0 exit is **manual sanity** on 20 cases — use this report to guide review.\n")


if __name__ == "__main__":
    main()
