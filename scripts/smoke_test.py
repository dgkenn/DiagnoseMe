#!/usr/bin/env python
"""Smoke test for DiagnoseME API."""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, List

import httpx

BASE_URL = os.environ.get("DIAGNOSEME_BASE_URL", "http://127.0.0.1:8000")
TIMEOUT = float(os.environ.get("DIAGNOSEME_TIMEOUT", 20))


class SmokeFailure(Exception):
    """Raised when a smoke check fails."""


def _print(msg: str) -> None:
    sys.stdout.write(msg + "\n")
    sys.stdout.flush()


def _progress(step: int, total: int, label: str) -> None:
    pct = int(100 * step / total)
    _print(f"[{pct:3d}%] {label}")


def pretty_json(data: Any) -> str:
    return json.dumps(data, indent=2, sort_keys=True)


def assert_keys(obj: Dict[str, Any], required: List[str], context: str) -> None:
    missing = [key for key in required if key not in obj]
    if missing:
        raise SmokeFailure(f"Missing keys {missing} in {context}")


def hit_health(client: httpx.Client) -> float:
    start = time.perf_counter()
    response = client.get("/health")
    latency = time.perf_counter() - start
    if response.status_code != 200:
        raise SmokeFailure(f"/health returned {response.status_code}")
    payload = response.json()
    if payload.get("status") != "ok":
        raise SmokeFailure(f"Unexpected /health payload: {payload}")
    _print(f"/health OK in {latency:.3f}s")
    return latency


def run_ddx_case(client: httpx.Client, case: Dict[str, Any], label: str) -> Dict[str, Any]:
    parse_payload = {
        "input_text": case["input_text"],
        "ecg_summary": case.get("ecg_summary"),
        "labs_text": case.get("labs_text"),
        "imaging_text": case.get("imaging_text"),
    }
    start = time.perf_counter()
    parse_resp = client.post("/parse", json=parse_payload)
    if parse_resp.status_code != 200:
        raise SmokeFailure(f"/parse failed for {label}: {parse_resp.text}")
    parsed = parse_resp.json().get("parsed")
    if not parsed:
        raise SmokeFailure(f"No parsed payload for {label}")

    ddx_resp = client.post("/ddx", json={"parsed": parsed, "max_results": 5})
    latency = time.perf_counter() - start
    if ddx_resp.status_code != 200:
        raise SmokeFailure(f"/ddx failed for {label}: {ddx_resp.text}")
    ddx = ddx_resp.json()
    assert_keys(ddx, ["ddx", "confidence_summary", "red_flags"], f"/ddx {label}")
    if not ddx["ddx"]:
        raise SmokeFailure(f"Empty ddx list for {label}")
    for item in ddx["ddx"][:3]:
        assert_keys(item, ["dx", "prob", "citations"], f"ddx item {label}")
        if not item["citations"]:
            raise SmokeFailure(f"No citations for {item['dx']} ({label})")
        if not all("pmid" in citation for citation in item["citations"]):
            raise SmokeFailure(f"Citation missing PMID for {item['dx']} ({label})")

    top3 = [entry["dx"] for entry in ddx["ddx"][:3]]
    _print(f"{label}: {top3} (latency {latency:.3f}s)")
    return {"parsed": parsed, "ddx": ddx, "latency": latency}


def clarify_and_rerank(client: httpx.Client, state: Dict[str, Any]) -> None:
    payload = {
        "state": {
            "parsed": state["parsed"],
            "ddx": state["ddx"],
            "asked": [],
        }
    }
    response = client.post("/clarify", json=payload)
    if response.status_code != 200:
        raise SmokeFailure(f"/clarify failed: {response.text}")
    body = response.json()
    questions: List[Dict[str, Any]] = body.get("questions", [])
    if not questions:
        _print("Clarify: no questions (confidence adequate)")
        return
    _print(f"Clarify requested {len(questions)} question(s)")
    first = questions[0]
    rerank_payload = {
        "state": {
            "parsed": state["parsed"],
            "ddx": state["ddx"],
            "asked": [first["id"]],
        },
        "answers": [
            {"question_id": first["id"], "answer": "Not available"}
        ],
    }
    rerank_resp = client.post("/rerank", json=rerank_payload)
    if rerank_resp.status_code != 200:
        raise SmokeFailure(f"/rerank failed: {rerank_resp.text}")
    rerank_body = rerank_resp.json()
    assert_keys(rerank_body, ["ddx", "confidence_summary"], "/rerank")
    _print("Clarify: rerank completed")


def main() -> int:
    steps = 4
    _print(f"DiagnoseME smoke test against {BASE_URL}")
    start = time.perf_counter()
    try:
        with httpx.Client(base_url=BASE_URL, timeout=TIMEOUT) as client:
            _progress(1, steps, "Health check")
            health_latency = hit_health(client)

            _progress(2, steps, "STEMI case")
            stemi_state = run_ddx_case(
                client,
                {
                    "input_text": "55-year-old male with crushing exertional chest pain radiating to the left arm, diaphoresis, nausea.",
                    "ecg_summary": "Inferior ST elevation in II, III, aVF",
                    "labs_text": "Troponin 0.45 ng/mL",
                },
                "STEMI",
            )

            _progress(3, steps, "Vague case")
            vague_state = run_ddx_case(
                client,
                {
                    "input_text": "40-year-old with intermittent atypical chest discomfort, mild dyspnea, non-specific symptoms.",
                },
                "Vague",
            )

            _progress(4, steps, "Clarify and rerank")
            clarify_and_rerank(client, vague_state)
        total = time.perf_counter() - start
        _print(f"Smoke PASS (total {total:.3f}s, health {health_latency:.3f}s, STEMI {stemi_state['latency']:.3f}s, Vague {vague_state['latency']:.3f}s)")
        return 0
    except SmokeFailure as exc:
        _print(f"Smoke FAIL: {exc}")
    except Exception as exc:  # pragma: no cover - unexpected
        _print(f"Smoke ERROR: {exc}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
