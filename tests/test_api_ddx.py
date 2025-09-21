import json
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from src.api.app import app
from src.nlp.parse_input import parse_case

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "seed_cases.json"


@pytest.mark.asyncio
async def test_ddx_top_matches_seed_cases():
    with FIXTURES.open("r", encoding="utf-8") as handle:
        cases = json.load(handle)

        transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        for case in cases:
            parsed = parse_case(
                case["input_text"],
                ecg_summary=case.get("ecg_summary"),
                imaging_text=case.get("imaging_text"),
            )
            payload = {"parsed": parsed.model_dump(mode="json"), "max_results": 5}
            response = await client.post("/ddx", json=payload)
            assert response.status_code == 200
            body = response.json()
            top3 = [item["dx"] for item in body["ddx"][:3]]
            assert any(expected in top3 for expected in case["expected_top"]) , f"Case {case['id']} failed"


@pytest.mark.asyncio
async def test_explain_endpoint_returns_detail():
    parsed = parse_case("55-year-old male with crushing chest pain and elevated troponin.")
    payload = {"dx": "Acute Coronary Syndrome / MI", "parsed": parsed.model_dump(mode="json")}
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.post("/explain", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["dx"] == "Acute Coronary Syndrome / MI"
        assert data["detail"]["citations"]
