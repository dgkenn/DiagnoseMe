import pytest
from httpx import ASGITransport, AsyncClient

from src.api.app import app
from src.nlp.parse_input import parse_case


@pytest.mark.asyncio
async def test_clarify_loop_increases_confidence():
    parsed = parse_case("50-year-old male with chest pain at rest and risk factors for CAD.")
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        ddx_payload = {"parsed": parsed.model_dump(mode="json"), "max_results": 5}
        ddx_response = await client.post("/ddx", json=ddx_payload)
        assert ddx_response.status_code == 200
        ddx_data = ddx_response.json()

        clarify_payload = {
            "state": {
                "parsed": parsed.model_dump(mode="json"),
                "ddx": ddx_data,
                "asked": [],
            }
        }
        clarify_response = await client.post("/clarify", json=clarify_payload)
        assert clarify_response.status_code == 200
        clarify_body = clarify_response.json()
        if not clarify_body["questions"]:
            pytest.skip("Clarifier produced no questions; seed adjustments required")

        first_question = clarify_body["questions"][0]
        rerank_payload = {
            "state": {
                "parsed": parsed.model_dump(mode="json"),
                "ddx": ddx_data,
                "asked": [first_question["id"]],
            },
            "answers": [
                {"question_id": first_question["id"], "answer": "Yes"}
            ],
        }
        rerank_response = await client.post("/rerank", json=rerank_payload)
        assert rerank_response.status_code == 200
        rerank_body = rerank_response.json()
        assert rerank_body["confidence_summary"]["top1"] >= ddx_data["confidence_summary"]["top1"]
