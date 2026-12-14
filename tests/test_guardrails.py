from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app import rag
from app.main import app


@pytest.mark.parametrize("answer", ["", "48 hours", "48 [S9]", "48 [S1] [S2]", "[S1]", "48 [S1, S2]", "UNKNOWN [S1]"])
def test_rejects_unsupported_formats(answer):
    assert rag.validate_answer(answer, [{"source": "S1"}]) == ("UNKNOWN", [])


def test_chat_returns_only_cited_pages(monkeypatch):
    sources = [{"source": f"S{i}", "document_id": uuid4(), "filename": "policy.pdf",
                "page_number": i, "score": 0.8, "excerpt": "Sample"} for i in (1, 2)]
    call = SimpleNamespace(type="function_call", name="search_documents", call_id="example",
                           arguments='{"query":"rail policy"}')
    replies = iter([SimpleNamespace(output=[call]), SimpleNamespace(output_text="48 [S2]")])
    client = SimpleNamespace(responses=SimpleNamespace(create=lambda **kwargs: next(replies)))
    monkeypatch.setattr(rag, "openai_client", lambda: client)
    monkeypatch.setattr(rag, "retrieve", lambda *args: sources)
    response = TestClient(app).post("/chat", json={"question": "What is the rail window?"})
    assert response.status_code == 200
    assert [s["page_number"] for s in response.json()["citations"]] == [2]


def test_rejects_invalid_top_k():
    assert TestClient(app).post("/chat", json={"question": "Refund?", "top_k": 0}).status_code == 422
