"""API contract tests.

These run against a temporary database with no LLM credentials configured, so
they exercise the endpoints that must work regardless of provider state - and
they pin the behaviour when the LLM is unavailable, which is the case a free-tier
deployment actually hits.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app import config, db
from app.rag import store as vector_store
from tests.conftest import make_scheme


@pytest.fixture()
def client(tmp_path, monkeypatch):
    # Point at a temp database so the suite never reads - or reports on -
    # whatever the developer happens to have crawled locally. The vector store
    # caches its matrix per process, so it is invalidated too.
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "api.db")
    vector_store.get_store().invalidate()
    db.init_db()
    with db.session() as conn:
        db.upsert_detail(
            conn, make_scheme("bihar-widow", name="Bihar Widow Pension", state="Bihar")
        )
        db.upsert_detail(conn, make_scheme("central-farmer", name="PM Kisan", state=None,
                                           level="Central"))
        db.replace_facets(conn, [("bihar-widow", "gender", "Female")])

    from app.api import app

    with TestClient(app) as test_client:
        yield test_client


class TestHealth:
    def test_health_reports_counts(self, client):
        body = client.get("/health").json()
        assert body["schemes_indexed"] == 2
        assert body["version"]

    def test_health_is_degraded_without_a_vector_index(self, client):
        # /health must stay answerable when a dependency is missing - that is
        # the whole point of it, and it is what the sync cron reads.
        body = client.get("/health").json()
        assert body["status"] == "degraded"
        assert body["checks"]["vector_index"] is False
        assert body["checks"]["database"] is True

    def test_health_never_500s(self, client):
        assert client.get("/health").status_code == 200


class TestSchemesEndpoints:
    def test_list_schemes(self, client):
        body = client.get("/schemes").json()
        assert body["total"] == 2
        assert {i["slug"] for i in body["items"]} == {"bihar-widow", "central-farmer"}

    def test_filter_by_state(self, client):
        body = client.get("/schemes", params={"state": "Bihar"}).json()
        assert [i["slug"] for i in body["items"]] == ["bihar-widow"]

    def test_search_by_name(self, client):
        body = client.get("/schemes", params={"q": "Kisan"}).json()
        assert body["total"] == 1

    def test_pagination(self, client):
        body = client.get("/schemes", params={"limit": 1, "offset": 1}).json()
        assert len(body["items"]) == 1
        assert body["total"] == 2

    def test_get_one_scheme_exposes_recovered_facets(self, client):
        body = client.get("/schemes/bihar-widow").json()
        assert body["scheme"]["name"] == "Bihar Widow Pension"
        # Surfacing the recovered facets next to the prose is what makes a
        # verdict auditable rather than something to take on trust.
        assert body["recovered_facets"] == {"gender": ["Female"]}
        assert body["source_url"].endswith("/bihar-widow")

    def test_unknown_slug_is_404(self, client):
        assert client.get("/schemes/does-not-exist").status_code == 404


class TestValidation:
    def test_empty_question_is_rejected(self, client):
        assert client.post("/ask", json={"question": ""}).status_code == 422

    def test_overlong_question_is_rejected(self, client):
        assert client.post("/ask", json={"question": "x" * 5000}).status_code == 422

    def test_invalid_gender_is_rejected(self, client):
        response = client.post(
            "/ask", json={"question": "help", "profile": {"gender": "Nonbinary"}}
        )
        assert response.status_code == 422

    def test_impossible_age_is_rejected(self, client):
        response = client.post("/ask", json={"question": "help", "profile": {"age": 900}})
        assert response.status_code == 422

    def test_reset_requires_a_session_id(self, client):
        assert client.post("/chat/reset", json={"message": "hi"}).status_code == 400


class TestWithoutLlmCredentials:
    def test_ask_returns_503_not_500(self, client, monkeypatch):
        # No local Ollama and no hosted key is a deployment error, and it must
        # say so rather than 500 or answer with a cheerful fallback.
        from app import llm

        monkeypatch.setattr(config, "GROQ_API_KEY", None)
        monkeypatch.setattr(config, "GOOGLE_API_KEY", None)
        monkeypatch.setattr(llm, "_OLLAMA_UP", False)
        response = client.post("/ask", json={"question": "scholarship in Bihar"})
        assert response.status_code == 503
        assert "Ollama" in response.json()["detail"]
