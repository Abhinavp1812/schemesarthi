"""End-to-end smoke test against a running server.

    uvicorn main:app --port 8000        # in one terminal
    python scripts/smoke_test.py        # in another

Unlike `pytest tests`, this one deliberately hits the real database, the real
vector index and the real LLM. It is what you run to answer "is the deployed
thing actually working", and it prints enough of each answer to judge quality by
eye rather than only by exit code.
"""

from __future__ import annotations

import sys
import time

import httpx

from app import console

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"

QUESTIONS = [
    "meri beti 19 saal ki hai, UP mein rehti hai, college ke liye scholarship chahiye",
    "I am a 65 year old widow living in Bihar. Is there any pension for me?",
    "kisan hoon Maharashtra se, kheti ke liye koi madad milegi kya?",
    "SC student from Tamil Nadu, need help paying college fees",
    "namaste",
]

failures: list[str] = []


def check(label: str, condition: bool, detail: str = "") -> None:
    print(f"  {'PASS' if condition else 'FAIL'}  {label}" + (f" - {detail}" if detail else ""))
    if not condition:
        failures.append(label)


def main() -> int:
    console.setup()
    print(f"target: {BASE}\n")

    print("health")
    health = httpx.get(f"{BASE}/health", timeout=60).json()
    print(f"  {health['schemes_indexed']:,} schemes | {health['chunks_indexed']:,} chunks "
          f"| provider {health['llm_provider']} | status {health['status']}")
    check("schemes indexed", health["schemes_indexed"] > 1000)
    check("vector index populated", health["chunks_indexed"] > 1000)
    check("facets recovered", bool(health["checks"].get("facets_recovered")))
    check("llm configured", bool(health["checks"].get("llm_configured")))

    print("\nscheme detail exposes recovered facets")
    detail = httpx.get(f"{BASE}/schemes/pmsby", timeout=30).json()
    facets = detail.get("recovered_facets", {})
    window = detail.get("age_window", {})
    print(f"  pmsby age: observed {window.get('age_min_observed')}-"
          f"{window.get('age_max_observed')}, "
          f"filter {window.get('age_min')}-{window.get('age_max')}")
    check("facets present", len(facets) > 0, f"{len(facets)} facet groups")
    check("age recovered as 18-70", window.get("age_min_observed") == 18
          and window.get("age_max_observed") == 70)

    print("\nconversations (each question gets a fresh session)")
    for question in QUESTIONS:
        # A new session per question on purpose. The profile is *meant* to
        # persist within a session, so reusing one across unrelated people would
        # test the opposite of the intended behaviour - the multi-turn
        # accumulation case is exercised separately below.
        started = time.time()
        response = httpx.post(f"{BASE}/chat", json={"message": question}, timeout=180)
        elapsed = time.time() - started
        if response.status_code != 200:
            check(f"{question[:40]}...", False, f"HTTP {response.status_code}")
            continue
        body = response.json()
        retrieval = body.get("retrieval") or {}
        verdicts = body.get("verdicts") or []

        print(f"\n  Q: {question}")
        print(f"     {elapsed:.1f}s | profile: "
              f"{ {k: v for k, v in body['profile'].items() if v is not None} }")
        if retrieval:
            print(f"     pre-filter: {retrieval.get('candidates_after_prefilter')} of "
                  f"{retrieval.get('total_schemes')} | query: {retrieval.get('query_used')!r}")
        print(f"     A: {body['answer'][:260]}")
        for verdict in verdicts[:4]:
            print(f"        [{verdict['status']:15}] {verdict['scheme_name'][:56]}")

        check(f"answered: {question[:34]}...", bool(body["answer"].strip()))
        # Every cited scheme must be one we actually retrieved and assessed.
        cited = {c["slug"] for c in body.get("citations", [])}
        judged = {v["slug"] for v in verdicts}
        check("citations are grounded", cited <= judged or not judged,
              f"{len(cited)} cited, {len(judged)} judged")

    print("\nmulti-turn: the profile must accumulate across turns")
    session_id = None
    body = {}
    for turn in ["mujhe scholarship chahiye", "main 19 saal ki hoon", "Bihar mein rehti hoon"]:
        body = httpx.post(
            f"{BASE}/chat", json={"message": turn, "session_id": session_id}, timeout=180
        ).json()
        session_id = body["session_id"]
        known = {k: v for k, v in body["profile"].items() if v is not None}
        shown = {k: known.get(k) for k in ("age", "state", "gender") if k in known}
        print(f"  after {turn!r:32} -> {shown}")
    # Turn 3 mentions only a state; if the merge were a replace, the age learned
    # on turn 2 would be gone and the pre-filter would silently widen.
    check("age survived later turns", body["profile"].get("age") == 19)
    check("state was learned on turn 3", body["profile"].get("state") == "Bihar")

    print("\nstateless /ask with an explicit profile")
    body = httpx.post(f"{BASE}/ask", json={
        "question": "what can I get help with?",
        "profile": {"age": 67, "gender": "Female", "state": "Bihar", "marital_status": "Widowed"},
    }, timeout=180).json()
    retrieval = body.get("retrieval") or {}
    print(f"  pre-filter: {retrieval.get('candidates_after_prefilter')} of "
          f"{retrieval.get('total_schemes')}")
    print(f"  A: {body['answer'][:240]}")
    check("structured profile narrows the pool",
          0 < retrieval.get("candidates_after_prefilter", 0) < retrieval.get("total_schemes", 1),
          f"{retrieval.get('candidates_after_prefilter')} candidates")

    print("\n" + ("ALL CHECKS PASSED" if not failures else f"{len(failures)} FAILED: {failures}"))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
