"""Phase 5 check: does answering the agent's question actually change verdicts?
Run:  venv/Scripts/python -m scripts.try_agent"""

import time

from app.agent import chat

turns = [
    "I am a 62 year old widow in Bihar and need a pension",
    "haan BPL card hai, family income 40 hazar saal ki hai, koi pension abhi nahi milti",
]

session = None
for msg in turns:
    t = time.perf_counter()
    out = chat(msg, session)
    session = out["session_id"]
    print(f"\nUSER: {msg}")
    print(f"PROFILE: {out['profile']}")
    for v in out["verdicts"]:
        need = f"  needs: {v['missing_info']}" if v.get("missing_info") else ""
        print(f"  [{v['status']:>15}] {v['name'][:60]}{need}")
    print(f"SARTHI ({time.perf_counter() - t:.1f}s):\n{out['answer']}")
    if out["errors"]:
        print("ERRORS:", out["errors"])
