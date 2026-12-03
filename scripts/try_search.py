"""Phase 4 check. Run:  venv/Scripts/python -m scripts.try_search"""

import time

from app.facets import Profile
from app.search import search

CASES = [
    ("scholarship girl student higher education",
     Profile(age=19, gender="Female", state="Uttar Pradesh", is_student=True)),
    ("pension for widow",
     Profile(age=62, gender="Female", state="Bihar", marital_status="Widowed")),
    ("farmer loan subsidy tractor", Profile(state="Haryana", occupation="Farmer")),
    ("PM Kisan", Profile()),   # exact name: the keyword search should nail this
]

for query, profile in CASES:
    t = time.perf_counter()
    r = search(query, profile, top_k=5)
    ms = (time.perf_counter() - t) * 1000
    print(f"\nQUERY: {query!r}  profile={profile.model_dump(exclude_none=True)}")
    print(f"  pre-filter kept {r['pool_size']} of ~4,771 schemes  ({ms:.0f} ms)")
    for row in r["results"]:
        print(f"   {row['score']:.4f}  {row['name'][:80]}  [{row['state'] or 'Central'}]")
