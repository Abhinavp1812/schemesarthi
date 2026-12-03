"""Phase 2 quick check: catalogue + 20 details only.
Run:  venv/Scripts/python -m scripts.smoke_crawl"""

import asyncio

from app import db
from app.crawl import pass_catalogue, pass_details
from app.myscheme import MyScheme


async def main():
    db.init_db()
    api = MyScheme()
    try:
        await pass_catalogue(api)
        await pass_details(api, 20)
    finally:
        await api.close()
    with db.session() as conn:
        print(db.counts(conn))
        rows = conn.execute(
            "SELECT slug, name, state, substr(eligibility_text, 1, 200) AS eligibility "
            "FROM schemes WHERE has_detail = 1 LIMIT 2"
        ).fetchall()
        for row in rows:
            print(dict(row))


if __name__ == "__main__":
    asyncio.run(main())
