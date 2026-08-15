"""Entry point, kept at the repo root so the documented command still works:

    uvicorn main:app --reload

The application itself lives in `app/`; this is deliberately a one-liner so
there is exactly one definition of the API.
"""

from app.api import app

__all__ = ["app"]
