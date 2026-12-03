"""Phase 8 - publish to a Hugging Face Space.  Run:

    venv/Scripts/hf auth login                     # once: paste a WRITE token from hf.co/settings/tokens
    venv/Scripts/python -m scripts.deploy_space    # creates/updates <your-username>/SchemeSarthi

The Azure KEY is never uploaded: .env is excluded. Add it yourself once in the
Space -> Settings -> Variables and secrets -> New secret: AZURE_OPENAI_API_KEY.
Non-secret settings (endpoint, model names) are set as Space variables here.

Weekly refresh = run these three again:
    python -m app.crawl --refresh   (re-checks text; only changed schemes lose their vectors)
    python -m app.index             (embeds only those)
    python -m scripts.deploy_space  (uploads the new database)
"""

import argparse
import sqlite3

from huggingface_hub import HfApi

from app import config

IGNORE = ["venv/*", ".env", "**/__pycache__/*", ".pytest_cache/*", "data/*.txt",
          "data/*.db-wal", "data/*.db-shm", "eval/results.json", "scripts/smoke_crawl.py"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="SchemeSarthi")
    ap.add_argument("--private", action="store_true")
    args = ap.parse_args()

    # Fold the write-ahead log into the main file and compact it, so the single
    # uploaded schemes.db is complete and as small as possible.
    conn = sqlite3.connect(config.DB_PATH)
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.execute("VACUUM")
    conn.close()

    api = HfApi()
    user = api.whoami()["name"]
    repo = f"{user}/{args.name}"
    api.create_repo(repo, repo_type="space", space_sdk="docker", private=args.private, exist_ok=True)
    for key, value in {"AZURE_OPENAI_ENDPOINT": config.AZURE_OPENAI_ENDPOINT,
                       "CHAT_MODEL": config.CHAT_MODEL, "EMBED_MODEL": config.EMBED_MODEL,
                       "EMBED_DIM": str(config.EMBED_DIM)}.items():
        api.add_space_variable(repo, key, value)

    api.upload_folder(repo_id=repo, repo_type="space", folder_path=str(config.ROOT),
                      ignore_patterns=IGNORE, commit_message="Deploy SchemeSarthi")
    print(f"\nPushed. Build log: https://huggingface.co/spaces/{repo}?logs=build")
    print(f"App:   https://{user.lower()}-{args.name.lower()}.hf.space")
    print("Reminder: the AZURE_OPENAI_API_KEY secret must be set in the Space settings.")


if __name__ == "__main__":
    main()
