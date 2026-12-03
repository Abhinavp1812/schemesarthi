"""Phase 1 check. Run:  venv/Scripts/python -m scripts.hello_openai"""

from pydantic import BaseModel

from app import config, llm


class Profile(BaseModel):
    age: int | None        # "int | None" means: a number, or empty if unknown
    gender: str | None
    state: str | None
    need: str | None


def main():
    print("Endpoint:", config.AZURE_OPENAI_ENDPOINT)
    print("Chat model:", config.CHAT_MODEL, "| Embedding model:", config.EMBED_MODEL, "\n")

    # Test 1: plain text
    answer = llm.text("Answer in one sentence.", "What is the PM Kisan scheme?")
    print("1) TEXT:", answer, "\n")

    # Test 2: Hinglish -> structured data
    msg = "meri beti 19 saal ki hai, UP mein rehti hai, college ke liye scholarship chahiye"
    profile = llm.structured(
        Profile,
        "Extract facts about the person who needs help. Use full Indian state names. "
        "Use null if something is not mentioned.",
        msg,
    )
    print("2) STRUCTURED:")
    print("   input :", msg)
    print("   output:", profile.model_dump(), "\n")

    # Test 3: embeddings - which sentences mean similar things?
    a, b, c = llm.embed([
        "scholarship for girl students",
        "financial help for female college students",
        "pension for farmers above 60",
    ])
    similarity = lambda x, y: sum(i * j for i, j in zip(x, y))
    print("3) EMBEDDINGS:")
    print(f"   scholarship vs female-student-help: {similarity(a, b):.3f}  <- should be HIGHER")
    print(f"   scholarship vs farmer-pension:      {similarity(a, c):.3f}  <- should be LOWER")


if __name__ == "__main__":
    main()