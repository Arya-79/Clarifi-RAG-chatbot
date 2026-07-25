"""
Isolate where the stream breaks: LLM → chain → server.

Run with:  python scripts/diag.py
Prints a PASS/FAIL line per stage so we can see which layer fails
without wading through a full traceback.
"""

import asyncio
import sys
import traceback
from pathlib import Path

# The script lives in scripts/, so the project root is one level up.
# Adding it to sys.path means `python scripts/diag.py` works without
# needing PYTHONPATH set.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def stage(name: str, fn):
    try:
        result = fn()
        print(f"PASS  {name}")
        return result
    except Exception as e:
        print(f"FAIL  {name}: {type(e).__name__}: {e}")
        traceback.print_exc(limit=3)
        sys.exit(1)


async def main() -> None:
    from app.config import get_settings

    settings = stage("load settings", get_settings)
    print(
        f"      provider={settings.llm_provider.value} "
        f"model={settings.model_name} "
        f"embeddings={settings.embedding_provider.value}"
    )

    from app.rag.llm import get_llm

    llm = stage("build llm", get_llm)

    # The single most likely failure point: does astream actually yield?
    print("      calling astream (may take 30s on CPU)...")
    tokens = []
    try:
        async for chunk in llm.astream("Say hello in three words."):
            tokens.append(chunk.content)
        print(f"PASS  astream yielded {len(tokens)} chunks: {''.join(tokens)[:60]!r}")
    except Exception as e:
        print(f"FAIL  astream: {type(e).__name__}: {e}")
        traceback.print_exc(limit=5)
        sys.exit(1)

    from app.rag.chain import get_rag_chain

    chain = stage("build chain", get_rag_chain)

    print("      streaming through the full chain...")
    events = []
    try:
        async for raw in chain.stream_answer(question="What is this about?"):
            events.append(raw[:80])
        print(f"PASS  chain yielded {len(events)} events")
        for e in events[:2]:
            print(f"      {e}")
        if events:
            print(f"      last: {events[-1]}")
    except Exception as e:
        print(f"FAIL  chain.stream_answer: {type(e).__name__}: {e}")
        traceback.print_exc(limit=8)
        sys.exit(1)

    print("\nAll stages passed — the failure is in the web layer, not the chain.")


if __name__ == "__main__":
    asyncio.run(main())
