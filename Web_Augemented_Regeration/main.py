import asyncio
import time

from agent import run_agent
from citations import get_cited_sources


async def main():
    print("-" * 60)
    print("AI WEB SEARCH ENGINE V6 — AGENTIC SEARCH")
    print("-" * 60)

    while True:
        query = input("\nYou: ").strip()
        if query.lower() in ("exit", "quit"):
            break
        if not query:
            continue

        start = time.perf_counter()
        try:
            result = await run_agent(query, max_rounds=3)
            print("\nAI:\n", result["answer"])

            if result["verified"]:
                print("\nCited Sources:")
                for source in get_cited_sources(result["answer"], result["evidence"]):
                    print(f"[{source['id']}] {source['title']}")
                    print(source["url"])
            else:
                print("\nVerification issues:")
                for issue in result["issues"]:
                    print("-", issue)

            print("\n" + "=" * 50)
            print("PERFORMANCE ANALYSIS")
            for stage, elapsed in result["timings"].items():
                print(f"{stage:20}: {elapsed:.2f}s")
            print(f"Total time          : {time.perf_counter() - start:.2f}s")
            print(f"Research rounds     : {result['rounds']}")
            print(f"Search queries      : {len(result['queries'])}")
            print(f"Unique URLs found   : {result['websites_found']}")
            print(f"Usable pages crawled: {result['websites_crawled']}")
            print(f"Verification        : {result['verdict']}")
            print("=" * 50)

        except Exception as e:
            print("Error:", e)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nGoodbye!")
