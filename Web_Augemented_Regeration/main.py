
import asyncio
import time

from search import search_web
from crawl import crawl_web
from llm import generate_answer
from query import rewrite_query


async def main():

    print("-" * 60)
    print("AI WEB SEARCH ENGINE V2")
    print("-" * 60)

    while True:

        query = input("\nYou: ").strip()

        if query.lower() in ["exit", "quit"]:
            break

        if not query:
            continue

        total_start = time.perf_counter()

        try:

            start = time.perf_counter()

            print("\nUnderstanding your question...")

            optimized_query = await rewrite_query(query)

            query_time = time.perf_counter() - start

            print("Original Query:", query)
            print("Optimized Query:", optimized_query)

            start = time.perf_counter()

            print("\nSearching the internet...")

            results = await search_web(
                optimized_query
            )

            if not results and optimized_query != query:

                optimized_query = query

                results = await search_web(query)

            search_time = time.perf_counter() - start

            if not results:
                print("No search results found.")
                continue

            print(f"Found {len(results)} websites")

            start = time.perf_counter()

            print("\nExtracting website content...")

            sources = await crawl_web(
                optimized_query,
                results
            )

            crawl_time = time.perf_counter() - start

            if not sources:
                print("No relevant content extracted.")
                continue

            start = time.perf_counter()

            print("\nGenerating answer...")

            answer = await generate_answer(
                query,
                sources
            )

            llm_time = time.perf_counter() - start

            print("\nAI:\n")
            print(answer)


            print("\nRetrieved Sources:")

            for source in sources:

                print(
                    f"[{source['id']}] "
                    f"{source['title']}"
                )

                print(source["url"])

            total_time = (
                time.perf_counter() - total_start
            )

            print("\n" + "=" * 50)
            print("PERFORMANCE ANALYSIS")
            print("=" * 50)

            print(f"Query rewriting : {query_time:.2f}s")
            print(f"DDGS search     : {search_time:.2f}s")
            print(f"Crawling        : {crawl_time:.2f}s")
            print(f"LLM generation  : {llm_time:.2f}s")
            print("-" * 50)
            print(f"Total time      : {total_time:.2f}s")
            print(f"Sources found   : {len(results)}")
            print(f"Sources retained: {len(sources)}")
            print("=" * 50)

        except Exception as e:

            print("Error:", e)


if __name__ == "__main__":

    asyncio.run(main())
