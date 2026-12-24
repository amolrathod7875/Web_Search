
import asyncio
import time

from query import rewrite_query
from search import multi_query_search
from ranking import rank_websites
from crawl import crawl_web
from evidence import select_evidence
from llm import generate_answer


async def main():

    print("-" * 60)
    print("AI WEB SEARCH ENGINE V4")
    print("-" * 60)

    while True:

        query = input("\nYou: ").strip()

        if query.lower() in ["exit", "quit"]:
            break

        if not query:
            continue

        total_start = time.perf_counter()

        try:

            # STEP 1: Query rewriting

            start = time.perf_counter()

            print("\nUnderstanding your question...")

            optimized_query = await rewrite_query(query)

            query_time = time.perf_counter() - start

            print("Original Query:", query)
            print("Optimized Query:", optimized_query)


            # STEP 2: Multi-query search

            start = time.perf_counter()

            print("\nSearching the internet...")

            results = await multi_query_search(
                queries=[query, optimized_query],
                max_results=5
            )

            search_time = time.perf_counter() - start

            if not results:
                print("No websites found.")
                continue


            # STEP 3: Website ranking

            start = time.perf_counter()

            print("\nRanking websites...")

            ranked_results = await rank_websites(
                query=query,
                results=results,
                top_k=5
            )

            ranking_time = time.perf_counter() - start

            if not ranked_results:
                print("No relevant websites.")
                continue


            # STEP 4: Parallel crawling

            start = time.perf_counter()

            print("\nExtracting website content...")

            sources = await crawl_web(
                optimized_query,
                ranked_results
            )

            crawl_time = time.perf_counter() - start

            if not sources:
                print("No content extracted.")
                continue


            # STEP 5: Evidence selection

            start = time.perf_counter()

            print("\nSelecting relevant evidence...")

            evidence = select_evidence(
                query=query,
                optimized_query=optimized_query,
                sources=sources,
                top_k=10,
                max_per_source=3
            )

            evidence_time = time.perf_counter() - start

            if not evidence:
                print("Insufficient relevant evidence.")
                continue

            original_chars = sum(
                len(s["content"]) for s in sources
            )

            selected_chars = sum(
                len(s["content"]) for s in evidence
            )

            print("Original content:", original_chars)
            print("Selected content:", selected_chars)


            # STEP 6: LLM generation

            start = time.perf_counter()

            print("\nGenerating answer...")

            answer = await generate_answer(
                query,
                evidence
            )

            llm_time = time.perf_counter() - start


            # STEP 7: Display answer

            print("\nAI:\n")
            print(answer)

            print("\nEvidence Sources:")

            for source in evidence:

                print(
                    f"[{source['id']}] "
                    f"{source['title']}"
                )

                print(source["url"])

                print(
                    "Selected passages:",
                    source["passage_count"]
                )


            # STEP 8: Performance analysis

            total_time = time.perf_counter() - total_start

            print("\n" + "=" * 50)
            print("PERFORMANCE ANALYSIS")
            print("=" * 50)

            print(f"Query rewriting : {query_time:.2f}s")
            print(f"DDGS search     : {search_time:.2f}s")
            print(f"Website ranking : {ranking_time:.2f}s")
            print(f"Crawling        : {crawl_time:.2f}s")
            print(f"Evidence ranking: {evidence_time:.2f}s")
            print(f"LLM generation  : {llm_time:.2f}s")

            print("-" * 50)

            print(f"Total time      : {total_time:.2f}s")
            print(f"Websites found  : {len(results)}")
            print(f"Websites selected: {len(ranked_results)}")
            print(f"Websites crawled: {len(sources)}")
            print(f"Evidence sources: {len(evidence)}")
            print(f"Original chars  : {original_chars}")
            print(f"Selected chars  : {selected_chars}")

            print("=" * 50)

        except Exception as e:

            print("Error:", e)


if __name__ == "__main__":

    asyncio.run(main())
